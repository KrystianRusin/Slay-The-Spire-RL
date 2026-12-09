// Package rounds holds actors' rollouts until the learner has trained on them.
//
// A round is one rollout per actor, all played with the same weights, named by
// (run ID, version). Actors may only submit rollouts made with the weights most
// recently published. The learner streams a round, trains on it, and acks it;
// only the ack deletes it, so a learner that dies mid-round gets it again.
//
// A store opened on a folder also writes each accepted rollout there before
// Submit returns, and reads them back when it is opened again, so a round
// survives the coordinator restarting. Each rollout is written to a .tmp file
// and renamed to .pb once whole, so a .pb file is never half written.
package rounds

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"google.golang.org/protobuf/proto"

	"sts/coordinator/gen/stsv1"
)

// ErrNoWeights: nothing has been published, so there is no round to submit to.
// Only seen just after the coordinator starts, until the learner publishes.
var ErrNoWeights = errors.New("no weights published yet")

// ErrRoundDropped: the round being streamed was deleted (acked, or replaced by
// a stream for other weights).
var ErrRoundDropped = errors.New("round dropped while streaming")

// Weights names one set of weights, and so one round.
type Weights struct {
	RunID   string
	Version int64
}

func (w Weights) String() string { return fmt.Sprintf("v%d of run %s", w.Version, w.RunID) }

type round struct {
	rollouts []*stsv1.Rollout // in arrival order
	files    []string         // where each rollout is on disk, when the store has a folder
	actors   map[string]bool
}

// Why a rollout was refused, as a short fixed name (Result.Reason has the details).
const (
	RefusedNoMasks = "no_masks"
	RefusedStale   = "stale"
	RefusedFull    = "full"
)

// Result of a submit. A repeat (the same actor again in one round) is
// accepted but not stored: it's almost always a retry after a lost ack.
type Result struct {
	Accepted bool
	Repeat   bool
	Refusal  string // one of the Refused... names, when refused
	Reason   string // why it was refused, for people
	Held     int    // rollouts in the round after this one
	Complete bool   // this one filled the round
}

// Store is safe to use from many goroutines: gRPC serves every call on its own.
type Store struct {
	size int    // rollouts per round
	dir  string // where accepted rollouts are written; "" keeps them in memory only

	mu        sync.Mutex
	accepting *Weights // the weights Submit takes rollouts for; nil until weights are published
	rounds    map[Weights]*round
	// Closed and replaced whenever a round gains a rollout or is deleted,
	// which wakes every streaming learner to look again.
	changed chan struct{}
}

func NewStore(size int) *Store {
	return &Store{size: size, rounds: map[Weights]*round{}, changed: make(chan struct{})}
}

// Open returns a store that keeps its rounds in dir, holding the rollouts
// already there. Leftover .tmp files and files that don't parse are deleted.
func Open(size int, dir string) (*Store, error) {
	s := NewStore(size)
	s.dir = dir
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	sort.Strings(names)
	for _, name := range names {
		path := filepath.Join(dir, name)
		if !strings.HasSuffix(name, ".pb") {
			os.Remove(path)
			continue
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		r := &stsv1.Rollout{}
		if err := proto.Unmarshal(data, r); err != nil || r.ActorId == "" {
			log.Printf("deleting %s: not a whole rollout", name)
			os.Remove(path)
			continue
		}
		w := Weights{r.RunId, r.PolicyVersion}
		rd := s.rounds[w]
		if rd == nil {
			rd = &round{actors: map[string]bool{}}
			s.rounds[w] = rd
		}
		rd.actors[r.ActorId] = true
		rd.rollouts = append(rd.rollouts, r)
		rd.files = append(rd.files, path)
	}
	for w, rd := range s.rounds {
		log.Printf("reloaded %d rollouts for %s", len(rd.rollouts), w)
	}
	return s, nil
}

// write puts r in the store's folder as the n-th rollout of its round and
// returns its path. Files sort by round, then arrival.
func (s *Store) write(r *stsv1.Rollout, n int) (string, error) {
	data, err := proto.Marshal(r)
	if err != nil {
		return "", err
	}
	name := fmt.Sprintf("%s-v%012d-%04d-%s.pb", url.PathEscape(r.RunId), r.PolicyVersion, n, url.PathEscape(r.ActorId))
	path := filepath.Join(s.dir, name)
	if err := os.WriteFile(path+".tmp", data, 0o644); err != nil {
		os.Remove(path + ".tmp")
		return "", err
	}
	return path, os.Rename(path+".tmp", path)
}

// drop deletes w's round and its files. Callers hold s.mu.
func (s *Store) drop(w Weights) bool {
	rd, held := s.rounds[w]
	if held {
		for _, path := range rd.files {
			os.Remove(path)
		}
	}
	delete(s.rounds, w)
	return held
}

func (s *Store) Size() int { return s.size }

// AcceptFor sets which weights Submit takes rollouts for: the weights just
// published, since those are what actors play with next. Rollouts made with
// any other weights are refused as stale. Called on every publish.
func (s *Store) AcceptFor(w Weights) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.accepting = &w
}

func (s *Store) wake() {
	close(s.changed)
	s.changed = make(chan struct{})
}

// Submit adds r to its round, or says why not.
func (s *Store) Submit(r *stsv1.Rollout) (Result, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if r.ActionMasks == nil {
		// log_probs only mean something with the masks they were computed over.
		return Result{Refusal: RefusedNoMasks, Reason: "rollout has no action masks"}, nil
	}
	if s.accepting == nil {
		return Result{}, ErrNoWeights
	}
	made := Weights{r.RunId, r.PolicyVersion}
	if made != *s.accepting {
		return Result{Refusal: RefusedStale, Reason: fmt.Sprintf("stale: made with %s, the round is for %s", made, s.accepting)}, nil
	}
	rd := s.rounds[made]
	if rd == nil {
		rd = &round{actors: map[string]bool{}}
		s.rounds[made] = rd
	}
	if rd.actors[r.ActorId] {
		return Result{Accepted: true, Repeat: true, Held: len(rd.rollouts),
			Reason: fmt.Sprintf("already holding this actor's rollout for v%d", made.Version)}, nil
	}
	if len(rd.rollouts) >= s.size {
		return Result{Refusal: RefusedFull, Reason: fmt.Sprintf("round for v%d is already full", made.Version)}, nil
	}
	if s.dir != "" {
		path, err := s.write(r, len(rd.rollouts))
		if err != nil {
			return Result{}, fmt.Errorf("write rollout: %w", err)
		}
		rd.files = append(rd.files, path)
	}
	rd.actors[r.ActorId] = true
	rd.rollouts = append(rd.rollouts, r)
	s.wake()
	return Result{Accepted: true, Held: len(rd.rollouts), Complete: len(rd.rollouts) == s.size}, nil
}

// Stream calls send with each of w's rollouts, from the first, as they arrive,
// and returns nil once the whole round has been sent. Every other round is
// dropped first: the learner asking for w is done with them.
func (s *Store) Stream(ctx context.Context, w Weights, send func(*stsv1.Rollout) error) error {
	s.mu.Lock()
	for other := range s.rounds {
		if other != w {
			s.drop(other)
		}
	}
	if s.rounds[w] == nil {
		s.rounds[w] = &round{actors: map[string]bool{}}
	}
	s.wake()
	s.mu.Unlock()

	sent := 0
	for {
		s.mu.Lock()
		rd, changed := s.rounds[w], s.changed
		var pending []*stsv1.Rollout
		complete := false
		if rd != nil {
			pending = rd.rollouts[sent:]
			complete = len(rd.rollouts) >= s.size
		}
		s.mu.Unlock()

		if rd == nil {
			return ErrRoundDropped
		}
		// Sent without the lock: a 25 MB rollout takes a while, and actors keep submitting.
		for _, r := range pending {
			if err := send(r); err != nil {
				return err
			}
		}
		sent += len(pending)
		if complete {
			return nil
		}
		select {
		case <-changed:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// Ack deletes w's round. Returns whether there was one.
func (s *Store) Ack(w Weights) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	held := s.drop(w)
	s.wake()
	return held
}
