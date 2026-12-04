// Package rounds holds actors' rollouts until the learner has trained on them.
//
// A round is one rollout per actor, all played with the same weights, named by
// (run ID, version). Actors may only submit rollouts made with the weights most
// recently published. The learner streams a round, trains on it, and acks it;
// only the ack deletes it, so a learner that dies mid-round gets it again.
package rounds

import (
	"context"
	"errors"
	"fmt"
	"sync"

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
	size int // rollouts per round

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
			delete(s.rounds, other)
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
			complete = len(rd.rollouts) == s.size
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
	_, held := s.rounds[w]
	delete(s.rounds, w)
	s.wake()
	return held
}
