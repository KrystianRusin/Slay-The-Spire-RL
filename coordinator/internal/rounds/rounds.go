// Package rounds holds actors' rollouts until the learner has trained on them.
//
// A round is one rollout from each of its members, all played with the same
// weights, named by (run ID, version). Actors may only submit rollouts made
// with the weights most recently published. The learner streams a round,
// trains on it, and acks it; only the ack deletes it, so a learner that dies
// mid-round gets it again.
//
// Membership: an actor registers, then heartbeats; each heartbeat renews its
// lease. A round's members are the actors with a live lease when it opens
// (its weights are published), plus any that register within one lease of
// that, or of its first member joining. Later ones join the next round. A
// round is complete once every member has submitted or let its lease run out;
// a member whose lease ran out is dropped from the round. For a grace period
// after the store is made (one lease, in the coordinator), no round completes,
// so actors that were live before a coordinator restart can register again first.
//
// A store opened on a folder also writes each accepted rollout there before
// Submit returns, and reads them back when it is opened again, so a round
// survives the coordinator restarting. Each rollout is written to a .tmp file
// and renamed to .pb once whole, so a .pb file is never half written. The
// actors whose rollouts are reloaded are members of their round.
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
	"time"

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
	rollouts  []*stsv1.Rollout // in arrival order
	files     []string         // where each rollout is on disk, when the store has a folder
	submitted map[string]bool
	members   map[string]bool
	dropped   map[string]bool // members whose lease ran out before they submitted
	joinUntil time.Time       // until when a registering actor joins this round
	completed bool
}

func newRound() *round {
	return &round{submitted: map[string]bool{}, members: map[string]bool{}, dropped: map[string]bool{}}
}

// Why a rollout was refused, as a short fixed name (Result.Reason has the details).
const (
	RefusedNoMasks   = "no_masks"
	RefusedStale     = "stale"
	RefusedNotMember = "not_member"
	RefusedDropped   = "dropped"
)

// Result of a submit. A repeat (the same actor again in one round) is
// accepted but not stored: it's almost always a retry after a lost ack.
type Result struct {
	Accepted    bool
	Repeat      bool
	Refusal     string // one of the Refused... names, when refused
	Reason      string // why it was refused, for people
	WaitForNext bool   // refused for this round: the actor should play the next version
	Held        int    // rollouts in the round after this one
	Members     int    // actors in the round
	Complete    bool   // this one completed the round
}

// Store is safe to use from many goroutines: gRPC serves every call on its own.
type Store struct {
	lease time.Duration
	dir   string // where accepted rollouts are written; "" keeps them in memory only
	now   func() time.Time

	mu         sync.Mutex
	graceUntil time.Time
	leases     map[string]time.Time // actor -> when its lease runs out
	dropped    int                  // members dropped from rounds, ever
	completed  int                  // rounds completed, ever
	accepting  *Weights             // the weights Submit takes rollouts for; nil until weights are published
	rounds     map[Weights]*round
	// Closed and replaced whenever a round changes, which wakes every
	// streaming learner to look again.
	changed chan struct{}
}

// NewStore returns a store that keeps its rounds in memory only.
func NewStore(lease, grace time.Duration) *Store { return newStore(lease, grace, time.Now) }

func newStore(lease, grace time.Duration, now func() time.Time) *Store {
	return &Store{lease: lease, now: now, graceUntil: now().Add(grace), leases: map[string]time.Time{},
		rounds: map[Weights]*round{}, changed: make(chan struct{})}
}

// Open returns a store that keeps its rounds in dir, holding the rollouts
// already there. Leftover .tmp files and files that don't parse are deleted.
func Open(lease, grace time.Duration, dir string) (*Store, error) {
	return open(lease, grace, dir, time.Now)
}

func open(lease, grace time.Duration, dir string, now func() time.Time) (*Store, error) {
	s := newStore(lease, grace, now)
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
			rd = newRound()
			s.rounds[w] = rd
		}
		rd.submitted[r.ActorId] = true
		rd.members[r.ActorId] = true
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

func (s *Store) wake() {
	close(s.changed)
	s.changed = make(chan struct{})
}

func (s *Store) inGrace() bool { return s.now().Before(s.graceUntil) }

func (s *Store) live(actor string) bool {
	expires, ok := s.leases[actor]
	return ok && s.now().Before(expires)
}

func (s *Store) liveActors() map[string]bool {
	live := map[string]bool{}
	for actor := range s.leases {
		if s.live(actor) {
			live[actor] = true
		}
	}
	return live
}

// expire forgets actors whose lease has run out and drops them from every
// round they hadn't submitted to. Callers hold s.mu.
func (s *Store) expire() {
	for actor := range s.leases {
		if !s.live(actor) {
			delete(s.leases, actor)
		}
	}
	if s.inGrace() {
		return
	}
	for w, rd := range s.rounds {
		for actor := range rd.members {
			if !rd.submitted[actor] && !s.live(actor) {
				delete(rd.members, actor)
				rd.dropped[actor] = true
				s.dropped++
				log.Printf("actor %s let its lease run out: dropped from the round for v%d", actor, w.Version)
			}
		}
	}
}

// complete reports whether every member of w's round has submitted, and
// counts and logs the round the first time it is. Callers hold s.mu, after expire.
func (s *Store) complete(w Weights, rd *round) bool {
	if s.inGrace() || len(rd.rollouts) == 0 {
		return false
	}
	for actor := range rd.members {
		if !rd.submitted[actor] {
			return false
		}
	}
	if !rd.completed {
		rd.completed = true
		s.completed++
		log.Printf("round for v%d complete: %d rollouts, %d dropped", w.Version, len(rd.rollouts), len(rd.dropped))
	}
	return true
}

// Register makes actor live and says which version it plays its first
// rollout with: the open round's if it joins that one, else the next.
// 0 if nothing has been published yet.
func (s *Store) Register(actor string) int64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	s.leases[actor] = now.Add(s.lease)
	if s.accepting == nil {
		return 0
	}
	rd := s.rounds[*s.accepting]
	if rd == nil {
		return s.accepting.Version
	}
	if rd.members[actor] {
		return s.accepting.Version
	}
	if rd.dropped[actor] {
		return s.accepting.Version + 1
	}
	if len(rd.members) == 0 {
		rd.joinUntil = now.Add(s.lease)
	}
	if now.Before(rd.joinUntil) || s.inGrace() {
		rd.members[actor] = true
		s.wake()
		return s.accepting.Version
	}
	return s.accepting.Version + 1
}

// Heartbeat renews actor's lease. False if it has none (never registered, it
// ran out, or the coordinator restarted): the actor should register again.
func (s *Store) Heartbeat(actor string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.live(actor) {
		return false
	}
	s.leases[actor] = s.now().Add(s.lease)
	return true
}

// Tick drops members whose lease has run out and wakes streaming learners,
// so a round can complete without them. Run calls it every interval.
func (s *Store) Tick() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.expire()
	for w, rd := range s.rounds {
		s.complete(w, rd)
	}
	s.wake()
}

// Run calls Tick every interval until ctx is done.
func (s *Store) Run(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ticker.C:
			s.Tick()
		case <-ctx.Done():
			return
		}
	}
}

func (s *Store) Lease() time.Duration { return s.lease }

// Live is how many actors have a live lease.
func (s *Store) Live() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.liveActors())
}

// Dropped is how many members have been dropped from rounds since the store was made.
func (s *Store) Dropped() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.dropped
}

// Completed is how many rounds have completed since the store was made.
func (s *Store) Completed() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.completed
}

// RoundMembers is how many actors are in the open round.
func (s *Store) RoundMembers() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.accepting == nil || s.rounds[*s.accepting] == nil {
		return 0
	}
	return len(s.rounds[*s.accepting].members)
}

// AcceptFor sets which weights Submit takes rollouts for: the weights just
// published, since those are what actors play with next. Rollouts made with
// any other weights are refused as stale. Called on every publish; every
// live actor is a member of w's round.
func (s *Store) AcceptFor(w Weights) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.accepting = &w
	rd := s.rounds[w]
	if rd == nil {
		rd = newRound()
		s.rounds[w] = rd
	}
	if rd.joinUntil.IsZero() {
		rd.joinUntil = s.now().Add(s.lease)
	}
	for actor := range s.liveActors() {
		if !rd.dropped[actor] {
			rd.members[actor] = true
		}
	}
	s.wake()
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
		return Result{Refusal: RefusedStale, WaitForNext: true,
			Reason: fmt.Sprintf("the round for v%d has already been trained on", made.Version)}, nil
	}
	s.expire()
	if rd.submitted[r.ActorId] {
		return Result{Accepted: true, Repeat: true, Held: len(rd.rollouts), Members: len(rd.members),
			Reason: fmt.Sprintf("already holding this actor's rollout for v%d", made.Version)}, nil
	}
	switch {
	case rd.dropped[r.ActorId]:
		return Result{Refusal: RefusedDropped, WaitForNext: true,
			Reason: fmt.Sprintf("dropped from the round for v%d: its lease ran out", made.Version)}, nil
	case !rd.members[r.ActorId] && s.inGrace():
		rd.members[r.ActorId] = true
	case !rd.members[r.ActorId]:
		return Result{Refusal: RefusedNotMember, WaitForNext: true,
			Reason: fmt.Sprintf("not in the round for v%d: it joins the next one", made.Version)}, nil
	}
	if s.dir != "" {
		path, err := s.write(r, len(rd.rollouts))
		if err != nil {
			return Result{}, fmt.Errorf("write rollout: %w", err)
		}
		rd.files = append(rd.files, path)
	}
	s.leases[r.ActorId] = s.now().Add(s.lease)
	rd.submitted[r.ActorId] = true
	rd.rollouts = append(rd.rollouts, r)
	s.wake()
	return Result{Accepted: true, Held: len(rd.rollouts), Members: len(rd.members), Complete: s.complete(made, rd)}, nil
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
		s.rounds[w] = newRound()
	}
	s.wake()
	s.mu.Unlock()

	sent := 0
	for {
		s.mu.Lock()
		s.expire()
		rd, changed := s.rounds[w], s.changed
		var pending []*stsv1.Rollout
		complete := false
		if rd != nil {
			pending = rd.rollouts[sent:]
			complete = s.complete(w, rd)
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
