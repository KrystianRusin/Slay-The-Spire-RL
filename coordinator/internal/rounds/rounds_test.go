package rounds

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"sts/coordinator/gen/stsv1"
)

const lease = 30 * time.Second

var v7 = Weights{RunID: "run-a", Version: 7}
var v8 = Weights{RunID: "run-a", Version: 8}

// clock is a time the test moves forward by hand.
type clock struct {
	mu sync.Mutex
	t  time.Time
}

func newClock() *clock { return &clock{t: time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC)} }

func (c *clock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *clock) advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

func rollout(actor string, w Weights) *stsv1.Rollout {
	return &stsv1.Rollout{ActorId: actor, RunId: w.RunID, PolicyVersion: w.Version, NSteps: 16,
		ActionMasks: &stsv1.Tensor{Shape: []int64{16, 148}, Dtype: "bool"}}
}

// openStore returns a store past its grace period, with actors registered
// and the round for v7 open.
func openStore(actors ...string) (*Store, *clock) {
	c := newClock()
	s := newStore(lease, lease, c.now)
	c.advance(lease)
	for _, actor := range actors {
		s.Register(actor)
	}
	s.AcceptFor(v7)
	return s, c
}

// wait moves the clock on by d, with live actors heartbeating every 10 s, then ticks.
func wait(s *Store, c *clock, d time.Duration, live ...string) {
	for d > 0 {
		step := min(d, 10*time.Second)
		c.advance(step)
		d -= step
		for _, actor := range live {
			s.Heartbeat(actor)
		}
	}
	s.Tick()
}

func submit(t *testing.T, s *Store, r *stsv1.Rollout) Result {
	t.Helper()
	result, err := s.Submit(r)
	if err != nil {
		t.Fatalf("submit: %v", err)
	}
	return result
}

// refused checks that result is a refusal of the given kind (one of the
// Refused... names), with reason somewhere in its message.
func refused(t *testing.T, result Result, kind, reason string) {
	t.Helper()
	if result.Accepted || result.Refusal != kind || !strings.Contains(result.Reason, reason) {
		t.Fatalf("got accepted=%v refusal=%q reason=%q; want refused as %q with %q",
			result.Accepted, result.Refusal, result.Reason, kind, reason)
	}
}

// collect streams w into a slice of actor IDs, in the order they were sent.
func collect(ctx context.Context, s *Store, w Weights) ([]string, error) {
	var got []string
	err := s.Stream(ctx, w, func(r *stsv1.Rollout) error {
		got = append(got, r.ActorId)
		return nil
	})
	return got, err
}

// streaming starts collecting w in the background; the channel gets the actors streamed once the round ends.
func streaming(t *testing.T, s *Store, w Weights) chan []string {
	done := make(chan []string, 1)
	go func() {
		got, err := collect(context.Background(), s, w)
		if err != nil {
			t.Errorf("stream: %v", err)
		}
		done <- got
	}()
	return done
}

func stillOpen(t *testing.T, done chan []string) {
	t.Helper()
	select {
	case got := <-done:
		t.Fatalf("the round ended with %v; it should still be waiting", got)
	case <-time.After(50 * time.Millisecond):
	}
}

func ended(t *testing.T, done chan []string, want string) {
	t.Helper()
	select {
	case got := <-done:
		if strings.Join(got, ",") != want {
			t.Fatalf("streamed %v; want %s", got, want)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the round never ended")
	}
}

// The refusal rules.

func TestARolloutFromAMemberIsAccepted(t *testing.T) {
	s, _ := openStore("a", "b")

	result := submit(t, s, rollout("a", v7))

	if !result.Accepted || result.Held != 1 || result.Members != 2 || result.Complete {
		t.Fatalf("got %+v; want accepted, 1 of 2 held, not complete", result)
	}
}

func TestARolloutFromAnotherVersionIsRefusedAsStale(t *testing.T) {
	s, _ := openStore("a")

	refused(t, submit(t, s, rollout("a", Weights{"run-a", 6})), RefusedStale, "stale: made with v6 of run run-a")
}

func TestARolloutFromAnotherTrainingRunIsRefusedAsStale(t *testing.T) {
	s, _ := openStore("a")

	// Same version number, other weights: a fresh start counts from 0 again.
	refused(t, submit(t, s, rollout("a", Weights{"run-old", 7})), RefusedStale, "stale: made with v7 of run run-old")
}

func TestARolloutWithoutActionMasksIsRefused(t *testing.T) {
	s, _ := openStore("a")
	r := rollout("a", v7)
	r.ActionMasks = nil

	refused(t, submit(t, s, r), RefusedNoMasks, "no action masks")
}

func TestARolloutFromAnActorOutsideTheRoundIsRefusedAndToldToWait(t *testing.T) {
	s, _ := openStore("a")

	result := submit(t, s, rollout("stranger", v7))

	refused(t, result, RefusedNotMember, "joins the next one")
	if !result.WaitForNext {
		t.Fatal("the actor should be told to play the next version")
	}
}

func TestASecondRolloutFromAnActorIsAcceptedButNotStored(t *testing.T) {
	s, _ := openStore("a", "b")
	submit(t, s, rollout("a", v7))

	// What a retry after a lost ack looks like. Refusing it would send the
	// actor off to play this version again, though its rollout is in the round.
	result := submit(t, s, rollout("a", v7))

	if !result.Accepted || !result.Repeat || result.Held != 1 {
		t.Fatalf("got %+v; want accepted as a repeat, still 1 held", result)
	}
}

func TestNothingCanBeSubmittedBeforeWeightsArePublished(t *testing.T) {
	s := NewStore(lease, lease)

	if _, err := s.Submit(rollout("a", v7)); !errors.Is(err, ErrNoWeights) {
		t.Fatalf("got %v; want ErrNoWeights", err)
	}
}

func TestPublishingTheNextVersionMovesActorsToItsRound(t *testing.T) {
	s, _ := openStore("a")
	submit(t, s, rollout("a", v7))

	s.AcceptFor(v8)

	refused(t, submit(t, s, rollout("a", v7)), RefusedStale, "stale")
	if !submit(t, s, rollout("a", v8)).Accepted {
		t.Fatal("the v8 rollout should go into the new round")
	}
}

func TestARolloutForARoundAlreadyTrainedOnIsRefused(t *testing.T) {
	s, _ := openStore("a", "b")
	submit(t, s, rollout("a", v7))
	// The learner acked v7 before its v8 publish arrived.
	s.Ack(v7)

	result := submit(t, s, rollout("b", v7))

	refused(t, result, RefusedStale, "already been trained on")
	if !result.WaitForNext {
		t.Fatal("the actor should be told to play the next version")
	}
}

// Membership.

func TestARoundWaitsForEveryMember(t *testing.T) {
	s, _ := openStore("a", "b")
	done := streaming(t, s, v7)
	submit(t, s, rollout("a", v7))
	stillOpen(t, done)

	if !submit(t, s, rollout("b", v7)).Complete {
		t.Fatal("the last member's rollout should complete the round")
	}
	ended(t, done, "a,b")
}

func TestARoundCompletesWithoutAMemberWhoseLeaseRanOut(t *testing.T) {
	s, c := openStore("a", "b")
	done := streaming(t, s, v7)
	submit(t, s, rollout("a", v7))

	wait(s, c, lease-time.Second, "a")
	stillOpen(t, done)
	wait(s, c, 2*time.Second, "a")

	ended(t, done, "a")
	if s.Dropped() != 1 || s.Live() != 1 {
		t.Fatalf("dropped %d, live %d; want b dropped and a still live", s.Dropped(), s.Live())
	}
}

func TestHeartbeatsKeepAMemberInTheRound(t *testing.T) {
	s, c := openStore("a", "b")
	done := streaming(t, s, v7)
	submit(t, s, rollout("a", v7))

	wait(s, c, 3*lease, "a", "b")

	stillOpen(t, done)
	submit(t, s, rollout("b", v7))
	ended(t, done, "a,b")
}

func TestADroppedActorIsRefusedAndJoinsTheNextRound(t *testing.T) {
	s, c := openStore("a", "b")
	submit(t, s, rollout("a", v7))
	wait(s, c, lease+time.Second, "a")

	result := submit(t, s, rollout("b", v7))
	refused(t, result, RefusedDropped, "lease ran out")
	if !result.WaitForNext {
		t.Fatal("the actor should be told to play the next version")
	}
	if first := s.Register("b"); first != 8 {
		t.Fatalf("registering again should put b in v8's round, got v%d", first)
	}
	s.AcceptFor(v8)
	if !submit(t, s, rollout("b", v8)).Accepted {
		t.Fatal("b should be in v8's round")
	}
}

func TestAnActorRegisteringSoonAfterTheRoundOpensJoinsIt(t *testing.T) {
	s, c := openStore("a")
	wait(s, c, lease/2, "a")

	if first := s.Register("late"); first != 7 {
		t.Fatalf("got v%d; want to join v7's round", first)
	}
	done := streaming(t, s, v7)
	submit(t, s, rollout("a", v7))
	stillOpen(t, done)
	submit(t, s, rollout("late", v7))
	ended(t, done, "a,late")
}

func TestAnActorRegisteringLateJoinsTheNextRound(t *testing.T) {
	s, c := openStore("a")
	wait(s, c, lease+time.Second, "a")

	if first := s.Register("late"); first != 8 {
		t.Fatalf("got v%d; want to wait for v8", first)
	}
	refused(t, submit(t, s, rollout("late", v7)), RefusedNotMember, "joins the next one")
	if !submit(t, s, rollout("a", v7)).Complete {
		t.Fatal("the round should complete without the late actor")
	}
	s.AcceptFor(v8)
	if !submit(t, s, rollout("late", v8)).Accepted {
		t.Fatal("the late actor should be in v8's round")
	}
}

func TestTheFirstActorsToRegisterJoinARoundThatHasNoMembers(t *testing.T) {
	s, c := openStore() // the learner published before any actor started
	wait(s, c, 2*time.Minute)

	first := s.Register("a")
	wait(s, c, lease/2, "a")
	second := s.Register("b")
	wait(s, c, lease, "a", "b")
	third := s.Register("c")

	if first != 7 || second != 7 || third != 8 {
		t.Fatalf("got v%d, v%d, v%d; want 7, 7, 8", first, second, third)
	}
}

func TestAHeartbeatFromAnActorWithNoLeaseAsksItToRegister(t *testing.T) {
	s, c := openStore("a")

	if s.Heartbeat("stranger") {
		t.Fatal("an actor that never registered should be told to register")
	}
	wait(s, c, lease+time.Second)
	if s.Heartbeat("a") {
		t.Fatal("an actor whose lease ran out should be told to register")
	}
}

// After a restart.

func TestNoRoundCompletesDuringTheGracePeriod(t *testing.T) {
	c := newClock()
	s := newStore(lease, lease, c.now)
	s.Register("a")
	s.AcceptFor(v7)
	done := streaming(t, s, v7)

	submit(t, s, rollout("a", v7))
	stillOpen(t, done)

	wait(s, c, lease)
	ended(t, done, "a")
}

func TestAnActorSubmittingDuringTheGracePeriodJoinsTheRound(t *testing.T) {
	c := newClock()
	s := newStore(lease, lease, c.now)
	s.AcceptFor(v7)

	// It was in the round before the restart; its heartbeat hasn't re-registered it yet.
	if !submit(t, s, rollout("a", v7)).Accepted {
		t.Fatal("a rollout during the grace period should be taken")
	}
}

// Streaming and acking.

func TestARoundIsSentAgainUntilItIsAcked(t *testing.T) {
	s, _ := openStore("a")
	submit(t, s, rollout("a", v7))

	first, _ := collect(context.Background(), s, v7)
	again, _ := collect(context.Background(), s, v7) // a learner that died before acking

	if len(first) != 1 || len(again) != 1 {
		t.Fatalf("streamed %v then %v; want the round both times", first, again)
	}
	if !s.Ack(v7) {
		t.Fatal("ack should have found the round")
	}
	if s.Ack(v7) {
		t.Fatal("a second ack should find nothing")
	}
}

func TestAskingForARoundDropsEveryOtherRound(t *testing.T) {
	s, _ := openStore("a")
	submit(t, s, rollout("a", v7))
	// The learner trained v7, published v8, and died before acking v7.
	s.AcceptFor(v8)

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	collect(ctx, s, v8) // nothing for v8 yet; times out

	if s.Ack(v7) {
		t.Fatal("v7's round should have been dropped when the learner asked for v8")
	}
}

func TestAStreamEndsWhenTheLearnerHangsUp(t *testing.T) {
	s, _ := openStore("a")
	ctx, cancel := context.WithCancel(context.Background())
	result := make(chan error)
	go func() {
		_, err := collect(ctx, s, v7)
		result <- err
	}()

	cancel()

	select {
	case err := <-result:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("got %v; want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the stream kept waiting after the learner hung up")
	}
}

func TestManyActorsSubmittingAtOnceFillTheRoundWithItsMembers(t *testing.T) {
	const members = 16
	var names []string
	for i := range members {
		names = append(names, fmt.Sprintf("member-%d", i))
	}
	s, _ := openStore(names...)
	var wg sync.WaitGroup
	var mu sync.Mutex
	accepted, completed := 0, 0
	for i := range 2 * members {
		wg.Add(1)
		go func() {
			defer wg.Done()
			actor := fmt.Sprintf("member-%d", i)
			if i >= members {
				actor = fmt.Sprintf("stranger-%d", i)
			}
			result, _ := s.Submit(rollout(actor, v7))
			mu.Lock()
			defer mu.Unlock()
			if result.Accepted {
				accepted++
			}
			if result.Complete {
				completed++
			}
		}()
	}
	wg.Wait()

	got, err := collect(context.Background(), s, v7)
	if err != nil || accepted != members || completed != 1 || len(got) != members {
		t.Fatalf("accepted %d, completed %d times, streamed %d (err %v); want %d, 1, %d",
			accepted, completed, len(got), err, members, members)
	}
}

// Kept on disk.

func openOn(t *testing.T, dir string, c *clock, actors ...string) *Store {
	t.Helper()
	s, err := open(lease, lease, dir, c.now)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	for _, actor := range actors {
		s.Register(actor)
	}
	s.AcceptFor(v7)
	return s
}

func files(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read dir: %v", err)
	}
	var names []string
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	return names
}

func TestARoundSurvivesTheStoreBeingOpenedAgain(t *testing.T) {
	dir := t.TempDir()
	c := newClock()
	s := openOn(t, dir, c, "a", "b", "c")
	submit(t, s, rollout("a", v7))
	submit(t, s, rollout("b", v7))

	again := openOn(t, dir, c, "c") // a and b's rollouts are on disk; c registers again
	wait(again, c, lease, "c")
	if result := submit(t, again, rollout("c", v7)); !result.Complete {
		t.Fatalf("the round should be complete with the two reloaded rollouts, got %+v", result)
	}
	got, err := collect(context.Background(), again, v7)
	if err != nil || strings.Join(got, ",") != "a,b,c" {
		t.Fatalf("streamed %v (%v), want a,b,c in arrival order", got, err)
	}
}

func TestAnActorSendingAgainAfterARestartIsARepeat(t *testing.T) {
	dir := t.TempDir()
	c := newClock()
	submit(t, openOn(t, dir, c, "a", "b"), rollout("a", v7))

	if result := submit(t, openOn(t, dir, c), rollout("a", v7)); !result.Accepted || !result.Repeat {
		t.Fatalf("got %+v, want accepted as a repeat", result)
	}
}

func TestHalfWrittenAndUnreadableFilesAreDeletedOnOpen(t *testing.T) {
	dir := t.TempDir()
	c := newClock()
	submit(t, openOn(t, dir, c, "a", "b"), rollout("a", v7))
	os.WriteFile(filepath.Join(dir, "run-a-v000000000007-0001-b.pb.tmp"), []byte("half"), 0o644)
	os.WriteFile(filepath.Join(dir, "run-a-v000000000007-0002-c.pb"), []byte("\xff\xff garbage"), 0o644)

	s := openOn(t, dir, c, "b")
	if names := files(t, dir); len(names) != 1 {
		t.Fatalf("files left: %v, want only a's", names)
	}
	wait(s, c, lease, "b")
	if result := submit(t, s, rollout("b", v7)); !result.Complete {
		t.Fatalf("got %+v, want b to complete the round after a", result)
	}
}

func TestAckingARoundDeletesItsFiles(t *testing.T) {
	dir := t.TempDir()
	s := openOn(t, dir, newClock(), "a", "b")
	submit(t, s, rollout("a", v7))
	s.Ack(v7)
	if names := files(t, dir); len(names) != 0 {
		t.Fatalf("files left after the ack: %v", names)
	}
}

func TestAskingForAnotherRoundDeletesTheOldRoundsFiles(t *testing.T) {
	dir := t.TempDir()
	c := newClock()
	submit(t, openOn(t, dir, c, "a", "b"), rollout("a", v7))

	s := openOn(t, dir, c, "a")
	s.AcceptFor(v8)
	submit(t, s, rollout("a", v8))
	wait(s, c, lease, "a")
	if _, err := collect(context.Background(), s, v8); err != nil {
		t.Fatalf("stream: %v", err)
	}
	names := files(t, dir)
	if len(names) != 1 || !strings.Contains(names[0], "v000000000008") {
		t.Fatalf("files left: %v, want only v8's", names)
	}
}
