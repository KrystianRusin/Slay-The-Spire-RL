package rounds

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"sts/coordinator/gen/stsv1"
)

var v7 = Weights{RunID: "run-a", Version: 7}

func rollout(actor string, w Weights) *stsv1.Rollout {
	return &stsv1.Rollout{ActorId: actor, RunId: w.RunID, PolicyVersion: w.Version, NSteps: 16,
		ActionMasks: &stsv1.Tensor{Shape: []int64{16, 148}, Dtype: "bool"}}
}

func openStore(size int) *Store {
	s := NewStore(size)
	s.AcceptFor(v7)
	return s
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

// The refusal rules.

func TestARolloutForTheOpenRoundIsAccepted(t *testing.T) {
	s := openStore(2)

	result := submit(t, s, rollout("a", v7))

	if !result.Accepted || result.Held != 1 || result.Complete {
		t.Fatalf("got %+v; want accepted, 1 held, not complete", result)
	}
}

func TestARolloutFromAnotherVersionIsRefusedAsStale(t *testing.T) {
	s := openStore(2)

	refused(t, submit(t, s, rollout("a", Weights{"run-a", 6})), RefusedStale, "stale: made with v6 of run run-a")
}

func TestARolloutFromAnotherTrainingRunIsRefusedAsStale(t *testing.T) {
	s := openStore(2)

	// Same version number, other weights: a fresh start counts from 0 again.
	refused(t, submit(t, s, rollout("a", Weights{"run-old", 7})), RefusedStale, "stale: made with v7 of run run-old")
}

func TestARolloutWithoutActionMasksIsRefused(t *testing.T) {
	s := openStore(2)
	r := rollout("a", v7)
	r.ActionMasks = nil

	refused(t, submit(t, s, r), RefusedNoMasks, "no action masks")
}

func TestAFullRoundRefusesAnotherActor(t *testing.T) {
	s := openStore(1)
	if !submit(t, s, rollout("a", v7)).Complete {
		t.Fatal("one rollout should complete a round of one")
	}

	refused(t, submit(t, s, rollout("b", v7)), RefusedFull, "already full")
}

func TestASecondRolloutFromAnActorIsAcceptedButNotStored(t *testing.T) {
	s := openStore(2)
	submit(t, s, rollout("a", v7))

	// What a retry after a lost ack looks like. Refusing it would send the
	// actor off to play this version again, though its rollout is in the round.
	result := submit(t, s, rollout("a", v7))

	if !result.Accepted || !result.Repeat || result.Held != 1 {
		t.Fatalf("got %+v; want accepted as a repeat, still 1 held", result)
	}
}

func TestNothingCanBeSubmittedBeforeWeightsArePublished(t *testing.T) {
	s := NewStore(1)

	if _, err := s.Submit(rollout("a", v7)); !errors.Is(err, ErrNoWeights) {
		t.Fatalf("got %v; want ErrNoWeights", err)
	}
}

func TestPublishingTheNextVersionMovesActorsToItsRound(t *testing.T) {
	s := openStore(1)
	submit(t, s, rollout("a", v7))
	v8 := Weights{"run-a", 8}

	s.AcceptFor(v8)

	refused(t, submit(t, s, rollout("a", v7)), RefusedStale, "stale")
	if !submit(t, s, rollout("a", v8)).Accepted {
		t.Fatal("the v8 rollout should go into the new round")
	}
}

// Streaming and acking.

func TestAStreamSendsTheRoundAsItArrivesThenEnds(t *testing.T) {
	s := openStore(2)
	submit(t, s, rollout("a", v7))
	done := make(chan []string)
	go func() {
		got, err := collect(context.Background(), s, v7)
		if err != nil {
			t.Errorf("stream: %v", err)
		}
		done <- got
	}()

	select {
	case <-done:
		t.Fatal("the stream ended before the round was complete")
	case <-time.After(50 * time.Millisecond):
	}
	submit(t, s, rollout("b", v7))

	select {
	case got := <-done:
		if strings.Join(got, ",") != "a,b" {
			t.Fatalf("streamed %v; want [a b]", got)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the stream never ended after the round completed")
	}
}

func TestARoundIsSentAgainUntilItIsAcked(t *testing.T) {
	s := openStore(1)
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
	s := openStore(1)
	submit(t, s, rollout("a", v7))
	// The learner trained v7, published v8, and died before acking v7.
	v8 := Weights{"run-a", 8}
	s.AcceptFor(v8)

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	collect(ctx, s, v8) // nothing for v8 yet; times out

	if s.Ack(v7) {
		t.Fatal("v7's round should have been dropped when the learner asked for v8")
	}
}

func TestAStreamEndsWhenTheLearnerHangsUp(t *testing.T) {
	s := openStore(2)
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

func TestManyActorsSubmittingAtOnceFillTheRoundExactly(t *testing.T) {
	const actors = 32
	s := openStore(actors / 2)
	var wg sync.WaitGroup
	var mu sync.Mutex
	accepted := 0
	for i := range actors {
		wg.Add(1)
		go func() {
			defer wg.Done()
			result, _ := s.Submit(rollout(string(rune('A'+i)), v7))
			if result.Accepted {
				mu.Lock()
				accepted++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()

	got, err := collect(context.Background(), s, v7)
	if err != nil || accepted != actors/2 || len(got) != actors/2 {
		t.Fatalf("accepted %d, streamed %d (err %v); want %d of each", accepted, len(got), err, actors/2)
	}
}

// Kept on disk.

func openOn(t *testing.T, size int, dir string) *Store {
	t.Helper()
	s, err := Open(size, dir)
	if err != nil {
		t.Fatalf("open: %v", err)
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
	s := openOn(t, 3, dir)
	submit(t, s, rollout("a", v7))
	submit(t, s, rollout("b", v7))

	again := openOn(t, 3, dir)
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
	submit(t, openOn(t, 2, dir), rollout("a", v7))

	if result := submit(t, openOn(t, 2, dir), rollout("a", v7)); !result.Accepted || !result.Repeat {
		t.Fatalf("got %+v, want accepted as a repeat", result)
	}
}

func TestHalfWrittenAndUnreadableFilesAreDeletedOnOpen(t *testing.T) {
	dir := t.TempDir()
	submit(t, openOn(t, 2, dir), rollout("a", v7))
	os.WriteFile(filepath.Join(dir, "run-a-v000000000007-0001-b.pb.tmp"), []byte("half"), 0o644)
	os.WriteFile(filepath.Join(dir, "run-a-v000000000007-0002-c.pb"), []byte("\xff\xff garbage"), 0o644)

	s := openOn(t, 2, dir)
	if names := files(t, dir); len(names) != 1 {
		t.Fatalf("files left: %v, want only a's", names)
	}
	if result := submit(t, s, rollout("b", v7)); !result.Complete {
		t.Fatalf("got %+v, want b to complete the round after a", result)
	}
}

func TestAckingARoundDeletesItsFiles(t *testing.T) {
	dir := t.TempDir()
	s := openOn(t, 2, dir)
	submit(t, s, rollout("a", v7))
	s.Ack(v7)
	if names := files(t, dir); len(names) != 0 {
		t.Fatalf("files left after the ack: %v", names)
	}
}

func TestAskingForAnotherRoundDeletesTheOldRoundsFiles(t *testing.T) {
	dir := t.TempDir()
	submit(t, openOn(t, 2, dir), rollout("a", v7))

	s := openOn(t, 1, dir)
	v8 := Weights{RunID: "run-a", Version: 8}
	s.AcceptFor(v8)
	submit(t, s, rollout("a", v8))
	if _, err := collect(context.Background(), s, v8); err != nil {
		t.Fatalf("stream: %v", err)
	}
	names := files(t, dir)
	if len(names) != 1 || !strings.Contains(names[0], "v000000000008") {
		t.Fatalf("files left: %v, want only v8's", names)
	}
}
