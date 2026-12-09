package server

import (
	"context"
	"io"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"sts/coordinator/gen/stsv1"
	"sts/coordinator/internal/choices"
	"sts/coordinator/internal/metrics"
	"sts/coordinator/internal/rounds"
	"sts/coordinator/internal/weights"
)

// The two services sharing one set of stores and metrics, as main wires them.
func services(roundSize int) (*ActorAPI, *LearnerAPI, *metrics.Metrics) {
	w, r, m := weights.NewStore(), rounds.NewStore(roundSize), metrics.New(roundSize)
	return &ActorAPI{Weights: w, Rounds: r, Metrics: m, LongPoll: time.Second},
		&LearnerAPI{Weights: w, Rounds: r, Metrics: m, Choices: choices.New(20)}, m
}

func publish(t *testing.T, l *LearnerAPI, version int64) {
	t.Helper()
	_, err := l.PublishWeights(context.Background(), &stsv1.Weights{
		Version: version, RunId: "run-a", Config: &stsv1.PolicyConfig{}, StateDict: []byte{1}})
	if err != nil {
		t.Fatalf("publish: %v", err)
	}
}

func submit(a *ActorAPI, actor string, version int64) {
	a.SubmitRollout(context.Background(), &stsv1.Rollout{ActorId: actor, RunId: "run-a", PolicyVersion: version,
		NSteps: 16, ActionMasks: &stsv1.Tensor{Shape: []int64{16, 148}, Dtype: "bool"}})
}

func rollouts(m *metrics.Metrics, result string) float64 {
	return testutil.ToFloat64(m.Rollouts.WithLabelValues(result))
}

func TestRolloutsAreCountedByWhatHappenedToThem(t *testing.T) {
	actors, learner, m := services(2)

	submit(actors, "a", 3) // before any weights
	publish(t, learner, 3)
	submit(actors, "a", 3)
	submit(actors, "a", 3) // a retry: repeat
	submit(actors, "b", 2) // stale
	submit(actors, "b", 3) // completes the round of 2
	submit(actors, "c", 3) // round full

	for result, want := range map[string]float64{
		metrics.ResultNoWeights:              1,
		metrics.ResultAccepted:               2,
		metrics.ResultRepeat:                 1,
		metrics.Refused(rounds.RefusedStale): 1,
		metrics.Refused(rounds.RefusedFull):  1,
	} {
		if got := rollouts(m, result); got != want {
			t.Errorf("rollouts %s = %v, want %v", result, got, want)
		}
	}
	if got := testutil.ToFloat64(m.RoundsCompleted); got != 1 {
		t.Errorf("rounds completed = %v, want 1", got)
	}
	if got := testutil.ToFloat64(m.RoundRollouts); got != 2 {
		t.Errorf("round rollouts = %v, want 2", got)
	}
}

func TestPublishSetsTheVersionAndEmptiesTheRound(t *testing.T) {
	actors, learner, m := services(2)
	publish(t, learner, 3)
	submit(actors, "a", 3)

	publish(t, learner, 4)
	publish(t, learner, 4) // a repeat publish changes nothing

	if got := testutil.ToFloat64(m.WeightsVersion); got != 4 {
		t.Errorf("version = %v, want 4", got)
	}
	if got := testutil.ToFloat64(m.WeightsPublished); got != 2 {
		t.Errorf("published = %v, want 2", got)
	}
	if got := testutil.ToFloat64(m.RoundRollouts); got != 0 {
		t.Errorf("round rollouts = %v, want 0", got)
	}
}

func TestVersionOnlyRepliesWithoutTheWeights(t *testing.T) {
	actors, learner, _ := services(2)
	publish(t, learner, 3)

	w, err := actors.GetWeights(context.Background(), &stsv1.GetWeightsRequest{ActorId: "a", MinVersion: 3, VersionOnly: true})
	if err != nil {
		t.Fatalf("GetWeights: %v", err)
	}
	if w.Version != 3 || w.RunId != "run-a" || w.Config == nil || len(w.StateDict) != 0 {
		t.Errorf("got version %d run %q config %v and %d weight bytes, want 3, run-a, a config and none",
			w.Version, w.RunId, w.Config, len(w.StateDict))
	}

	full, _ := actors.GetWeights(context.Background(), &stsv1.GetWeightsRequest{ActorId: "a", MinVersion: 3})
	if len(full.StateDict) == 0 {
		t.Error("the version-only reply emptied the stored weights")
	}
}

func TestAnAckIsCountedAndTimestamped(t *testing.T) {
	_, learner, m := services(1)
	before := testutil.ToFloat64(m.LastAck)
	time.Sleep(10 * time.Millisecond)

	learner.AckRound(context.Background(), &stsv1.AckRoundRequest{RunId: "run-a", PolicyVersion: 3})

	if got := testutil.ToFloat64(m.RoundsAcked); got != 1 {
		t.Errorf("rounds acked = %v, want 1", got)
	}
	if after := testutil.ToFloat64(m.LastAck); after <= before {
		t.Errorf("last ack %v should be after the start %v", after, before)
	}
}

func TestMetricsAreServedOverHTTP(t *testing.T) {
	actors, learner, m := services(1)
	publish(t, learner, 5)
	submit(actors, "a", 5)

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	server := &http.Server{}
	go m.Serve(server, listener)
	defer server.Close()

	response, err := http.Get("http://" + listener.Addr().String() + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(response.Body)
	response.Body.Close()

	for _, line := range []string{
		`coordinator_rollouts_total{result="accepted"} 1`,
		`coordinator_weights_version 5`,
		`coordinator_round_size 1`,
	} {
		if !strings.Contains(string(body), line) {
			t.Errorf("/metrics is missing %q", line)
		}
	}
}

func TestAReportAppliesWhatItCanAndCountsTheRest(t *testing.T) {
	_, _, m := services(1)
	stats := &StatsAPI{Metrics: m, Choices: choices.New(20)}

	ack, err := stats.ReportStats(context.Background(), &stsv1.StatsReport{
		Source: "actor-a",
		Counters: []*stsv1.Stat{
			{Name: "episodes_total", Labels: map[string]string{"character": "Defect"}, Value: 1},
			{Name: "episodes_total", Value: -1}, // rejected
		},
		Gauges: []*stsv1.Stat{{Name: "learner_value_loss", Value: 0.5}},
		Choices: []*stsv1.Choice{
			{Name: "cards", Context: "Defect", Chosen: "a", Options: []string{"a", "b"}},
			{Name: "cards", Context: "Defect", Chosen: "z", Options: []string{"a", "b"}}, // rejected
		},
	})

	if err != nil || ack.Accepted != 3 || ack.Rejected != 2 || ack.Error == "" {
		t.Fatalf("got %+v, %v; want 3 accepted, 2 rejected with a reason", ack, err)
	}
	if got := testutil.ToFloat64(m.Stats.WithLabelValues("rejected")); got != 2 {
		t.Errorf("rejected stats = %v, want 2", got)
	}
}
