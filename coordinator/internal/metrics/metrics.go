// Package metrics holds the coordinator's Prometheus metrics and serves them
// over HTTP at /metrics, where Prometheus scrapes them every few seconds.
//
// The coordinator is the only process Prometheus scrapes: it already sees
// every rollout, round and publish, so it reports on all of them, and actors
// and the learner send it their own numbers to pass on (Reported).
//
// Counters (the _total metrics) only go up, and start again from 0 when the
// coordinator restarts. That's fine: Prometheus's rate() and increase() spot
// the drop and count across it, so totals over time stay right.
package metrics

import (
	"net"
	"net/http"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
	"github.com/prometheus/client_golang/prometheus/promhttp"

	"sts/coordinator/internal/rounds"
)

// Values of the result label on coordinator_rollouts_total.
const (
	ResultAccepted  = "accepted"
	ResultRepeat    = "repeat"     // the same actor again in one round: accepted, not stored
	ResultNoWeights = "no_weights" // nothing published yet; the actor retries
)

// Refused returns the result label for a refusal of the given kind (one of
// the rounds.Refused... names), e.g. "refused_stale".
func Refused(kind string) string { return "refused_" + kind }

type Metrics struct {
	// Its own registry rather than Prometheus's global one, so every test can
	// make a fresh set without names clashing.
	Registry *prometheus.Registry

	Rollouts         *prometheus.CounterVec // by result
	RoundsCompleted  prometheus.Counter
	RoundsAcked      prometheus.Counter
	RoundRollouts    prometheus.Gauge
	WeightsVersion   prometheus.Gauge
	WeightsPublished prometheus.Counter
	LastAck          prometheus.Gauge

	// What actors and the learner report, under their own names.
	Reported *Reported
	// Stats reports received: accepted or rejected, one count per number in them.
	Stats *prometheus.CounterVec
}

// New makes the coordinator's metrics, registered and ready to serve.
// roundSize is the number of rollouts per round.
func New(roundSize int) *Metrics {
	m := &Metrics{
		Registry: prometheus.NewRegistry(),
		Rollouts: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "coordinator_rollouts_total",
			Help: "Rollouts submitted by actors, by what happened to them.",
		}, []string{"result"}),
		RoundsCompleted: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "coordinator_rounds_completed_total",
			Help: "Rounds that got their last rollout.",
		}),
		RoundsAcked: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "coordinator_rounds_acked_total",
			Help: "Rounds the learner has trained on, checkpointed and acked.",
		}),
		RoundRollouts: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "coordinator_round_rollouts",
			Help: "Rollouts held for the round in progress.",
		}),
		WeightsVersion: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "coordinator_weights_version",
			Help: "Version of the weights the learner last published (0 until it publishes after a restart).",
		}),
		WeightsPublished: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "coordinator_weights_published_total",
			Help: "New weights published by the learner (repeats of the same version not counted).",
		}),
		LastAck: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "coordinator_last_ack_timestamp_seconds",
			Help: "Unix time of the learner's last ack, or of the coordinator's start if none since.",
		}),
		Stats: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "coordinator_stats_total",
			Help: "Numbers reported by actors and the learner, by whether they were accepted.",
		}, []string{"result"}),
	}
	m.Reported = newReported(m.Registry)
	m.Stats.WithLabelValues("accepted")
	m.Stats.WithLabelValues("rejected")
	roundSizeGauge := prometheus.NewGauge(prometheus.GaugeOpts{
		Name: "coordinator_round_size",
		Help: "Rollouts per round: one per actor.",
	})
	roundSizeGauge.Set(float64(roundSize))
	// "Time since the last ack" counts from the start until there is one.
	m.LastAck.SetToCurrentTime()

	// Every result appears at 0 from the start, so a graph of refusals shows a
	// flat line rather than nothing until the first one.
	for _, result := range []string{ResultAccepted, ResultRepeat, ResultNoWeights,
		Refused(rounds.RefusedStale), Refused(rounds.RefusedFull), Refused(rounds.RefusedNoMasks)} {
		m.Rollouts.WithLabelValues(result)
	}

	m.Registry.MustRegister(m.Rollouts, m.RoundsCompleted, m.RoundsAcked, m.RoundRollouts,
		m.WeightsVersion, m.WeightsPublished, m.LastAck, roundSizeGauge, m.Stats,
		// The Go runtime's own numbers (memory, goroutines) and the process's
		// (CPU, start time), for free.
		collectors.NewGoCollector(), collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}))
	return m
}

// Serve answers GET /metrics on listener until server is closed. Run it on
// its own goroutine; it returns http.ErrServerClosed after a clean Close.
func (m *Metrics) Serve(server *http.Server, listener net.Listener) error {
	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.HandlerFor(m.Registry, promhttp.HandlerOpts{}))
	server.Handler = mux
	return server.Serve(listener)
}
