// The coordinator sits between the actors and the learner.
//
// Actors submit their rollouts here, and the learner streams each round of
// them, trains, and acks it. The learner publishes each new version of the
// weights here, and actors long-poll for them, so the learner sends the weights
// once however many actors there are.
//
// It also serves Prometheus metrics over HTTP at /metrics (internal/metrics).
//
// Env: COORDINATOR_PORT [50052; 0 picks a free port], COORDINATOR_LONG_POLL_SECONDS [30],
// COORDINATOR_LEASE_SECONDS [30]: how long an actor stays in rounds without a heartbeat,
// COORDINATOR_ROUNDS_DIR [unset: in memory only]: where rounds are kept, so they survive a restart,
// COORDINATOR_METRICS_PORT [9100; 0 picks a free port],
// COORDINATOR_CHOICE_HALF_LIFE [20]: versions after which a reported pick counts half
// (internal/choices), COORDINATOR_CHOICE_FIT_SECONDS [60]: how often the rankings are refitted.
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"google.golang.org/grpc"

	"sts/coordinator/gen/stsv1"
	"sts/coordinator/internal/choices"
	"sts/coordinator/internal/metrics"
	"sts/coordinator/internal/rounds"
	"sts/coordinator/internal/server"
	"sts/coordinator/internal/weights"
)

// Rollouts are ~25 MB and weights ~110 MB, over gRPC's 4 MB default. Same limit as rpc/codec.py.
const maxMessageBytes = 512 * 1024 * 1024

// envOr returns the environment variable name, or fallback if it is unset or empty.
func envOr(name, fallback string) string {
	if value := os.Getenv(name); value != "" {
		return value
	}
	return fallback
}

func main() {
	log.SetPrefix("coordinator: ")
	log.SetFlags(0) // docker already timestamps each line

	port := envOr("COORDINATOR_PORT", "50052")
	longPollSeconds, err := strconv.ParseFloat(envOr("COORDINATOR_LONG_POLL_SECONDS", "30"), 64)
	if err != nil {
		log.Fatalf("COORDINATOR_LONG_POLL_SECONDS: %v", err)
	}
	leaseSeconds, err := strconv.ParseFloat(envOr("COORDINATOR_LEASE_SECONDS", "30"), 64)
	if err != nil || leaseSeconds <= 0 {
		log.Fatalf("COORDINATOR_LEASE_SECONDS must be a positive number, got %q", os.Getenv("COORDINATOR_LEASE_SECONDS"))
	}
	lease := time.Duration(leaseSeconds * float64(time.Second))

	metricsPort := envOr("COORDINATOR_METRICS_PORT", "9100")
	halfLife, err := strconv.ParseFloat(envOr("COORDINATOR_CHOICE_HALF_LIFE", "20"), 64)
	if err != nil {
		log.Fatalf("COORDINATOR_CHOICE_HALF_LIFE: %v", err)
	}
	fitSeconds, err := strconv.ParseFloat(envOr("COORDINATOR_CHOICE_FIT_SECONDS", "60"), 64)
	if err != nil || fitSeconds <= 0 {
		log.Fatalf("COORDINATOR_CHOICE_FIT_SECONDS must be a positive number, got %q", os.Getenv("COORDINATOR_CHOICE_FIT_SECONDS"))
	}

	listener, err := net.Listen("tcp", ":"+port)
	if err != nil {
		log.Fatalf("listen on port %s: %v", port, err)
	}
	metricsListener, err := net.Listen("tcp", ":"+metricsPort)
	if err != nil {
		log.Fatalf("listen on metrics port %s: %v", metricsPort, err)
	}

	roundStore := rounds.NewStore(lease, lease)
	if dir := os.Getenv("COORDINATOR_ROUNDS_DIR"); dir != "" {
		if roundStore, err = rounds.Open(lease, lease, dir); err != nil {
			log.Fatalf("open rounds in %s: %v", dir, err)
		}
	}
	// Expired leases are noticed within a second, so a round waits no longer than it must.
	go roundStore.Run(context.Background(), time.Second)
	weightStore, stats := weights.NewStore(), metrics.New(roundStore)
	ranker := choices.New(halfLife)
	stats.Registry.MustRegister(choices.Collector{Ranker: ranker})
	// The rankings are refitted on their own goroutine, so a fit never holds up a call.
	go ranker.Run(context.Background(), time.Duration(fitSeconds*float64(time.Second)))
	grpcServer := grpc.NewServer(grpc.MaxRecvMsgSize(maxMessageBytes), grpc.MaxSendMsgSize(maxMessageBytes))
	stsv1.RegisterActorAPIServer(grpcServer, &server.ActorAPI{
		Weights:  weightStore,
		Rounds:   roundStore,
		Metrics:  stats,
		LongPoll: time.Duration(longPollSeconds * float64(time.Second)),
	})
	stsv1.RegisterLearnerAPIServer(grpcServer, &server.LearnerAPI{
		Weights: weightStore, Rounds: roundStore, Metrics: stats, Choices: ranker})
	stsv1.RegisterStatsAPIServer(grpcServer, &server.StatsAPI{Metrics: stats, Choices: ranker})

	// Metrics are served on their own goroutine: gRPC's Serve below blocks this one.
	metricsServer := &http.Server{}
	go func() {
		if err := stats.Serve(metricsServer, metricsListener); !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("serve metrics: %v", err)
		}
	}()

	// Stop cleanly on Ctrl-C or `docker stop` (SIGTERM). Serve below blocks, so
	// the signal is waited for on a separate goroutine.
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		received := <-signals
		log.Printf("got %v, stopping", received)
		metricsServer.Close()
		grpcServer.Stop()
	}()

	// The real port, so a test that asked for port 0 can read which one it got.
	fmt.Printf("coordinator: listening on port %d, metrics on port %d, actor lease %s\n",
		listener.Addr().(*net.TCPAddr).Port, metricsListener.Addr().(*net.TCPAddr).Port, lease)
	if err := grpcServer.Serve(listener); err != nil {
		log.Fatalf("serve: %v", err)
	}
}
