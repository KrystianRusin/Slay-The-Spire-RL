// Package server implements the services in rpc/learner.proto: ActorAPI
// (called by actors), LearnerAPI (called by the learner) and StatsAPI (both).
package server

import (
	"context"
	"errors"
	"log"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	"sts/coordinator/gen/stsv1"
	"sts/coordinator/internal/choices"
	"sts/coordinator/internal/metrics"
	"sts/coordinator/internal/rounds"
	"sts/coordinator/internal/weights"
)

type ActorAPI struct {
	// Required by gRPC-Go: answers "unimplemented" for any RPC this type doesn't define.
	stsv1.UnimplementedActorAPIServer
	Weights *weights.Store
	Rounds  *rounds.Store
	Metrics *metrics.Metrics
	// The longest a GetWeights call is held open before answering "not yet".
	LongPoll time.Duration
}

func (a *ActorAPI) GetWeights(ctx context.Context, req *stsv1.GetWeightsRequest) (*stsv1.Weights, error) {
	w, ok, err := a.Weights.Wait(ctx, req.MinVersion, req.RunId, a.LongPoll)
	if err != nil {
		// The actor's call ended (it hung up, or its deadline passed) while waiting.
		return nil, status.FromContextError(err).Err()
	}
	if ok && req.VersionOnly {
		return &stsv1.Weights{Version: w.Version, RunId: w.RunId, Config: w.Config}, nil
	}
	if ok {
		log.Printf("actor %s fetched weights v%d", req.ActorId, w.Version)
	}
	return w, nil
}

func (a *ActorAPI) Register(ctx context.Context, req *stsv1.RegisterRequest) (*stsv1.Registration, error) {
	if req.ActorId == "" {
		return nil, status.Error(codes.InvalidArgument, "actor_id is required")
	}
	first := a.Rounds.Register(req.ActorId)
	log.Printf("actor %s registered, first rollout with v%d", req.ActorId, first)
	return &stsv1.Registration{FirstVersion: first, LeaseSeconds: a.Rounds.Lease().Seconds()}, nil
}

func (a *ActorAPI) Heartbeat(ctx context.Context, req *stsv1.HeartbeatRequest) (*stsv1.HeartbeatReply, error) {
	return &stsv1.HeartbeatReply{Known: a.Rounds.Heartbeat(req.ActorId)}, nil
}

func (a *ActorAPI) SubmitRollout(ctx context.Context, r *stsv1.Rollout) (*stsv1.SubmitAck, error) {
	result, err := a.Rounds.Submit(r)
	if errors.Is(err, rounds.ErrNoWeights) {
		// Just restarted: the learner republishes within seconds, and the actor retries on UNAVAILABLE.
		a.Metrics.Rollouts.WithLabelValues(metrics.ResultNoWeights).Inc()
		return nil, status.Error(codes.Unavailable, err.Error())
	}
	if err != nil {
		log.Printf("could not keep rollout from actor %s: %v", r.ActorId, err)
		return nil, status.Error(codes.Unavailable, err.Error())
	}
	switch {
	case !result.Accepted:
		a.Metrics.Rollouts.WithLabelValues(metrics.Refused(result.Refusal)).Inc()
		log.Printf("REFUSED rollout from actor %s: %s", r.ActorId, result.Reason)
	case result.Repeat:
		a.Metrics.Rollouts.WithLabelValues(metrics.ResultRepeat).Inc()
		log.Printf("repeat rollout from actor %s for v%d, already held; not stored", r.ActorId, r.PolicyVersion)
	default:
		a.Metrics.Rollouts.WithLabelValues(metrics.ResultAccepted).Inc()
		a.Metrics.RoundRollouts.Set(float64(result.Held))
		log.Printf("rollout from actor %s for v%d: %d steps, %.1f MB, round %d/%d",
			r.ActorId, r.PolicyVersion, r.NSteps, float64(proto.Size(r))/1e6, result.Held, result.Members)
	}
	return &stsv1.SubmitAck{Accepted: result.Accepted, Reason: result.Reason, WaitForNext: result.WaitForNext}, nil
}

type LearnerAPI struct {
	stsv1.UnimplementedLearnerAPIServer
	Weights *weights.Store
	Rounds  *rounds.Store
	Metrics *metrics.Metrics
	Choices *choices.Ranker // told of each new version, to decay older picks
}

func (l *LearnerAPI) StreamRollouts(req *stsv1.StreamRolloutsRequest, stream stsv1.LearnerAPI_StreamRolloutsServer) error {
	if req.WorldSize > 1 {
		return status.Error(codes.Unimplemented, "only one learner (world_size 1) is supported")
	}
	if req.WorldSize != 1 || req.Rank != 0 {
		return status.Errorf(codes.InvalidArgument, "rank %d of world_size %d", req.Rank, req.WorldSize)
	}
	w := rounds.Weights{RunID: req.RunId, Version: req.PolicyVersion}
	log.Printf("learner is waiting for the round for %s", w)

	err := l.Rounds.Stream(stream.Context(), w, func(r *stsv1.Rollout) error {
		return stream.Send(&stsv1.RoundItem{Item: &stsv1.RoundItem_Rollout{Rollout: r}})
	})
	if err != nil {
		if errors.Is(err, rounds.ErrRoundDropped) {
			return status.Error(codes.Aborted, err.Error())
		}
		if ctxErr := stream.Context().Err(); ctxErr != nil {
			return status.FromContextError(ctxErr).Err()
		}
		return err // a failed Send is already a gRPC status
	}
	log.Printf("sent the round for v%d to the learner", w.Version)
	return stream.Send(&stsv1.RoundItem{Item: &stsv1.RoundItem_End{
		End: &stsv1.RoundEnd{RunId: w.RunID, PolicyVersion: w.Version}}})
}

func (l *LearnerAPI) AckRound(ctx context.Context, req *stsv1.AckRoundRequest) (*stsv1.AckRoundReply, error) {
	w := rounds.Weights{RunID: req.RunId, Version: req.PolicyVersion}
	deleted := l.Rounds.Ack(w)
	// Counted even if the round was already gone (a repeated ack): either way
	// the learner is alive and past that round.
	l.Metrics.RoundsAcked.Inc()
	l.Metrics.LastAck.SetToCurrentTime()
	log.Printf("learner acked the round for v%d (deleted=%v)", w.Version, deleted)
	return &stsv1.AckRoundReply{Deleted: deleted}, nil
}

func (l *LearnerAPI) PublishWeights(ctx context.Context, w *stsv1.Weights) (*stsv1.PublishAck, error) {
	// Actors can't build a network without the config, or load empty weights.
	if w.Config == nil || len(w.StateDict) == 0 || w.RunId == "" {
		return nil, status.Error(codes.InvalidArgument, "weights need a config, a state_dict and a run_id")
	}
	replaced := l.Weights.Publish(w)
	l.Rounds.AcceptFor(rounds.Weights{RunID: w.RunId, Version: w.Version})
	if replaced {
		l.Metrics.WeightsVersion.Set(float64(w.Version))
		l.Metrics.WeightsPublished.Inc()
		l.Metrics.RoundRollouts.Set(0) // the round for these weights starts empty
		l.Choices.NewVersion(w.RunId, w.Version)
		log.Printf("published weights v%d of run %s, %.2f MB", w.Version, w.RunId, float64(len(w.StateDict))/1e6)
	}
	return &stsv1.PublishAck{Replaced: replaced}, nil
}

func (l *LearnerAPI) CurrentVersion(ctx context.Context, _ *stsv1.CurrentVersionRequest) (*stsv1.WeightsVersion, error) {
	version, runID := l.Weights.Version()
	return &stsv1.WeightsVersion{Version: version, RunId: runID}, nil
}

type StatsAPI struct {
	stsv1.UnimplementedStatsAPIServer
	Metrics *metrics.Metrics
	Choices *choices.Ranker
}

// ReportStats applies every number it can and says how many it couldn't. A
// bad one never fails the call: the rest of the report still counts.
func (s *StatsAPI) ReportStats(ctx context.Context, report *stsv1.StatsReport) (*stsv1.StatsAck, error) {
	ack := &stsv1.StatsAck{}
	apply := func(err error) {
		if err == nil {
			ack.Accepted++
			return
		}
		if ack.Rejected == 0 {
			ack.Error = err.Error()
		}
		ack.Rejected++
	}
	for _, stat := range report.Counters {
		apply(s.Metrics.Reported.Add(stat.Name, stat.Labels, stat.Value))
	}
	for _, stat := range report.Gauges {
		apply(s.Metrics.Reported.Set(stat.Name, stat.Labels, stat.Value))
	}
	for _, choice := range report.Choices {
		apply(s.Choices.Record(choice.Name, choice.Context, choice.Chosen, choice.Options))
	}
	s.Metrics.Stats.WithLabelValues("accepted").Add(float64(ack.Accepted))
	s.Metrics.Stats.WithLabelValues("rejected").Add(float64(ack.Rejected))
	if ack.Rejected > 0 {
		log.Printf("REJECTED %d of %d stats from %s, first: %s",
			ack.Rejected, ack.Rejected+ack.Accepted, report.Source, ack.Error)
	}
	return ack, nil
}
