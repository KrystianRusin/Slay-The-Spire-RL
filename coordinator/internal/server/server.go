// Package server implements the two services in rpc/learner.proto:
// ActorAPI (called by actors) and LearnerAPI (called by the learner).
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
	"sts/coordinator/internal/rounds"
	"sts/coordinator/internal/weights"
)

type ActorAPI struct {
	// Required by gRPC-Go: answers "unimplemented" for any RPC this type doesn't define.
	stsv1.UnimplementedActorAPIServer
	Weights *weights.Store
	Rounds  *rounds.Store
	// The longest a GetWeights call is held open before answering "not yet".
	LongPoll time.Duration
}

func (a *ActorAPI) GetWeights(ctx context.Context, req *stsv1.GetWeightsRequest) (*stsv1.Weights, error) {
	w, ok, err := a.Weights.Wait(ctx, req.MinVersion, req.RunId, a.LongPoll)
	if err != nil {
		// The actor's call ended (it hung up, or its deadline passed) while waiting.
		return nil, status.FromContextError(err).Err()
	}
	if ok {
		log.Printf("actor %s fetched weights v%d", req.ActorId, w.Version)
	}
	return w, nil
}

func (a *ActorAPI) SubmitRollout(ctx context.Context, r *stsv1.Rollout) (*stsv1.SubmitAck, error) {
	result, err := a.Rounds.Submit(r)
	if errors.Is(err, rounds.ErrNoWeights) {
		// Just restarted: the learner republishes within seconds, and the actor retries on UNAVAILABLE.
		return nil, status.Error(codes.Unavailable, err.Error())
	}
	switch {
	case !result.Accepted:
		log.Printf("REFUSED rollout from actor %s: %s", r.ActorId, result.Reason)
	case result.Repeat:
		log.Printf("repeat rollout from actor %s for v%d, already held; not stored", r.ActorId, r.PolicyVersion)
	default:
		log.Printf("rollout from actor %s for v%d: %d steps, %.1f MB, round %d/%d",
			r.ActorId, r.PolicyVersion, r.NSteps, float64(proto.Size(r))/1e6, result.Held, a.Rounds.Size())
		if result.Complete {
			log.Printf("round for v%d complete", r.PolicyVersion)
		}
	}
	return &stsv1.SubmitAck{Accepted: result.Accepted, Reason: result.Reason}, nil
}

type LearnerAPI struct {
	stsv1.UnimplementedLearnerAPIServer
	Weights *weights.Store
	Rounds  *rounds.Store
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
		log.Printf("published weights v%d of run %s, %.2f MB", w.Version, w.RunId, float64(len(w.StateDict))/1e6)
	}
	return &stsv1.PublishAck{Replaced: replaced}, nil
}

func (l *LearnerAPI) CurrentVersion(ctx context.Context, _ *stsv1.CurrentVersionRequest) (*stsv1.WeightsVersion, error) {
	version, runID := l.Weights.Version()
	return &stsv1.WeightsVersion{Version: version, RunId: runID}, nil
}
