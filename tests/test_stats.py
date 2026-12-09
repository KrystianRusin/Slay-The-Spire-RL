"""Reporting numbers to the coordinator (rpc/stats.py), through the real binary:
they show up on its /metrics page, survive the coordinator being away, and the
learner reports its training numbers after each round."""
import os

import pytest

pytest.importorskip("rpc.learner_pb2", reason="generate it from rpc/learner.proto first")

from model.policy import TrainingConfig  # noqa: E402
from rpc.stats import StatsReporter  # noqa: E402
from tests.rollouts import fill, make_buffer  # noqa: E402
from tests.stack import COORDINATOR_BIN, eventually, stack, wait_for_version  # noqa: E402,F401

if not os.path.exists(COORDINATOR_BIN):
    pytest.skip(f"no coordinator binary at {COORDINATOR_BIN}", allow_module_level=True)

NEVER = 3600  # the background send: tests call send() themselves


@pytest.fixture
def reporter(stack):
    stack.start_coordinator()
    reporter = StatsReporter(stack.address, "actor-a", send_every=NEVER)
    yield reporter
    reporter.close()


def test_counters_and_gauges_reach_the_coordinators_metrics(stack, reporter):
    reporter.add("sts_episodes_total", {"character": "Defect", "outcome": "defeat"})
    reporter.add("sts_episodes_total", {"character": "Defect", "outcome": "defeat"}, 2)
    reporter.set("learner_value_loss", value=0.25)

    ack = reporter.send()

    assert ack.accepted == 2 and ack.rejected == 0  # the two adds went as one number
    metrics = stack.coordinator.metrics()
    assert metrics['sts_episodes_total{character="Defect",outcome="defeat"}'] == 3
    assert metrics["learner_value_loss"] == 0.25


def test_counts_made_while_the_coordinator_is_away_arrive_when_it_is_back(stack, reporter):
    reporter.add("sts_episodes_total", {"character": "Silent", "outcome": "defeat"})
    stack.coordinator.kill()
    assert reporter.send() is None  # failed: kept for the next try

    reporter.add("sts_episodes_total", {"character": "Silent", "outcome": "defeat"})
    stack.start_coordinator()
    # The channel takes a moment to reconnect; until then a send fails and keeps
    # its counts, as the background thread's sends would.
    eventually(lambda: reporter.send() is not None, "never reached the restarted coordinator")

    assert stack.coordinator.metrics()['sts_episodes_total{character="Silent",outcome="defeat"}'] == 2


def test_rejected_numbers_are_dropped_not_resent(stack, reporter):
    reporter.add("bad name")
    assert reporter.send().rejected == 1
    assert reporter.send() is None  # nothing left to send


def test_choices_become_rankings_on_the_coordinators_metrics(stack, reporter):
    for _ in range(5):
        reporter.choose("sts_card_reward", "Defect", "Zap", ["Zap", "Dualcast", "Skip"])
    assert reporter.send().accepted == 5

    def ranked():
        return 'sts_card_reward_score{context="Defect",item="Zap"}' in stack.coordinator.metrics()

    eventually(ranked, "the coordinator never published the ranking")  # it refits every 0.1 s in tests
    metrics = stack.coordinator.metrics()
    zap, dualcast = (metrics[f'sts_card_reward_score{{context="Defect",item="{card}"}}'] for card in ("Zap", "Dualcast"))
    assert zap > 0.5 > dualcast
    assert metrics['sts_card_reward_picked{context="Defect",item="Zap"}'] == 5
    assert metrics['sts_card_reward_offered{context="Defect",item="Dualcast"}'] == 5


def test_a_choice_not_among_its_options_is_rejected(stack, reporter):
    reporter.choose("sts_card_reward", "Defect", "Zap", ["Dualcast", "Skip"])
    assert reporter.send().rejected == 1


def test_the_learner_reports_its_training_numbers_after_a_round(stack, observation_space):
    stack.start_coordinator()
    learner_stats = StatsReporter(stack.address, "learner", send_every=NEVER)
    config = TrainingConfig(n_steps=16, embed_dim=8, attention_width=32, attention_layers=1, attention_heads=2)
    learner = stack.start_learner(config, stats=learner_stats)
    client = stack.client("actor-a")
    client.get_weights()

    client.put(fill(make_buffer(observation_space, size=16)))
    wait_for_version(learner, 1)

    def reported():
        learner_stats.send()  # the version goes up a moment before the numbers are recorded
        return "learner_steps_trained_total" in stack.coordinator.metrics()

    eventually(reported, "the learner never reported its training numbers")
    metrics = stack.coordinator.metrics()
    assert metrics["learner_steps_trained_total"] == 16
    assert metrics["learner_policy_loss"] == pytest.approx(learner.last_stats.policy_loss)
    assert "learner_explained_variance" in metrics
    learner_stats.close()
