"""The real services, started for a test: the Go coordinator (its binary, as a
subprocess) and learners (in this process, each training on its own thread).

The coordinator binary is built into the game image at /opt/sts/bin/coordinator;
COORDINATOR_BIN points elsewhere. Tests that use the stack fixture skip without it.
"""
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.request

import pytest

from rpc.client import ActorClient
from rpc.publisher import WeightsPublisher
from rpc.rounds import Closed, RoundClient
from run_learner import Learner

COORDINATOR_BIN = os.environ.get("COORDINATOR_BIN", "/opt/sts/bin/coordinator")
LONG_POLL_SECONDS = 0.5  # the coordinator's, so tests that wait one out stay quick
HEARTBEAT_SECONDS = 0.1  # the learner's check that the coordinator still holds its weights
LEASE_SECONDS = 2  # the coordinator's: how long an actor stays in rounds without a heartbeat, and its grace after starting
ACTOR_HEARTBEAT_SECONDS = 0.2
WAIT_SECONDS = 30  # for things that should happen; only reached if they don't


class Coordinator:
    """One run of the coordinator binary. port=0 picks a free port."""

    def __init__(self, port=0, rounds_dir=None, lease_seconds=LEASE_SECONDS):
        rounds = {"COORDINATOR_ROUNDS_DIR": rounds_dir} if rounds_dir else {}
        self.process = subprocess.Popen(
            [COORDINATOR_BIN], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, **rounds, "COORDINATOR_PORT": str(port), "COORDINATOR_LEASE_SECONDS": str(lease_seconds),
                 "COORDINATOR_LONG_POLL_SECONDS": str(LONG_POLL_SECONDS),
                 "COORDINATOR_METRICS_PORT": "0",  # a free port, so tests can run several at once
                 "COORDINATOR_CHOICE_FIT_SECONDS": "0.1"})  # rankings refitted quickly for tests
        self.log, match = [], None
        for line in self.process.stdout:
            self.log.append(line)
            match = re.search(r"listening on port (\d+), metrics on port (\d+)", line)
            if match:
                break
        assert match, "".join(self.log)
        self.port, self.metrics_port = int(match.group(1)), int(match.group(2))
        self.address = f"localhost:{self.port}"
        # Read its log as it comes: a pipe nobody reads fills up, and then the
        # coordinator blocks on its next log line.
        self._reader = threading.Thread(target=self._read_log, daemon=True)
        self._reader.start()

    def _read_log(self):
        for line in self.process.stdout:
            self.log.append(line)

    def metrics(self):
        """Its /metrics page, as {'name{labels}': value}."""
        with urllib.request.urlopen(f"http://localhost:{self.metrics_port}/metrics", timeout=5) as response:
            lines = response.read().decode().splitlines()
        return {name: float(value) for name, value in
                (line.rsplit(" ", 1) for line in lines if line and not line.startswith("#"))}

    def logged(self, text):
        return sum(text in line for line in self.log)

    def wait(self, timeout):
        """Wait for it to exit; returns its exit code. Its whole log is in self.log after."""
        code = self.process.wait(timeout=timeout)
        self._reader.join(timeout=timeout)
        return code

    def kill(self):
        """As if it crashed: no chance to clean up, and everything it held is gone."""
        self.process.kill()
        self.wait(timeout=WAIT_SECONDS)


class RunningLearner:
    """A Learner and the thread running its rounds. error is whatever ended the thread, if anything."""

    def __init__(self, learner):
        self.learner = learner
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.learner.run()
        except Closed:
            pass  # stopped by the test
        except Exception as e:  # noqa: BLE001 - handed to the test
            self.error = e

    def __getattr__(self, name):
        return getattr(self.learner, name)


class Stack:
    def __init__(self):
        self.coordinator = None
        self._port = 0
        self._learners = []
        self._clients = []
        self._rounds_dir = tempfile.TemporaryDirectory()

    def start_coordinator(self):
        """Start the coordinator, on the same port and rounds folder as the last one if there was one."""
        self.coordinator = Coordinator(self._port, self._rounds_dir.name)
        self._port = self.coordinator.port
        return self.coordinator

    @property
    def address(self):
        return f"localhost:{self._port}"

    def start_learner(self, config, checkpoint_dir=None, stats=None):
        """Start a learner that streams rounds from the coordinator and trains on them.

        It can start before the coordinator: it publishes, and asks for its
        first round, once the coordinator is up.
        """
        if self._port == 0:
            self.start_coordinator()
        learner = Learner(config, WeightsPublisher(self.address, heartbeat_seconds=HEARTBEAT_SECONDS),
                          RoundClient(self.address), checkpoint_dir, stats=stats)
        running = RunningLearner(learner)
        self._learners.append(running)
        return running

    def stop_learner(self, running):
        """As if the learner's process died: it hangs up on the coordinator and publishes nothing more."""
        self._learners.remove(running)
        running.rounds.close()
        running.publisher.close()
        running.thread.join(timeout=WAIT_SECONDS)

    def client(self, actor_id):
        """An actor's client. Its first get_weights() registers it, so rounds wait for it until close()."""
        client = ActorClient(self.address, actor_id, heartbeat_seconds=ACTOR_HEARTBEAT_SECONDS)
        self._clients.append(client)
        return client

    def close(self):
        for client in self._clients:
            client.close()
        for running in list(self._learners):
            self.stop_learner(running)
        if self.coordinator is not None:
            self.coordinator.kill()
        self._rounds_dir.cleanup()


def eventually(condition, message, timeout=WAIT_SECONDS):
    """Poll condition() until it is true; fail with message if it never is."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, message
        time.sleep(0.01)


def wait_until_published(learner, version=None):
    """Block until the coordinator holds learner's version (or the given one)."""
    version = learner.version if version is None else version
    assert learner.publisher.wait_until_confirmed(version, learner.run_id, timeout=WAIT_SECONDS), \
        f"the coordinator never got v{version} of run {learner.run_id}"


def wait_for_version(learner, version):
    """Until the learner has trained up to version and the coordinator holds it."""
    eventually(lambda: learner.version >= version or learner.error is not None,
               f"learner never reached v{version}")
    assert learner.error is None, learner.error
    wait_until_published(learner, version)


@pytest.fixture
def stack():
    if not os.path.exists(COORDINATOR_BIN):
        pytest.skip(f"no coordinator binary at {COORDINATOR_BIN}")
    running = Stack()
    yield running
    running.close()
