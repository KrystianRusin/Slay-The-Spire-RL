"""Reporting numbers to the coordinator, which turns them into Prometheus metrics.

Callers count and set numbers in memory (add, set); a background thread sends
them to the coordinator's StatsAPI every few seconds. Reporting never slows or
stops the caller: if the coordinator can't be reached, counts keep adding up
here and go with the next send that works (gauges just keep their latest value).
"""
import threading

import grpc

from rpc import learner_pb2 as pb
from rpc import learner_pb2_grpc
from rpc.codec import GRPC_OPTIONS

SEND_EVERY_SECONDS = 10
CALL_TIMEOUT = 5
# Choices kept while the coordinator can't be reached; the oldest go first past this.
MAX_PENDING_CHOICES = 10_000


def _key(name, labels):
    return name, tuple(sorted((labels or {}).items()))


class StatsReporter:
    """Counters, gauges and choices for the coordinator, sent on a background thread."""

    def __init__(self, coordinator_address, source, send_every=SEND_EVERY_SECONDS):
        self.source = source
        self._channel = grpc.insecure_channel(coordinator_address, options=GRPC_OPTIONS)
        self._stub = learner_pb2_grpc.StatsAPIStub(self._channel)
        self._lock = threading.Lock()
        self._counters = {}  # (name, labels) -> how much it went up since the last send that worked
        self._gauges = {}  # (name, labels) -> latest value
        self._choices = []  # pb.Choice, in the order they were made
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._send_loop, args=(send_every,), daemon=True)
        self._thread.start()

    def add(self, name, labels=None, value=1.0):
        """Count value more for the counter name with labels (a dict of str -> str)."""
        with self._lock:
            key = _key(name, labels)
            self._counters[key] = self._counters.get(key, 0.0) + value

    def set(self, name, labels=None, value=0.0):
        """Set the gauge name with labels to value."""
        with self._lock:
            self._gauges[_key(name, labels)] = float(value)

    def choose(self, name, context, chosen, options):
        """Record a pick of chosen from options, for the coordinator to rank items by (see learner.proto)."""
        with self._lock:
            self._choices.append(pb.Choice(name=name, context=context, chosen=chosen, options=list(options)))
            del self._choices[:-MAX_PENDING_CHOICES]

    def send(self):
        """Send everything recorded since the last send that worked. Returns the StatsAck, or None if it failed."""
        with self._lock:
            counters, self._counters = self._counters, {}
            gauges, self._gauges = self._gauges, {}
            choices, self._choices = self._choices, []
        if not counters and not gauges and not choices:
            return None
        report = pb.StatsReport(
            source=self.source,
            counters=[pb.Stat(name=name, labels=dict(labels), value=value)
                      for (name, labels), value in counters.items()],
            gauges=[pb.Stat(name=name, labels=dict(labels), value=value)
                    for (name, labels), value in gauges.items()],
            choices=choices)
        try:
            ack = self._stub.ReportStats(report, timeout=CALL_TIMEOUT)
        except grpc.RpcError as e:
            # Put it back for the next try: counts merge with what came since,
            # and a gauge set since is newer than the one that failed.
            with self._lock:
                for key, value in counters.items():
                    self._counters[key] = self._counters.get(key, 0.0) + value
                for key, value in gauges.items():
                    self._gauges.setdefault(key, value)
                self._choices[:0] = choices
                del self._choices[:-MAX_PENDING_CHOICES]
            print(f"stats: couldn't report to the coordinator ({e.code().name}), will retry", flush=True)
            return None
        if ack.rejected:
            # Rejected numbers are a bug in the caller (a bad name or labels):
            # resending them would be rejected again, so they're dropped.
            print(f"stats: coordinator rejected {ack.rejected} number(s): {ack.error}", flush=True)
        return ack

    def _send_loop(self, every):
        while not self._stop.wait(every):
            self.send()

    def close(self):
        """Send what's left and stop."""
        self._stop.set()
        self._thread.join(timeout=CALL_TIMEOUT)
        self.send()
        self._channel.close()
