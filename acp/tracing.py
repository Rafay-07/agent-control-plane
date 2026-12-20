"""Tracing: one JSON line per event (model call, tool call, block), with cost."""
import json
import time


class Tracer:
    """Collects trace events in memory and, if a path is given, appends them to a JSONL file."""

    def __init__(self, path=None):
        self.path = path
        self.events = []

    def log(self, kind, **data):
        """Record one event of the given kind (for example "model", "tool", "blocked")."""
        ev = {"ts": round(time.time(), 3), "kind": kind, **data}
        self.events.append(ev)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(ev) + "\n")

    def total_cost(self):
        """Sum of the "cost" field over all events, in dollars."""
        return round(sum(e.get("cost", 0) for e in self.events), 6)

    def count(self, kind):
        """Number of events of the given kind."""
        return sum(1 for e in self.events if e["kind"] == kind)
