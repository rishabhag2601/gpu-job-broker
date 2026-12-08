"""Restart safety: the whole broker state (jobs, nodes, events, simulated clock,
fake provider incl. its random state) is saved to one JSON file.

The write is atomic: write a temp file, fsync, then os.replace(). A crash in the
middle leaves the previous good snapshot, never a half-written file.
The API saves after every request that changes state.
"""
import json
import os

from .broker import Broker


def save(broker, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(broker.to_dict(), f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load(path, **defaults):
    """Load the broker from `path`, or create a fresh one if there is no file yet."""
    if not os.path.exists(path):
        return Broker(**defaults)
    with open(path) as f:
        return Broker.from_dict(json.load(f))
