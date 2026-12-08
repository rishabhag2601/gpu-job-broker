"""Plain data objects for jobs and nodes. All times are simulated minutes."""
from dataclasses import dataclass, field
from typing import Optional

# type -> (gpus, price per hour)
NODE_TYPES = {"gpu-s": (1, 1.00), "gpu-m": (4, 4.50), "gpu-l": (8, 8.50)}
VALID_GPUS = (1, 2, 4, 8)
PRIORITY_RANK = {"high": 0, "normal": 1, "low": 2}  # lower = scheduled first
MIN_BILLED_MINUTES = 10
MAX_NODES = 10


@dataclass
class Job:
    id: str
    team: str
    gpus: int
    est_minutes: float
    priority: str
    submitted_at: float
    key: Optional[str] = None
    state: str = "queued"           # queued | running | succeeded | failed | cancelled
    node_id: Optional[str] = None   # set while waiting on a booting node or running
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    # Replay only: how long the job really runs and how it ends.
    # The scheduler never reads these; only the simulated clock does.
    actual_minutes: Optional[float] = None
    outcome: str = "succeeded"


@dataclass
class Node:
    id: str
    type: str
    team: str                       # nodes are owned by one team (security rule)
    launched_at: float
    state: str = "booting"          # booting | ready | dead | terminated
    ready_at: Optional[float] = None
    ended_at: Optional[float] = None
    jobs: list = field(default_factory=list)   # job ids running or reserved here
    used_gpus: int = 0
    idle_since: Optional[float] = None

    @property
    def gpus(self) -> int:
        return NODE_TYPES[self.type][0]

    @property
    def price(self) -> float:
        return NODE_TYPES[self.type][1]

    @property
    def free_gpus(self) -> int:
        return self.gpus - self.used_gpus
