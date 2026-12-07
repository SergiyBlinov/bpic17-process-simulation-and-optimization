"""Core data models for the BPIC17 discrete-event process simulator."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any


class EventType(str, Enum):
    """Internal discrete-event simulation queue event types."""

    CASE_ARRIVAL = "case_arrival"
    TASK_SCHEDULED = "task_scheduled"
    TASK_START = "task_start"
    TASK_SUSPEND = "task_suspend"
    TASK_RESUME = "task_resume"
    TASK_COMPLETE = "task_complete"
    RESOURCE_AVAILABLE = "resource_available"
    CASE_COMPLETE = "case_complete"


class LifecycleTransition(str, Enum):
    """Standard XES lifecycle transitions used in BPIC17 event logs."""

    SCHEDULE = "schedule"
    START = "start"
    SUSPEND = "suspend"
    RESUME = "resume"
    COMPLETE = "complete"
    ATE_ABORT = "ate_abort"
    WITHDRAW = "withdraw"


class ActivityCategory(str, Enum):
    """BPIC17 activity prefixes distinguishing work items from state/offer events."""

    APPLICATION = "A"
    OFFER = "O"
    WORKFLOW = "W"


def get_activity_category(activity_name: str) -> ActivityCategory:
    """Determine BPIC17 activity category from standard A_/O_/W_ prefixes."""
    if activity_name.startswith("A_"):
        return ActivityCategory.APPLICATION
    if activity_name.startswith("O_"):
        return ActivityCategory.OFFER
    if activity_name.startswith("W_"):
        return ActivityCategory.WORKFLOW

def sim_time_to_datetime(start_time: datetime, sim_seconds: float) -> datetime:
    """Convert simulation clock seconds (float) to an absolute datetime."""
    return start_time + timedelta(seconds=sim_seconds)


def datetime_to_sim_time(start_time: datetime, dt: datetime) -> float:
    """Convert an absolute datetime to simulation clock seconds (float)."""
    return (dt - start_time).total_seconds()


@dataclass(order=True, slots=True)
class SimEvent:
    """Priority-queue event ordered strictly by timestamp, then sequence_id."""

    timestamp: float
    sequence_id: int
    event_type: EventType = field(compare=False)
    case_id: str | None = field(default=None, compare=False)
    task_id: str | None = field(default=None, compare=False)
    resource_id: str | None = field(default=None, compare=False)
    payload: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass(slots=True)
class Case:
    """Active or completed loan application case flowing through the process."""

    case_id: str
    arrival_time: float
    attributes: dict[str, Any] = field(default_factory=dict)
    marking: Any = None
    completion_time: float | None = None
    active_task_ids: set[str] = field(default_factory=set)
    # TODO: process cases with many parallel offers. offer_counts?

    @property
    def is_completed(self) -> bool:
        """Return True once the case has reached a final process state."""
        return self.completion_time is not None

    @property
    def cycle_time(self) -> float | None:
        """Return total elapsed time from case arrival to completion, if completed."""
        if self.completion_time is None:
            return None
        return self.completion_time - self.arrival_time


@dataclass(slots=True)
class TaskInstance:
    """Single enabled or executing activity instance belonging to a case."""

    task_id: str
    case_id: str
    activity: str
    transition_id: str | None = None
    requires_resource: bool = True
    scheduled_at: float | None = None
    started_at: float | None = None
    completed_at: float | None = None
    assigned_resource_id: str | None = None
    planned_duration: float | None = None
    remaining_duration: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def waiting_time(self) -> timedelta | None:
        """Return queue waiting time between scheduling and execution start."""
        if self.scheduled_at is None or self.started_at is None:
            return None
        return self.started_at - self.scheduled_at

    @property
    def processing_time(self) -> float | None:
        """Return total wall-clock execution duration from start to completion."""
        if self.started_at is None or self.completed_at is None:
            return None
        return self.completed_at - self.started_at


@dataclass(slots=True)
class Resource:
    """Human or system resource eligible to execute workflow tasks."""

    resource_id: str
    name: str | None = None

    # Static fields (defined before simulation will start):
    eligible_activities: set[str] = field(default_factory=set)

    # Dynamic fields (change by engine during simulation):
    current_task_id: str | None = None
    total_busy_time: float = 0.0 # Will be helpful for simulating work shifts

    @property
    def is_busy(self) -> bool: # used by [1.3] [1.6] [1.7, 1.8]
        """Return True while the resource is assigned to an active task."""
        return self.current_task_id is not None


@dataclass(slots=True)
class EventRecord:
    """Single output event log record compatible with CSV and XES export."""
    # TODO: is this class needed to be here or better to have it as separate file?

    case_id: str
    activity: str
    timestamp: datetime
    lifecycle: LifecycleTransition = LifecycleTransition.COMPLETE
    resource: str | None = None
    case_attributes: dict[str, Any] = field(default_factory=dict)
    event_attributes: dict[str, Any] = field(default_factory=dict)

    def to_xes_dict(self) -> dict[str, Any]:
        """Serialize record to standard XES/pm4py column naming."""
        row: dict[str, Any] = {
            "case:concept:name": self.case_id,
            "concept:name": self.activity,
            "time:timestamp": self.timestamp,
            "lifecycle:transition": self.lifecycle.value,
            "org:resource": self.resource,
        }
        for key, value in self.case_attributes.items():
            xes_key = key if key.startswith("case:") else f"case:{key}"
            row[xes_key] = value
        for key, value in self.event_attributes.items():
            if key not in row:
                row[key] = value
        return row


@dataclass(slots=True)
class SimulationStats:
    """Summary KPIs collected across one simulation run (post-warmup)."""
    # all in question (?)
    total_cases_started: int = 0
    total_cases_completed: int = 0
    total_tasks_completed: int = 0
    mean_cycle_time_seconds: float = 0.0
    mean_waiting_time_seconds: float = 0.0
    mean_processing_time_seconds: float = 0.0
    resource_utilization: dict[str, float] = field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class Transition:

    transition_id: str
    activity: str | None = None
    is_silent: bool = False
    requires_resources: bool = True # in question (?)
