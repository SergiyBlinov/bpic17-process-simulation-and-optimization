"""Interfaces (contracts) connecting the DES engine (1.1) with modules 1.2-1.8

Execution order inside the simulation engine for each case:
1. ArrivalModel (1.2): generates the next case arrival time and initial attributes.
2. ProcessModel (1.4): provides initial marking, enabled transitions, and two-phase
   marking updates (consume on start/commit, produce on completion).
3. BranchingModel (1.5): selects which enabled transition fires next and samples any
   dynamic event/case attributes for that step.
4. ResourcePermissions (1.7): filters resources authorized to perform the task.
5. ResourceAvailability (1.6): checks whether an eligible resource is currently on shift
   and computes shift boundaries / next available timestamps(scheduler`s decision for TASK_COMPLETE or TASK_SUSPEND)
6. ResourceAllocator (1.8): picks an available resource for a task (or a waiting task
   when a resource becomes free).
7. ProcessingTimeModel (1.3): samples the active processing duration for the task.
"""

from datetime import datetime, timedelta
from typing import Any, Protocol, runtime_checkable

from .model import Case, Transition, TaskInstance, Resource

@runtime_checkable
class ArrivalModel(Protocol):
    """Contract for [1.2]: Case arrival times and initial case attributes."""
    # used by [1.1]

    def next_arrival(self, current_time: float) -> tuple[float, dict[str, Any]] | None:
        """Return (arrival_timestamp, case_attributes) after current_time, or None to stop."""
        ...

@runtime_checkable
class PrcoessModel(Protocol):
    """Contract for [1.4]: Control-flow model"""
    # used by [1.5]

    def enabled_transitions (self, marking: Any) -> list[Transition]: 
        """Return all transitions enabled at the given marking."""
        ...

    def is_completed(self, marking: Any) -> bool:
        """Return True if the marking represents the final state of the process."""
        ...

    def initial_marking(self) -> Any:
        """Return a initial marking/state for a newly arrived case."""
        ...

    def consume(self, marking: Any, transition_id: str) -> Any: # return updated marking (empty places)
        """Consume input tokens/state when a transition is committed or started."""
        ...

    def produce(self, marking: Any, transition_id: str) -> Any: # return updated marking
        """Produce output tokens/state when a transition completes."""
        ...

@runtime_checkable
class BranchingModel(Protocol):
    """Contract for [1.5]: Transition choice at decision points and attribute sampling."""

    def choose_transition( # used by [1.4]
        self,
        case: Case,
        enabled: list[Transition],
        current_time: float,
    ) -> Transition:
        """Select one transition to trigger from the currently enabled candidates."""
        ...
    
    def sample_attributes( # used by [1.3][1.7, 1.8]
        self,
        case: Case,
        activity: str,
        current_time: float,
    ) -> dict[str, Any]:
        """Sample dynamic event attributes for activity (and optionally update case state - case.attributes)."""
        ...

@runtime_checkable
class ResourceAvailability(Protocol):
    """Contract for [1.6]: Resource working calendars, shifts, and off-duty intervals."""
    # used by [1.1]

    def is_available(self, resource: Resource, timestamp: datetime) -> bool:
        """Return True if the resource is on shift at timestamp."""
        ...

    def next_available_time(self, resource: Resource, timestamp: datetime) -> datetime:
        """Return the earliest timestamp >= timestamp when the resource is on shift."""
        ...

    def shift_end_after(self, resource: Resource, timestamp: datetime) -> datetime | None:
        """Return the end of the current shift after timestamp, or None for no interruption."""
        ...

@runtime_checkable
class ResourcePermissions(Protocol):
    """Contract for 1.7: Authorization rules mapping tasks to eligible resources."""

    def get_permitted_resource(self, task: TaskInstance, case: Case) -> list[Resource]:
        """Return the subset of resources authorized to perform the given task."""
        ...

@runtime_checkable
class ResourceAllocator(Protocol):
    """Contract for 1.8: Policy matching waiting tasks with idle, available resources."""

    def select_resource(self, task: TaskInstance, case: Case, current_time: float) -> Resource | None:
        """Pick one resource from available resources for task, or None to keep queued."""
        ...

    def select_task(self, waiting_tasks: list[TaskInstance], task: TaskInstance, case: Case, current_time: float) -> TaskInstance | None:
        """Pick one waiting task when resource becomes free, or None to stay idle."""
        ...

@runtime_checkable
class ProcessingTimeModel(Protocol):
    """Contract for [1.3]: Activity processing duration sampling (excluding queue wait)."""
    # used by [1.1]

    def sample_duration(
        self,
        case: Case,
        task: TaskInstance,
        resource: Resource | None,
        current_time: float,
    ) -> float:
        """Sample the active work duration in seconds required to complete task.

        Silent transitions must be passed with task.activity None or "" (they get 0).
        Every other activity name must match BPIC17 exactly, or a ValueError is raised.
        """
        ...