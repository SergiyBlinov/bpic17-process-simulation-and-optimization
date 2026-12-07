"""Interfaces (contracts) connecting the DES engine (1.1) with modules 1.2-1.8"""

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
        """Sample the active work duration in seconds required to complete task."""
        ...


    

