"""Interfaces (contracts) connecting the DES engine (1.1) with modules 1.2-1.8"""

from datetime import datetime, timedelta
from typing import Any, Protocol, runtime_checkable

from .model import Case, Transition, TaskInstance, Resource

@runtime_checkable
class ArrivalModel(Protocol):
    """Contract for 1.2: Case arrival times and initial case attributes."""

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

    # used by [1.2]
    def choose_transition(
        self,
        case: Case,
        enabled: list[Transition],
        current_time: float,
    ) -> Transition:
        """Select one transition to trigger from the currently enabled candidates."""
        ...

    # used by [1.3][1.7, 1.8]    
    def sample_attributes(
        self,
        case: Case,
        activity: str,
        current_time: float,
    ) -> dict[str, Any]:
        """Sample dynamic event attributes for activity (and optionally update case state - case.attributes)."""
        ...

    

