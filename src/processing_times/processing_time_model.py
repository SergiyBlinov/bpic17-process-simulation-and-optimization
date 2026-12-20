"""Engine-facing processing time model.

Implements simulator.interfaces.ProcessingTimeModel. The engine calls
make_processing_time_model() once and then sample_duration() whenever a
transition starts (including A_, O_ and silent ones).

Only known activities get a duration:
  - silent transition (task.activity is None or "")   -> 0
  - A_/O_ activity from BPIC17                        -> 0
  - W_ activity the fitted model knows                -> sampled duration
  - anything else (unknown, misspelled, excluded W_)  -> ValueError
"""

from datetime import datetime
from pathlib import Path

import numpy as np

from simulator.model import sim_time_to_datetime

from .features import ZERO_DURATION_ACTIVITIES, context, new_history, update_history

VARIANT = "distribution"  # "distribution" or "point"
SEED = 1
SIM_START = datetime(2016, 10, 1)  # Europe/Amsterdam local time; must equal the engine's start datetime
ARTIFACTS = Path(__file__).parent / "artifacts"


class ProcessingTimeAdapter:
    def __init__(self, model, sim_start, seed):
        self.model = model
        self.sim_start = sim_start
        self.rng = np.random.default_rng(seed)
        self.history = {}

    def sample_duration(self, case, task, resource, current_time):
        activity = task.activity
        if not activity:  # silent transition
            return 0.0
        hist = self.history.setdefault(case.case_id, new_history())
        if activity in ZERO_DURATION_ACTIVITIES:
            update_history(hist, activity)
            return 0.0
        if activity not in self.model.activities:
            raise ValueError(
                f"Unknown activity {activity!r}: not an A_/O_ activity of BPIC17 and "
                f"no fitted duration (known W_ activities: {sorted(self.model.activities)})"
            )
        ctx = context(
            hist, activity, case.attributes,
            resource.resource_id if resource else None,
            sim_time_to_datetime(self.sim_start, current_time),
            current_time - case.arrival_time,
        )
        update_history(hist, activity)
        return float(self.model.sample(ctx, self.rng))


def make_processing_time_model():
    """Load the fitted artifact for VARIANT and build the model the engine uses."""
    if VARIANT == "distribution":
        from .basic_distribution import DistributionModel
        model = DistributionModel.load(ARTIFACTS / "distribution.json")
    elif VARIANT == "point":
        from .basic_point import PointModel
        model = PointModel.load(ARTIFACTS / "point")
    else:
        raise ValueError(f"Unknown VARIANT {VARIANT!r}")
    return ProcessingTimeAdapter(model, SIM_START, SEED)
