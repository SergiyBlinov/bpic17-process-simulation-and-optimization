"""Engine-facing Arrival Model.

Implements simulator.interfaces.ArrivalModel. The engine only calls
make_arrival_model() once and then next_arrival() on each arrival event.
The settings below choose the variant and control the run.
"""

from datetime import datetime
from pathlib import Path

import numpy as np

from .attribute_sampler import AttributeSampler
from .basic_arrivals import BasicArrivals

VARIANT = "basic"  # which arrival time model to use. See TIME_MODELS
MAX_CASES = 1000  # number of cases to generate; after that next_arrival returns None
SEED = 1  # same seed -> same arrival times and attributes
SIM_START = datetime(2016, 10, 1)  # datetime(YYYY, MM, DD), here 1 Oct 2016 00:00; must equal the engine's start datetime
ARTIFACTS = Path(__file__).parent / "artifacts"

# Variant name -> time model class.
TIME_MODELS = {"basic": BasicArrivals}


class CaseArrivalModel:
    """Combines a time model with the attribute sampler and stops after max_cases."""

    def __init__(self, time_model, sampler, max_cases, sim_start, seed):
        self.time_model = time_model
        self.sampler = sampler
        self.max_cases = max_cases
        self.sim_start = sim_start  # maps  seconds to calendar time (this is needed for the advanced model)
        self.rng = np.random.default_rng(seed)  # one generator for times and attributes
        self.generated = 0

    def next_arrival(self, current_time):
        """Return (time, attributes) of the next case, or None once max_cases are generated.

        Arrivals form a chain: each new time is the previous arrival plus a sampled
        gap. Call this only while handling an arrival event, with that arrival's
        timestamp (the first call with 0.0).
        """
        if self.generated >= self.max_cases:
            return None
        self.generated += 1
        t = self.time_model.next_arrival_time(current_time, self.sim_start, self.rng)
        return t, self.sampler.sample(self.rng)


def make_arrival_model():
    """Load the fitted artifacts for VARIANT and build the model the engine uses."""
    time_model = TIME_MODELS[VARIANT].load(ARTIFACTS / f"{VARIANT}_arrivals.json")
    sampler = AttributeSampler.load(ARTIFACTS / "attribute_sampler.json")
    return CaseArrivalModel(time_model, sampler, MAX_CASES, SIM_START, SEED)
