"""Basic implementation for the case arrivals.

The time until the next arrival is drawn from an exponential distribution whose mean
is the average time between two consecutive case arrivals (Similar to what was done
in Rozinat et al. 2009, Sec. 4.3).
This spreads the arrivals evenly over the time frame and ignores office hours, weekends, etc.
"""

import json
from dataclasses import asdict, dataclass


@dataclass
class BasicArrivals:
    mean_interarrival_seconds: float
    train_until: str
    n_cases: int

    @classmethod
    def fit(cls, log, train_until):
        """Estimate the mean time between two consecutive case arrivals."""
        starts = log.groupby("case:concept:name")["time:timestamp"].min().sort_values()
        mean = starts.diff().dt.total_seconds().mean()
        return cls(float(mean), train_until, len(starts))

    def next_arrival_time(self, current_time, sim_start, rng):
        return current_time + rng.exponential(self.mean_interarrival_seconds)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))
