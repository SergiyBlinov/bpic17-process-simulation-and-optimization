"""Basic implementation 1 for the process time.

Every activity has its own distribution, where the duration is drawn from.
Activities with fewer than MIN_SAMPLES durations use the empirical distribution.
Samples are clamped to the largest training duration of the activity.
"""

import json
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

CANDIDATES = ["lognorm", "gamma", "weibull_min", "expon"]
MIN_SAMPLES = 30


@dataclass
class DistributionModel:
    dists: dict  # activity -> {dist, params, aic, ks, n, max, candidates, samples?}
    train_until: str

    def __post_init__(self):
        self._frozen = {a: getattr(stats, d["dist"])(*d["params"])
                        for a, d in self.dists.items() if d["dist"] != "empirical"}

    @property
    def activities(self):
        return frozenset(self.dists)

    @classmethod
    def fit(cls, durations, train_until):
        dists = {}
        for activity, x in durations.groupby("activity")["duration"]:
            x = np.clip(x.to_numpy(float), 1.0, None)
            info = {"n": len(x), "max": float(x.max())}
            if len(x) < MIN_SAMPLES:
                dists[activity] = {**info, "dist": "empirical", "params": [], "samples": x.tolist()}
                continue
            candidates = {}
            for name in CANDIDATES:
                dist = getattr(stats, name)
                params = dist.fit(x, floc=0)
                k = len(params) - 1
                aic = 2 * k - 2 * dist.logpdf(x, *params).sum()
                ks = stats.kstest(x, name, args=params).statistic
                candidates[name] = {"params": list(params), "aic": float(aic), "ks": float(ks)}
            best = min(candidates, key=lambda c: candidates[c]["aic"])
            dists[activity] = {**info, "dist": best, **candidates[best], "candidates": candidates}
        return cls(dists, train_until)

    def sample(self, ctx, rng):
        d = self.dists[ctx["activity"]]
        if d["dist"] == "empirical":
            return rng.choice(d["samples"])
        return min(self._frozen[ctx["activity"]].rvs(random_state=rng), d["max"])

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))
