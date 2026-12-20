"""Basic implementation of the attribute sampler.

Draws all three initial case attributes from a random historical case.
This keeps the joint distribution of the attributes.
"""

import json
from dataclasses import asdict, dataclass

CASE_ATTRIBUTES = ["case:LoanGoal", "case:ApplicationType", "case:RequestedAmount"]


@dataclass
class AttributeSampler:
    columns: list[str]
    rows: list[list]

    @classmethod
    def fit(cls, log):
        cases = log.groupby("case:concept:name")[CASE_ATTRIBUTES].first()
        return cls([c.removeprefix("case:") for c in CASE_ATTRIBUTES], cases.values.tolist())

    def sample(self, rng):
        return dict(zip(self.columns, self.rows[rng.integers(len(self.rows))]))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))
