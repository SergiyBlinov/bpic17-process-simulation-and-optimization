"""Basic implementation 2 for the process time.

LightGBM estimates the duration from the activity context.
expm1 of its prediction is roughly the median, so a smearing factor per activity scales it up to the mean."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import CATEGORICAL, FEATURES, row

PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63,
          "min_data_in_leaf": 50, "verbose": -1, "seed": 0}
MIN_SMEAR_ROWS = 20
ACTIVITY_COL = FEATURES.index("activity")


class PointModel:
    def __init__(self, booster, levels, smear, smear_pooled, train_until):
        self.booster = booster
        self.levels = levels
        self.smear = smear
        self.smear_pooled = smear_pooled
        self.train_until = train_until
        self._codes = {f: {v: i for i, v in enumerate(vals)} for f, vals in levels.items()}
        # factor per activity code; the last entry is for unseen activities
        self._smear_by_code = np.array(
            [smear.get(a, smear_pooled) for a in levels["activity"]] + [smear_pooled])

    @property
    def activities(self):
        """W_ activities seen in training; LightGBM would also predict for unseen ones."""
        return frozenset(self.levels["activity"])

    def matrix(self, rows):
        """Feature matrix for a DataFrame of context rows (as from extract_durations)."""
        return np.array([row(ctx, self._codes) for ctx in rows[FEATURES].to_dict("records")])

    @classmethod
    def fit(cls, rows, train_until, val_share=0.1):
        rows = rows.sort_values("start")
        levels = {f: sorted(rows[f].dropna().unique().tolist()) for f in CATEGORICAL}
        model = cls(None, levels, {}, 1.0, train_until)
        X, y = model.matrix(rows), np.log1p(rows["duration"].to_numpy(float))
        n_val = int(len(rows) * val_share)
        cats = [FEATURES.index(f) for f in CATEGORICAL]
        train = lgb.Dataset(X[:-n_val], y[:-n_val], feature_name=FEATURES, categorical_feature=cats)
        val = lgb.Dataset(X[-n_val:], y[-n_val:], reference=train)
        model.booster = lgb.train(PARAMS, train, num_boost_round=2000, valid_sets=[val],
                                  callbacks=[lgb.early_stopping(50, verbose=False)])
        val_rows = pd.DataFrame({"real": np.expm1(y[-n_val:]),
                                 "pred": np.expm1(model.booster.predict(X[-n_val:]))})
        by_activity = val_rows.groupby(rows["activity"].to_numpy()[-n_val:]).agg(["sum", "size"])
        by_activity = by_activity[by_activity[("real", "size")] >= MIN_SMEAR_ROWS]
        smear = by_activity[("real", "sum")] / by_activity[("pred", "sum")]
        pooled = val_rows["real"].sum() / val_rows["pred"].sum()
        return cls(model.booster, levels, {a: float(f) for a, f in smear.items()},
                   float(pooled), train_until)

    def smear_factors(self, X):
        """Smearing factor for each row of X, by its activity."""
        codes = X[:, ACTIVITY_COL]
        codes = np.where(np.isnan(codes), len(self._smear_by_code) - 1, codes).astype(int)
        return self._smear_by_code[codes]

    def predict(self, X, smeared=True):
        """Mean duration per row of X (the median if smeared=False)."""
        pred = np.expm1(self.booster.predict(X, num_threads=1))
        return pred * self.smear_factors(X) if smeared else pred

    def sample(self, ctx, rng):
        return max(self.predict(np.array([row(ctx, self._codes)]))[0], 0.0)

    def save(self, path):
        path.mkdir(exist_ok=True)
        self.booster.save_model(path / "model.txt")
        with open(path / "meta.json", "w") as f:
            json.dump({"levels": self.levels, "smear": self.smear, "smear_pooled": self.smear_pooled,
                       "train_until": self.train_until}, f)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(path / "meta.json") as f:
            meta = json.load(f)
        return cls(lgb.Booster(model_file=path / "model.txt"), **meta)
