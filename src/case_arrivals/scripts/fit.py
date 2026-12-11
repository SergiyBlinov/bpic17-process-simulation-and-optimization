"""Fit the arrival models on the train period and write artifacts/.

Run from src/ e.g.:
    python -m case_arrivals.scripts.fit --variant basic --train-until 2016-10-01
"""

import argparse

import pandas as pd
import pm4py

from ..arrival_model import ARTIFACTS, TIME_MODELS
from ..attribute_sampler import CASE_ATTRIBUTES, AttributeSampler


def load_log(path):
    log = pm4py.read_xes(str(path))
    return log[["case:concept:name", "concept:name", "time:timestamp", *CASE_ATTRIBUTES]]


def split_by_case_start(log, until):
    """Split the log into training and testing data by each case's first timestamp."""
    starts = log.groupby("case:concept:name")["time:timestamp"].transform("min")
    in_train = starts < pd.Timestamp(until, tz="UTC")
    return log[in_train], log[~in_train]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(TIME_MODELS), default="basic")
    parser.add_argument("--train-until", default="2016-10-01")
    parser.add_argument("--log", default="../data/BPI_Challenge_2017.xes")
    args = parser.parse_args()

    train, _ = split_by_case_start(load_log(args.log), args.train_until)

    time_model = TIME_MODELS[args.variant].fit(train, args.train_until)
    time_model.save(ARTIFACTS / f"{args.variant}_arrivals.json")
    AttributeSampler.fit(train).save(ARTIFACTS / "attribute_sampler.json")
    print(time_model)


if __name__ == "__main__":
    main()
