"""Fit the processing time models on the train period and write artifacts/.

Run from src/ e.g.:
    python -m processing_times.scripts.fit --model distribution --train-until 2016-10-01
    python -m processing_times.scripts.fit --model point
"""

import argparse

import pandas as pd
import pm4py

from ..features import context, new_history, update_history
from ..processing_time_model import ARTIFACTS

CASE_ATTRIBUTES = ["case:LoanGoal", "case:ApplicationType", "case:RequestedAmount"]
# Some activities are suspended by User_1 (the system) at exactly midnight. Probably a real person forgot
# to suspend their work item. Keeping them would inflate the duration, so all work segments suspended by
# User_1 at midnight are filtered out, if they are longer than:
MAX_AUTO_SUSPEND = 3600
COLUMNS = ["case:concept:name", "concept:name", "lifecycle:transition", "time:timestamp", "org:resource"]


def load_log(path):
    log = pm4py.read_xes(str(path))[COLUMNS + CASE_ATTRIBUTES]
    return log.sort_values("time:timestamp", kind="stable").sort_values("case:concept:name", kind="stable")


def split_by_case_start(log, until):
    """Split the log into training and testing data by each case's first timestamp."""
    starts = log.groupby("case:concept:name")["time:timestamp"].transform("min")
    in_train = starts < pd.Timestamp(until, tz="UTC")
    return log[in_train], log[~in_train]


def extract_durations(log):
    """One row per started W_ work item: its context at the first start and its active duration.

    Replays each case in timestamp order. A_/O_ events enter the history at their
    complete event, W_ items at their first start.
    Active duration = sum of the segments start|resume -> suspend|complete|ate_abort.
    """
    ts = log["time:timestamp"]
    cols = [
        log["case:concept:name"], log["concept:name"], log["lifecycle:transition"],
        (ts - ts.min()).dt.total_seconds(), ts.dt.tz_convert("Europe/Amsterdam"),
        log["org:resource"], *(log[c] for c in CASE_ATTRIBUTES),
    ]
    rows, current, dropped = [], None, 0
    for case, act, lc, t, local, res, goal, app_type, amount in zip(*(c.to_numpy() for c in cols)):
        if case != current:
            current, hist, open_items, t0 = case, new_history(), {}, t
            attrs = {"LoanGoal": goal, "ApplicationType": app_type, "RequestedAmount": amount}
        if not act.startswith("W_"):
            if lc == "complete":
                update_history(hist, act)
            continue

        item = open_items.get(act)
        if item is None:
            if lc not in ("schedule", "start"):
                continue
            item = open_items[act] = {"ctx": None, "seg": None, "active": 0.0, "max_seg": 0.0}
        if lc in ("start", "resume"):
            if item["ctx"] is None:
                item.update(ctx=context(hist, act, attrs, res, local, t - t0), first=t, start=local)
                update_history(hist, act)
            if item["seg"] is not None:  # start while a segment is open (resume -> start): keep the open time
                open_seg = t - item["seg"]
                item["active"] += open_seg
                item["max_seg"] = max(item["max_seg"], open_seg)
            item["seg"] = t
        elif lc in ("suspend", "complete", "ate_abort") and item["seg"] is not None:
            seg = t - item["seg"]
            item["seg"] = None
            if (lc == "suspend" and res == "User_1" and local.hour == 0 and local.minute == 0
                    and seg > MAX_AUTO_SUSPEND):
                dropped += 1
            else:
                item["active"] += seg
                item["max_seg"] = max(item["max_seg"], seg)
        if lc in ("complete", "ate_abort", "withdraw"):
            del open_items[act]
            if item["ctx"] is not None:
                rows.append({**item["ctx"], "case_id": case, "start": item["start"],
                             "duration": item["active"], "wall": t - item["first"],
                             "max_segment": item["max_seg"], "aborted": lc == "ate_abort"})
    durations = pd.DataFrame(rows)
    durations.attrs["dropped_auto_suspend"] = dropped
    return durations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["distribution", "point"], required=True)
    parser.add_argument("--train-until", default="2016-10-01")
    parser.add_argument("--log", default="../data/BPI_Challenge_2017.xes")
    args = parser.parse_args()

    train, _ = split_by_case_start(load_log(args.log), args.train_until)
    durations = extract_durations(train)
    print(f"dropped {durations.attrs['dropped_auto_suspend']} midnight auto-suspend segments")

    if args.model == "distribution":
        from ..basic_distribution import DistributionModel
        model = DistributionModel.fit(durations, args.train_until)
        model.save(ARTIFACTS / "distribution.json")
        for activity, d in model.dists.items():
            print(f"{activity:32s} n={d['n']:6d}  {d['dist']:12s} ks={d.get('ks', float('nan')):.3f}")
    else:
        from ..basic_point import PointModel
        model = PointModel.fit(durations, args.train_until)
        model.save(ARTIFACTS / "point")
        print(f"best iteration {model.booster.best_iteration}, pooled smearing factor {model.smear_pooled:.3f}")
        for activity in model.levels["activity"]:
            factor = model.smear.get(activity)
            print(f"{activity:32s} smear={factor:.3f}" if factor is not None else f"{activity:32s} smear=pooled")


if __name__ == "__main__":
    main()
