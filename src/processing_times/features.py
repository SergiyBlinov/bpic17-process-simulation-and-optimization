"""Case history and feature rows, shared by scripts/fit.py and the runtime adapter.

The case history collects information about all prior activities of the case.
A_ and O_ events count at their complete timestamp, W_ items at their first start.
"""

import math

FEATURES = [
    "activity", "LoanGoal", "ApplicationType", "RequestedAmount", "resource_id",
    "weekday", "hour", "prev_activity", "n_activities", "n_offers", "time_since_case_start",
]
CATEGORICAL = ["activity", "LoanGoal", "ApplicationType", "resource_id", "prev_activity"]

# All A_ and O_ activities contribute to the case history. This fails if they do not match the following:
ZERO_DURATION_ACTIVITIES = frozenset({
    "A_Accepted", "A_Cancelled", "A_Complete", "A_Concept", "A_Create Application",
    "A_Denied", "A_Incomplete", "A_Pending", "A_Submitted", "A_Validating",
    "O_Accepted", "O_Cancelled", "O_Create Offer", "O_Created", "O_Refused",
    "O_Returned", "O_Sent (mail and online)", "O_Sent (online only)",
})


def new_history():
    return {"prev_activity": "START", "n_activities": 0, "n_offers": 0}


def update_history(hist, activity):
    hist["prev_activity"] = activity
    hist["n_activities"] += 1
    hist["n_offers"] += activity == "O_Create Offer"


def context(hist, activity, attrs, resource_id, local_dt, since_start):
    """Context known when activity starts. local_dt is Europe/Amsterdam local time."""
    return {
        "activity": activity,
        "LoanGoal": attrs.get("LoanGoal"),
        "ApplicationType": attrs.get("ApplicationType"),
        "RequestedAmount": attrs.get("RequestedAmount"),
        "resource_id": resource_id or "unknown",
        "weekday": local_dt.weekday(),
        "hour": local_dt.hour,
        "prev_activity": hist["prev_activity"],
        "n_activities": hist["n_activities"],
        "n_offers": hist["n_offers"],
        "time_since_case_start": since_start,
    }


def row(ctx, levels):
    """Numeric feature row; categoricals become their index in `levels` (unseen -> NaN)."""
    out = []
    for f in FEATURES:
        v = ctx[f]
        if f in levels:
            v = levels[f].get(v, math.nan)
        out.append(math.nan if v is None else float(v))
    return out
