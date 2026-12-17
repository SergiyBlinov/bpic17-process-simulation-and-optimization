# Processing times (1.3)

How to use the processing time model from the simulation engine.

## 1. Fit the model

The model needs to be fitted first. The fitted models are loaded from
`artifacts/`, and those files are gitignored, so everyone has to create them once
on their own machine before running the simulation. Refit whenever you change the
`--train-until` date, because the saved artifacts still hold the values from the
old training period. Do this for each variant separately, `distribution` and `point`,
since each run only updates the artifact of the variant it was given.

Run from `src/`:

```bash
python -m processing_times.scripts.fit --model distribution --train-until 2016-10-01 --log ../data/BPI_Challenge_2017.xes
```

- `--model`: which model to fit (`distribution` or `point`).
- `--train-until`: cut-off date (`YYYY-MM-DD`, default `2016-10-01`); only cases that start before it are used for fitting, the rest are kept for evaluation.
- `--log`: path to the BPIC17 `.xes` event log, relative to `src/` (default `../data/BPI_Challenge_2017.xes`).

This writes `artifacts/distribution.json` for `distribution`, or `artifacts/point/model.txt` and `artifacts/point/meta.json` for `point`.

The two variants:

- **`distribution`**: one fitted distribution per activity (lognorm, gamma, weibull_min or expon, picked by AIC). The duration is drawn at random from it.
- **`point`**: a LightGBM model that predicts the mean duration from the context (activity, case attributes, resource, weekday, hour, case history). The same context always gives the same duration.

## 2. Build the model

`make_processing_time_model()` takes no parameters:

```python
from processing_times import make_processing_time_model

processing_times = make_processing_time_model()
```

To change its behaviour, edit the settings at the top of `processing_time_model.py`:

- **`VARIANT`** = `"distribution"`
  - Which processing time model to load (`"distribution"` or `"point"`).
  - Must match a `--model` you have fitted.
- **`SEED`** = `1`
  - Random seed. The same seed gives the same durations.
  - Only used by `distribution`; `point` has no randomness.
- **`SIM_START`** = `datetime(2016, 10, 1)`
  - Must equal the engine's start datetime. The simulation time `0.0` corresponds to this moment.

## 3. Call `sample_duration(case, task, resource, current_time)`

- **Parameters:**
  - `case` is the `Case`. Its `case_id`, `arrival_time` and `attributes` (`LoanGoal`, `ApplicationType`, `RequestedAmount`) are used.
  - `task` is the `TaskInstance` that starts. Only `task.activity` is used.
  - `resource` is the `Resource` doing the task, or `None`.
  - `current_time` is a float, the simulation time in **seconds since `SIM_START`** at which the task starts.
- **Returns:** a float, the active work duration in seconds (waiting time in the queue is not included).
  - Silent transitions (`task.activity` is `None` or `""`) return `0.0`.
  - `A_` and `O_` activities return `0.0`.
  - `W_` activities the fitted model knows return a duration. With `--train-until 2016-10-01` these are
    `W_Assess potential fraud`, `W_Call after offers`, `W_Call incomplete files`,
    `W_Complete application`, `W_Handle leads` and `W_Validate application`.
  - Any other activity name raises a `ValueError`. Names must match BPIC17 exactly.

Usage rules:

- Call it exactly once for every transition that starts, including `A_`, `O_` and silent ones, in the order they start.
  The model keeps a history per case (previous activity, number of activities and offers), and every call adds to it.
- Call it when the task starts, passing the start time as `current_time`.

```python
from processing_times import make_processing_time_model

processing_times = make_processing_time_model()

# when a task of a case starts at time t
duration = processing_times.sample_duration(case, task, resource, t)

# the task completes at
completion_time = t + duration
```
