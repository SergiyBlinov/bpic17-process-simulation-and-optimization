# Case arrivals (1.2)

How to use the case arrival model from the simulation engine.

## 1. Fit the model

The model needs to be fitted first. The fitted models are loaded from
`artifacts/`, and those files are gitignored, so everyone has to create them once
on their own machine before running the simulation. Refit whenever you change the
`--train-until` date, because the saved artifacts still hold the values from the
old training period. Do this for each variant separately, `basic` and `advanced`,
since each run only updates the artifact of the variant it was given.

Run from `src/`:

```bash
python -m case_arrivals.scripts.fit --variant basic --train-until 2016-10-01 --log ../data/BPI_Challenge_2017.xes
```

- `--variant`: which model to fit (`basic` or `advanced`).
- `--train-until`: cut-off date (`YYYY-MM-DD`); only cases that start before it are used for fitting, the rest are kept for evaluation.
- `--log`: path to the BPIC17 `.xes` event log, relative to `src/`.

This writes `artifacts/<variant>_arrivals.json` and `artifacts/attribute_sampler.json`.

## 2. Build the model

`make_arrival_model()` takes no parameters:

```python
from case_arrivals import make_arrival_model

arrivals = make_arrival_model()
```

To change its behaviour, edit the settings at the top of `arrival_model.py`:

- **`VARIANT`** = `"basic"`
  - Which arrival time model to load.
  - Must match a `--variant` you have fitted.
- **`MAX_CASES`** = `1000`
  - How many cases are generated.
  - This is what ends the simulation: after the last case, `next_arrival` returns `None`.
- **`SEED`** = `1`
  - Random seed. The same seed gives the same arrival times and attributes.
- **`SIM_START`** = `datetime(2016, 10, 1)`
  - Must equal the engine's start datetime. The simulation time `0.0` corresponds to this moment.

## 3. Call `next_arrival(current_time)`

- **Parameter:** `current_time` is a float, the simulation time in **seconds since `SIM_START`**.
- **Returns:** `(t, attrs)` or `None`.
  - `t` is a float in seconds: the time of the next arrival.
  - `attrs` is a dict, for example `{"LoanGoal": "Car", "ApplicationType": "New credit", "RequestedAmount": 15000.0}`.
  - `None` means `MAX_CASES` has been reached, so no more cases will arrive.

Usage rules:

- Call it once at the start with `0.0` to get the first arrival.
- After that, call it only while handling an arrival event, passing that event's own timestamp. Each new arrival is the previous one plus a random gap.

```python
from case_arrivals import make_arrival_model

arrivals = make_arrival_model()

# engine start: first arrival
t, attrs = arrivals.next_arrival(0.0)

# while handling that arrival at time t: next arrival
t, attrs = arrivals.next_arrival(t)
```
