# How to use the 1.5 Branching Decisions module

## branching.py

`BranchingModelImpl` implements the `BranchingModel` protocol of the simulator. It decides **which enabled transition fires next** and **samples the attributes** of cases and events. It uses only the Python standard library (no scikit-learn): everything it needs is exported as plain JSON files by the notebooks.

### Modes

| Mode | How a branch is chosen | Required file |
|---|---|---|
| `basic` | Static probability of each branch, from the alignments (`branching_basic_.ipynb`) | `branching_probabilities_basic.json` |
| `advanced` | Decision tree per decision point, using the case history and attributes (`branching_advanced_final.ipynb`) | `branch_trees.json` |

In both modes the branch is **sampled** from the probabilities (the most likely branch is never taken deterministically), restricted to the enabled transitions and renormalized. Attribute sampling is independent of the mode.

### Example of usage

```python
from src.branching_decisions.branching import BranchingModelImpl

# basic
model = BranchingModelImpl("basic",
                           probabilities_json="branching_probabilities_basic.json",
                           attributes_json="src/branching_decisions/branching_advanced/attributes.json",
                           seed=42)

# advanced
model = BranchingModelImpl("advanced",
                           trees_json="src/branching_decisions/branching_advanced/branch_trees.json",
                           attributes_json="src/branching_decisions/branching_advanced/attributes.json",
                           seed=42)

# Use once at start-up: raises if a branch is not a transition of the net that the simulator loads.
model.validate(net_transitions)
```

Main constructor options:
- `seed`: seed of the random generator.
- `concurrency`: `"silent_first"` (default), `"uniform"` or `"first"`: order of independent enabled transitions.
- `time_unit_s`: seconds in one unit of the simulation clock (default `1.0`).
- `leaf_smoothing`: default `0.0` (leaves exactly as trained); `a > 0` adds `a` pseudo-counts of the static probabilities to every leaf.
- `update_case_attributes`: `sample_attributes` also writes the sampled values in `case.attributes` (default `True`).
- `sample_case_attributes`: draw the case attributes the first time the model sees a case (default `True`).
- `track_choices`: `choose_transition` records the chosen transition in the case history (default `True`).
- `start_time_fn`: start time of a case that has no `.start_time`.

`branch_probabilities(case, enabled, current_time)` returns the probability of each enabled transition without changing the state of the model, which is useful to debug a decision.

### How the simulator must use it

| Call | When |
|---|---|
| `choose_transition(case, enabled, current_time)` | Every time a case fires a transition, **once per firing and also when only one transition is enabled** (it updates the case history). Pass the time at which the activity **starts**: `elapsed_h` is measured up to the last fired activity, as in training. |
| `sample_attributes(case, activity, current_time)` | When the activity **is executed**, after choosing it (so `last_<attr>` only contains previous activities). Returns the event attributes and, by default, also writes them in `case.attributes`. |
| `sample_case_attributes(case)` | Optional at spawn. It is called automatically the first time the model sees a case. |
| `forget(case)` / `reset()` | When a case finishes / before a new replication. |

If the engine already records the firings itself, create the model with `track_choices=False` and call `observe_firing(case, transition, current_time)` instead.

### Attributes (`attributes.json`)

- **Event attributes:** per activity, how often each attribute is written and its distribution (e.g. `CreditScore` in `O_Create Offer`). Only the attributes in `EVENT_ATTRS` of the advanced notebook are exported. `org:resource`, `time:timestamp`, `concept:name` and `lifecycle:transition` are **not** sampled here: they must be produced by the simulator (resource model and clock).
- **Case attributes** (`__case__` section): rows of real cases, so a case is sampled **jointly** (`LoanGoal`, `ApplicationType` and `RequestedAmount` keep their correlations). They are written in `case.attributes` the first time the model sees the case. `case.attributes` must be a `dict` for them to be stored. Attributes that the simulator has already set are never overwritten, and the rest are sampled among the real cases that agree with them (any case if none agrees). Use `sample_case_attributes=False` if the simulator generates them itself.

The trees use `case_<attr>` and `last_<attr>` as features. If they are missing, the trees silently route every case through the same branch, so the model **warns** at start-up when `attributes.json` does not provide an attribute used by the trees.

### Regenerating the files

The generated files are already in the repository: `branch_trees.json` and `attributes.json` in `src/branching_decisions/branching_advanced/`, and `branching_probabilities_basic.json` in `src/branching_decisions/cache/`. To regenerate them:

1. Run `branching_basic_.ipynb` to get `branching_probabilities_basic.json`.
2. Run `branching_advanced_final.ipynb` to get `branch_trees.json` and `attributes.json`.

Changing `EVENT_ATTRS`, `CASE_ATTRS` or `LAST_K` changes the features of the trees, so all advanced files must be regenerated together. Branch names are the transition names of the Petri net cached by the notebooks, so the simulator must use that same net.

### Limitations

- The order between independent (concurrent) transitions is not learned from the log: it follows the `concurrency` policy.
- In training, model moves of the alignment do not enter the case history, while in simulation every fired labeled transition does.
- A decision point uses its static probabilities instead of a tree when it has too few observations (`MIN_OBS`) or, if `EXPORT_ONLY_IF_BEATS_STATIC = True` in the advanced notebook, when its tree does not beat the static probabilities.