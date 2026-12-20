"""branching.py

This is the implementation of section 1.5 Branching Decision.

AUTHOR: Milena Fernanda Rivera Hernández
OBJECTIVE: Build a model that makes the branching decisions at a decision point
           depend on explicit probabilities.
VERSION DATE: 20/12/2026
"""

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Imports
from __future__ import annotations
import json
import math
import random
import re
import struct
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping
from src.simulator.interfaces import BranchingModel
from src.simulator.model import Case, Transition

__all__ = ["BranchingModel", "BranchingModelImpl", "AttributeSampler"]

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Helpers

def _name(t: Transition) -> str:
    if isinstance(t, str):
        return t
    return t.transition_id if hasattr(t, "transition_id") else t.name

def _label(t: Transition) -> str | None:
    if isinstance(t, str) or getattr(t, "is_silent", False):
        return None
    return getattr(t, "activity", getattr(t, "label", None))

def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))

def _f32(x: float) -> float:
    """
    Rounds to float32 like scikit-learn does before comparing with a threshold.
    """
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return x

def _normalize(w: list[float]) -> list[float]:
    s = sum(w)
    return [x / s for x in w] if s > 0 else [1.0 / len(w)] * len(w)

def _leaf(tree: dict, feat: Mapping[str, Any]) -> dict:
    """
    Walks a tree exported by the advanced notebook down to its leaf. 
    Same rules as in training: a numeric feature that was never observed counts as -1.
    A categorical feature that is missing or different from the value goes left.
    """
    node = tree
    while "p" not in node:
        v = feat.get(node["feature"])
        if "equals" in node:
            left = _missing(v) or str(v) != node["equals"]
        else:
            try:
                x = float(v)
            except (TypeError, ValueError):
                x = float("nan")
            left = (-1.0 if math.isnan(x) else _f32(x)) <= node["threshold"]
        node = node["left"] if left else node["right"]
    return node

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Attributes

class AttributeSampler:
    """
    Samples attributes from the distributions learned from the event log: 
    the event attributes of an activity ({activity: {attribute: distribution}}) and, 
    optionally, the attributes of a whole case. The case attributes are stored
    under the reserved key "__case__" as {"attrs": [...], "rows": [[...], ...]}: rows of real cases, 
    so that a case is sampled jointly (LoanGoal, ApplicationType and RequestedAmount keep their correlations).
    """

    CASE_KEY = "__case__"

    def __init__(self, spec: Mapping[str, Any]):
        self.case_spec = spec.get(self.CASE_KEY)
        self.spec = {a: d for a, d in spec.items() if a != self.CASE_KEY}

    def sample_case(self, rng: random.Random, given: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """sample_case
        Draws the attributes of a new case: one real case of the log, chosen uniformly among the ones that agree with the
        attributes the case already has (given), if any of them does; otherwise among all of them.
        -------
        Params:
            - rng (random.Random): Random generator.
            - given (Mapping | None): Case attributes that are already set (they are not overwritten by the caller).
        -------
        Return:
            - dict[str, Any]: Case attributes ({} if attributes.json has no case attributes). Missing values are left out.
        """
        if not self.case_spec or not self.case_spec.get("rows"):
            return {}
        attrs, rows = self.case_spec["attrs"], self.case_spec["rows"]
        fixed = [(i, given[a]) for i, a in enumerate(attrs) if given and a in given]
        if fixed:
            rows = [r for r in rows if all(r[i] == v for i, v in fixed)] or rows
        row = rng.choice(rows)
        return {a: v for a, v in zip(self.case_spec["attrs"], row) if v is not None}

    @classmethod
    def from_json(cls, path: str | Path) -> "AttributeSampler":
        """from_json
        Loads the distributions exported by the advanced notebook (attributes.json).
        -------
        Params:
            - path (str | Path): JSON file.
        -------
        Return:
            - AttributeSampler: The sampler.
        """
        return cls(json.loads(Path(path).read_text()))

    def sample(self, activity: str, rng: random.Random) -> dict[str, Any]:
        """sample
        Draws the attributes of one execution of an activity (each one with its probability of being written).
        -------
        Params:
            - activity (str): Activity label.
            - rng (random.Random): Random generator.
        -------
        Return:
            - dict[str, Any]: Sampled attributes ({} if the activity writes none).
        """
        out: dict[str, Any] = {}
        for attr, s in self.spec.get(activity, {}).items():
            if rng.random() >= s["presence"]:
                continue
            if s["kind"] == "discrete":
                out[attr] = rng.choices(s["values"], weights=s["probs"])[0]
            else: # quantiles at evenly spaced levels: inverse CDF
                q = s["values"]
                pos = rng.random() * (len(q) - 1)
                lo = int(pos)
                v = q[lo] + (pos - lo) * (q[min(lo + 1, len(q) - 1)] - q[lo])
                out[attr] = int(round(v)) if s.get("integer") else v
        return out

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Branching model

class _CaseState:
    """History of one case, as seen by the branching model."""
    __slots__ = ("hist", "seen", "last_val", "t_start", "t_last")

    def __init__(self, t_start: float):
        self.hist: list[str] = []
        self.seen: Counter = Counter()
        self.last_val: dict[str, Any] = {}
        self.t_start, self.t_last = t_start, None

class BranchingModelImpl:
    """Branching model.
        mode='basic': static probabilities.
        mode='advanced': decision trees.
        Attribute sampling (sample_attributes) is available in both modes whenever attributes_json is given.
    """

    def __init__(self, mode: str = "advanced", probabilities_json: str | Path | None = None,
                 trees_json: str | Path | None = None, attributes_json: str | Path | None = None, *,
                 seed: int | None = None, concurrency: str = "silent_first", time_unit_s: float = 1.0,
                 leaf_smoothing: float = 0.0, update_case_attributes: bool = True, track_choices: bool = True, sample_case_attributes: bool = True,
                 start_time_fn: Callable[[Case], float | None] | None = None):
        """__init__
        Params:
            - mode (str): 'basic' (needs probabilities_json) or 'advanced' (needs trees_json; probabilities_json is optional
                  and only used for decision points that are missing in the JSON).
            - probabilities_json (str | Path | None): branching_probabilities_basic.json of the basic notebook.
            - trees_json (str | Path | None): branch_trees.json of the advanced notebook.
            - attributes_json (str | Path | None): attributes.json of the advanced notebook (event attributes per activity and the
                                                   '__case__' rows of real cases; optional, works in both modes).
            - seed (int | None): Seed of the random generator.
            - concurrency (str): Order of independent enabled transitions (different decision points or no decision):
                  'silent_first' (silent transitions that are not decisions first, else random), 'uniform' or 'first'.
            - time_unit_s (float): Seconds in one unit of the simulation clock.
            - leaf_smoothing (float): Pseudo-count of the static probabilities added to every leaf (0 = as trained).
            - update_case_attributes (bool): sample_attributes also writes the values in case.attributes.
            - track_choices (bool): choose_transition records the returned transition in the case history.
            - sample_case_attributes (bool): The first time the model sees a case it draws its case attributes
                  (attributes.json, key '__case__') into case.attributes, only the ones the case does not have yet.
            - start_time_fn (Callable | None): Start time of a case without .start_time.
        """
        if mode not in ("basic", "advanced"):
            raise ValueError("mode must be 'basic' or 'advanced'")
        if concurrency not in ("silent_first", "uniform", "first"):
            raise ValueError("concurrency must be 'silent_first', 'uniform' or 'first'")
        self.mode, self.concurrency, self.leaf_smoothing = mode, concurrency, float(leaf_smoothing)
        self.time_unit_s, self.update_case_attributes = float(time_unit_s), update_case_attributes
        self.track_choices, self.start_time_fn = track_choices, start_time_fn
        self.auto_case_attributes = sample_case_attributes
        self.rng = random.Random(seed)
        self._dps: dict[str, dict[str, Any]] = {}      # decision point -> {branches, pos, prior, tree}
        self._t2dps: dict[str, list[str]] = {}         # transition name -> decision points it belongs to
        self._plan: list[tuple[str, str, Any]] = []
        self._states: dict[Any, _CaseState] = {}
        # attribute sampling is independent of the branching mode: it works in 'basic' and in 'advanced'
        self.attributes = AttributeSampler.from_json(attributes_json) if attributes_json else None

        if mode == "basic":
            if probabilities_json is None:
                raise ValueError("mode='basic' needs probabilities_json")
            self._load_probabilities_json(probabilities_json)
        else:
            if trees_json is None:
                raise ValueError("mode='advanced' needs trees_json")
            art = json.loads(Path(trees_json).read_text())
            self._plan = self._feature_plan(art["feature_cols"])
            for dp, d in art["decision_points"].items():
                self._add_dp(dp, d["branches"], d["prior"], d.get("tree"))
            if probabilities_json is not None: # decision points that the JSON does not have
                self._load_probabilities_json(probabilities_json, only_missing=True)
            self._warn_missing_features()

    # Loading
    def _warn_missing_features(self) -> None:
        """_warn_missing_features
        Warns when the trees use features that this model cannot produce by itself:
          - event attributes (last_<attr>) come only from sample_attributes, so they need attributes.json to have a
            distribution for them (per activity).
          - case attributes (case_<attr>) are sampled by this model from the '__case__' section of attributes.json (and
            never overwrite what the simulator has already set in case.attributes). If that section is missing or does not
            include one of them, the simulator must set it in case.attributes when it spawns the case.
        Otherwise they count as 'never observed' (-1 / missing) and the trees silently route every case through the same
        branch.
        """
        cs = self.attributes.case_spec if self.attributes else None
        used_case = {arg for c, kind, arg in self._plan if kind == "case"}
        missing_case = sorted(used_case - set(cs["attrs"] if cs else []))
        if missing_case:
            warnings.warn(f"The trees use the case attributes {missing_case} but attributes_json does not sample them "
                          f"('__case__' section): the simulator must set them in case.attributes when it spawns the case.")
        used = {arg for c, kind, arg in self._plan if kind == "last"}
        known = {a for acts in (self.attributes.spec.values() if self.attributes else []) for a in acts}
        missing = sorted(used - known)
        if missing:
            warnings.warn(f"The trees use the event attributes {missing} but attributes_json does not provide them: "
                          f"last_<attr> will always be missing (-1).")

    def validate(self, transitions: list[Transition], strict: bool = True) -> list[str]:
        """validate
        Checks that every branch of the loaded decision points exists in the simulator's net (same names as the Petri net of
        the notebooks). A name that does not match is NOT an error at run time: the transition just stops being a decision
        and is chosen uniformly, so call this once at start-up.
        -------
        Params:
            - transitions (list[Transition]): All transitions of the simulator's net.
            - strict (bool): Raise ValueError if some branch is missing. Defaults to True.
        -------
        Return:
            - list[str]: Branch names of the JSON files that are not in the net (empty if everything matches).
        """
        names = {_name(t) for t in transitions}
        missing = sorted(set(self._t2dps) - names)
        if missing and strict:
            raise ValueError(f"{len(missing)} branches are not transitions of the net, e.g. {missing[:3]}")
        return missing

    def _add_dp(self, dp: str, branches: list[str], prior: list[float | None], tree: dict | None) -> None:
        if prior is None: # the advanced notebook may export prior=None for a decision point never reached in the log
            prior = [None] * len(branches)
        p = [float("nan") if x is None else float(x) for x in prior]
        if any(math.isnan(x) for x in p) or sum(p) <= 0: # never reached in the log: uniform
            p = [1.0] * len(branches)
        self._dps[dp] = {"branches": list(branches), "pos": {b: i for i, b in enumerate(branches)},
                         "prior": _normalize(p), "tree": tree}
        for b in branches:
            self._t2dps.setdefault(b, []).append(dp)

    def _load_probabilities_json(self, path: str | Path, only_missing: bool = False) -> None:
        """
        Load the per-decision branch lists exported by branching_basic_.ipynb.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for dp, rows in data.items():
            if only_missing and dp in self._dps:
                continue
            if not rows:
                raise ValueError(f"No branches for decision point {dp}")
            branches = [row["transition"] for row in rows]
            prior = [row["probability"] for row in rows]
            self._add_dp(dp, branches, prior, None)

    @staticmethod
    def _feature_plan(feature_cols: list[str]) -> list[tuple[str, str, Any]]:
        """
        How each raw feature is computed from the case state (names as built by the advanced notebook):
        case_<attr>, act_<i> (act_1 = last activity), n_events, elapsed_h, n_<activity>, last_<attr>.
        """
        plan = []
        for c in feature_cols:
            if c == "n_events":
                plan.append((c, "n_events", None))
            elif c == "elapsed_h":
                plan.append((c, "elapsed", None))
            elif re.fullmatch(r"act_\d+", c):
                plan.append((c, "act", int(c[4:])))
            elif c.startswith("case_"):
                plan.append((c, "case", c[5:]))
            elif c.startswith("last_"):
                plan.append((c, "last", c[5:]))
            elif c.startswith("n_"):
                plan.append((c, "count", c[2:]))
            else:
                raise ValueError(f"Unknown feature: {c}")
        return plan

    # Case state
    @staticmethod
    def _key(case: Case) -> Any:
        for a in ("id", "case_id", "uid", "name"):
            if getattr(case, a, None) is not None:
                return getattr(case, a)
        return id(case)

    def _state(self, case: Case, now: float) -> _CaseState:
        k = self._key(case)
        st = self._states.get(k)
        if st is None:
            t0 = self.start_time_fn(case) if self.start_time_fn else None
            if t0 is None:
                t0 = next((getattr(case, a) for a in ("start_time", "arrival_time") if getattr(case, a, None) is not None), now)
            st = self._states[k] = _CaseState(float(t0))
            if self.auto_case_attributes: # the case is new: its case attributes must exist before the first decision
                self.sample_case_attributes(case)
        return st

    def sample_case_attributes(self, case: Case) -> dict[str, Any]:
        """sample_case_attributes
        Samples the case attributes (spawn time) and writes in case.attributes the ones that the case does not have yet, so
        attributes already set by the simulator are never overwritten. It is called automatically the first time the model
        sees a case (see sample_case_attributes in the constructor); the simulator can also call it at spawn.
        -------
        Params:
            - case (Case): New case.
        -------
        Return:
            - dict[str, Any]: The sampled case attributes ({} without case attributes in attributes.json).
        """
        attrs = getattr(case, "attributes", None)
        out = self.attributes.sample_case(self.rng, attrs if isinstance(attrs, dict) else None) if self.attributes else {}
        if out and isinstance(attrs, dict):
            for a, v in out.items():
                attrs.setdefault(a, v)
        return out

    def forget(self, case: Case) -> None:
        """forget
        Releases the history of a finished case.
        -------
        Params:
            - case (Case): Finished case.
        -------
        Return:
            - None
        """
        self._states.pop(self._key(case), None)

    def reset(self) -> None:
        """reset
        Forgets every case (start of a new simulation run).
        -------
        Return:
            - None
        """
        self._states.clear()

    def observe_firing(self, case: Case, transition: Transition, current_time: float) -> None:
        """observe_firing
        Registers that a transition fired for a case: a transition with a label is one event of its history, a silent
        one is not. choose_transition calls it unless track_choices=False.
        -------
        Params:
            - case (Case): Case.
            - transition (Transition): Transition that fired.
            - current_time (float): Simulation time of the firing.
        -------
        Return:
            - None
        """
        st, lab = self._state(case, current_time), _label(transition)
        if lab is not None:
            st.hist.append(lab)
            st.seen[lab] += 1
            st.t_last = current_time

    def _features(self, case: Case, st: _CaseState) -> dict[str, Any]:
        """
        Raw features of the case, as built by the advanced notebook. 
        
        NOTE: elapsed_h is measured from the start of the case to the LAST LABELED FIRING 
              (in the log: to the start event of the last activity), not to current_time. For it
              to match the training data, choose_transition must receive the time at which the activity starts.
        """
        attrs = getattr(case, "attributes", None) or {}
        out: dict[str, Any] = {}
        for c, kind, arg in self._plan:
            if kind == "case":
                out[c] = attrs.get(arg, attrs.get("case:" + arg, getattr(case, arg, None)))
            elif kind == "act":
                out[c] = st.hist[-arg] if len(st.hist) >= arg else "<none>"
            elif kind == "count":
                out[c] = st.seen.get(arg, 0)
            elif kind == "n_events":
                out[c] = len(st.hist)
            elif kind == "elapsed":
                out[c] = 0.0 if st.t_last is None else (st.t_last - st.t_start) * self.time_unit_s / 3600.0
            else:
                out[c] = st.last_val.get(arg)
        return out

    # Decisions
    def _dp_vector(self, dp: str, case: Case, st: _CaseState, ctx: dict) -> list[float]:
        """
        Probability of every branch of a decision point: 
            from its tree (advanced) or its static probabilities.
        """
        d = self._dps[dp]
        if d["tree"] is None:
            return d["prior"]
        if "feat" not in ctx:
            ctx["feat"] = self._features(case, st)
        leaf = _leaf(d["tree"], ctx["feat"])
        p = _normalize([leaf["p"].get(b, 0.0) for b in d["branches"]])
        a = self.leaf_smoothing
        return [(leaf["n"] * x + a * q) / (leaf["n"] + a) for x, q in zip(p, d["prior"])] if a > 0 else p

    def _groups(self, items: list[Transition]) -> list[list[int]]:
        """
        Conflict groups: enabled transitions that share a decision point (directly or through other transitions).
        """
        parent = list(range(len(items)))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        first: dict[str, int] = {}
        for i, t in enumerate(items):
            for dp in self._t2dps.get(_name(t), ()):
                if dp in first:
                    parent[find(i)] = find(first[dp])
                else:
                    first[dp] = i
        groups: dict[int, list[int]] = {}
        for i in range(len(items)):
            groups.setdefault(find(i), []).append(i)
        return sorted(groups.values(), key=lambda g: g[0])

    def _group_probs(self, case: Case, st: _CaseState, items: list[Transition], group: list[int], ctx: dict) -> list[float]:
        """
        For every decision point, the branch probabilities restricted to the enabled branches and renormalized. 
        A transition that belongs to several decision points gets the product (its guard is a conjunction).
        """
        w = [1.0] * len(group)
        for dp in {dp for i in group for dp in self._t2dps.get(_name(items[i]), ())}:
            members = [k for k, i in enumerate(group) if dp in self._t2dps.get(_name(items[i]), ())]
            pos = self._dps[dp]["pos"]
            for vec in (self._dp_vector(dp, case, st, ctx), self._dps[dp]["prior"]): # tree first, static as fallback
                sel = [vec[pos[_name(items[group[k]])]] for k in members]
                if sum(sel) > 0:
                    break
            else:
                sel = [1.0] * len(members)
            for k, x in zip(members, _normalize(sel)):
                w[k] *= x
        return _normalize(w)

    def _pick_group(self, items: list[Transition], groups: list[list[int]]) -> list[int]:
        if len(groups) == 1 or self.concurrency == "first":
            return groups[0]
        if self.concurrency == "silent_first":
            for g in groups:
                if len(g) == 1 and _label(items[g[0]]) is None and not self._t2dps.get(_name(items[g[0]])):
                    return g
        return self.rng.choice(groups)

    def branch_probabilities(self, case: Case, enabled: list[Transition], current_time: float) -> dict[str, float]:
        """branch_probabilities
        Probability of each enabled transition within its conflict group. It does not change the state of the model.
        -------
        Params:
            - case (Case): Case.
            - enabled (list[Transition]): Enabled transitions.
            - current_time (float): Simulation time.
        -------
        Return:
            - dict[str, float]: Transition name -> probability.
        """
        st, items, ctx, out = self._state(case, current_time), sorted(enabled, key=_name), {}, {}
        for g in self._groups(items):
            for i, p in zip(g, self._group_probs(case, st, items, g, ctx)):
                out[_name(items[i])] = p
        return out

    # Contract
    def choose_transition(self, case: Case, enabled: list[Transition], current_time: float) -> Transition:
        """choose_transition
        Selects the transition to trigger. Independent transitions (different conflict groups) are ordered by the
        concurrency policy; inside a group the transition is sampled with the probabilities of the tree (advanced) or
        the static ones (basic) of its decision points, restricted to the enabled transitions.
        -------
        Params:
            - case (Case): Case that advances.
            - enabled (list[Transition]): Currently enabled transitions (not empty).
            - current_time (float): Simulation time.
        -------
        Return:
            - Transition: The transition to trigger (one of enabled).
        """
        if not enabled:
            raise ValueError("choose_transition: there are no enabled transitions")
        st = self._state(case, current_time)
        items = sorted(enabled, key=_name)
        if len(items) == 1:
            chosen = items[0]
        else:
            group = self._pick_group(items, self._groups(items))
            if len(group) == 1:
                chosen = items[group[0]]
            else:
                p = self._group_probs(case, st, items, group, {})
                chosen = items[self.rng.choices(group, weights=p)[0]]
        if self.track_choices:
            self.observe_firing(case, chosen, current_time)
        return chosen

    def sample_attributes(self, case: Case, activity: str, current_time: float) -> dict[str, Any]:
        """sample_attributes
        Samples the event attributes of an execution of an activity from the distributions learned from the log
        (in either mode, when attributes_json is given; {} otherwise), keeps them as the last known values of the case (features of
        the trees) and, if update_case_attributes, writes them in case.attributes.
        -------
        Params:
            - case (Case): Case that executes the activity.
            - activity (str): Activity label.
            - current_time (float): Simulation time.
        -------
        Return:
            - dict[str, Any]: Sampled attributes.
        """
        out = self.attributes.sample(activity, self.rng) if self.attributes else {}
        if out:
            self._state(case, current_time).last_val.update(out)
            attrs = getattr(case, "attributes", None)
            if self.update_case_attributes and isinstance(attrs, dict):
                attrs.update(out)
        return out
