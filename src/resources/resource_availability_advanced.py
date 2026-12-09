"""resource_availabilities_advanced.py

This is the implementation of section 1.6 Resource availability Advanced Task.

AUTHOR: Milena Fernanda Rivera Hernández
OBJECTIVE: Build a model that simulates resource availabilities based on Niels Martin,Benoît Depaire,An Caris,and 
Dimitri Schepers. Retrieving the resource availability calendars of a process from an event log. Inf. Syst.,88, 2020. paper. 
Adapted to BPIC 2017 event log.
VERSION DATE: 8/12/2026
"""

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Imports
import random
from datetime import date, datetime, timedelta
import numpy as np
import pandas as pd

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Global Variables 

# Each resource will be able to be in one of the following states
AVAILABLE, UNAVAILABLE, UNASSIGNED = 'available', 'unavailable', 'unassigned'

# Columns the paper requires to look for (think they wont be necessary for the implementation)
COLS = ['case:concept:name', 
        'concept:name', 
        'org:resource', 
        'time:timestamp', 
        'lifecycle:transition']

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Auxiliar Functions 

def merge(intervals, tolerance=timedelta(0)):
    """merge
    Computes the union of (start, end) intervals.
    Gaps up to "tolerance" are closed.

    Intervals are sorted chronologically before merging.
    ----
    Params:
        - intervals: collection of time intervals represented as
                    (start, end) tuples.
        - tolerance: maximum time gap, expressed in seconds, allowed
                     between two consecutive intervals for them to
                     be merged. Defaults to 0.0.
    ----
    Return:
        - out: chronologically ordered list of merged, non-overlapping
                time intervals represented as (start, end) tuples.
    """
    out = []
    for start, end in sorted(intervals):
        if out and start - out[-1][1] <= tolerance:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out





def _partition(active, inactive, start, end):
    """_partition
    Divides a given time interval into disjoint and exhaustive periods
    based on the available and unavailable evidence for a resource.

    Each period is classified as AVAILABLE, UNAVAILABLE or UNASSIGNED.
    When active and inactive intervals overlap, active evidence takes
    precedence.

    ----
    Params:
        - active: list of intervals representing evidence of availability.
        - inactive: list of intervals representing evidence of unavailability.
        - start: lower temporal boundary of the partition.
        - end: upper temporal boundary of the partition.

    ----
    Return:
        - tuple of Period objects representing the complete partition
          of the specified time interval, with consecutive periods
          of the same status merged.
    """
    events = defaultdict(lambda: [0, 0])
    events[start]; events[end]
    for index, intervals in enumerate((active, inactive)):
        for a, b in intervals:
            a, b = max(a, start), min(b, end)
            if a < b:
                events[a][index] += 1
                events[b][index] -= 1
    count = [0, 0]
    points = sorted(events)
    out = []
    for a, b in zip(points, points[1:]):
        for i in range(2):
            count[i] += events[a][i]
        state = AVAILABLE if count[0] else UNAVAILABLE if count[1] else UNASSIGNED
        out.append(Period(a, b, state))
    return _coalesce(out)


#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Model

"""
We know a resource will perfom activities in the following order:

    Schedule -> Start -> Suspend -> Resume -> Complete

which correspond to the following excecution time:

    waiting--->work--->paused--->work
**** Still need to think whats up with withdraw

Therefore, processing duration can be calculated as:

    T_processing = (t_suspend - t_start) + (t_complete - t_resume)

And waiting time from schedule to star is:

    T_queue = t_start - t_schedule
"""

class Advanced_Availability:
    """This is the Fitted resource availability model.
    
    One instance holds learned and sampled calendars.

    Parameters are:
        - seconds.
        - gamma=None uses 10% of median positive segment length.
        - single_queue can be False, True, or a set of activity labels with shared queues.
        - resume_pending=False avoids assuming suspended tasks immediately request service.
        - date_classifier defaults to day of week (0=Monday).
    """
    def __init__(self, *, 
                 gamma=None, # time tolerance threshold used to determine whether two consecutive activity execution intervals of the same resource should be merged into a single active period
                 tolerance_fraction=0.10, # random value, paper suggest having domain knoledge for assigning it
                 min_unavailable=0.0,
                 single_queue=False, 
                 timezone='Europe/Amsterdam', # The event log is Dutsch 
                 seed=22,
                 workflow_only=True, 
                 resume_pending=False, 
                 date_classifier=None,
                 excluded_resources=(), 
                 distance_weight=0.5,
                 arrival_imputer: Callable | None = None):
        """Initializer of the class for resource availability."""

        if (gamma is not None and gamma < 0) or tolerance_fraction < 0 or min_unavailable < 0:
            raise ValueError('Tolerances must be nonnegative')
        
        if not 0 <= distance_weight <= 1:
            raise ValueError('distance_weight must be in [0,1]')
        
        self.gamma = gamma
        self.tolerance_fraction = tolerance_fraction
        self.min_unavailable = min_unavailable
        self.single_queue = single_queue
        self.timezone = timezone
        self.seed = seed
        self.workflow_only = workflow_only
        self.resume_pending = resume_pending
        self.date_classifier = date_classifier or date.weekday
        self.excluded_resources = set(map(str, excluded_resources))
        self.distance_weight = distance_weight
        self.arrival_imputer = arrival_imputer
        self._fitted = False
        self.calendar = {}
        self.diagnostics = Counter()

    # Internal time
    def _time(self, value):
        t = pd.Timestamp(value)
        if t.tzinfo is None:
            t = t.tz_localize(self.timezone, ambiguous=True, nonexistent='shift_forward')
        return t.tz_convert('UTC')

    def _midnight(self, day):
        return self._time(pd.Timestamp(day))

    def _date(self, seconds):
        return pd.Timestamp(seconds, unit='s', tz='UTC').tz_convert(self.timezone).date()

    # Wall clock time
    def _wall(self, seconds, day):
        """Converts a Unix timestamp into local wall-clock seconds elapsed since midnight of a specified day."""
        local = pd.Timestamp(seconds, unit='s', tz='UTC').tz_convert(self.timezone).tz_localize(None)
        return float(np.clip((local - pd.Timestamp(day)).total_seconds(), 0, DAY))

    # 1º step: Read event log
    @staticmethod
    def load_log(source):
        """load_log
        Loads the compressed BPIC 2017 XES event log and converts
        its traces and events into a pandas DataFrame.
        ----
        Params:
            - source: path to the BPIC 2017 event log (.xes.gz).

        ----
        Return:
            - DataFrame containing the case identifier, activity,
            resource, timestamp, lifecycle transition and
            activity instance identifier (when recorded).
        """

        path = Path(source)

        if not path.name.lower().endswith(".xes.gz"):
            raise ValueError("The event log must be a .xes.gz file.")

        rows = []

        with gzip.open(path, "rb") as stream:

            root = None
            for action, element in ET.iterparse(stream, events=("start", "end")):
                if root is None:
                    root = element

                # Skip XML elements until the closing tag of a trace is encountered, ensuring that all its events and attributes are fully loaded.
                if (action != "end" or element.tag.rsplit("}", 1)[-1] != "trace"):
                    continue

                # Retrieve the case identifier.
                case = next((x.get("value") for x in element if x.get("key") == "concept:name"),None)

                # Retrieve the events associated with the case.
                for event in element:
                    if event.tag.rsplit("}", 1)[-1] != "event":
                        continue

                    attrs = {x.get("key"): x.get("value")for x in event}
                    rows.append({"case:concept:name": case,
                                 "concept:name": attrs.get("concept:name"),
                                 "org:resource": attrs.get("org:resource"),
                                 "time:timestamp": attrs.get("time:timestamp"),
                                 "lifecycle:transition": attrs.get("lifecycle:transition"),
                                 "concept:instance": attrs.get("concept:instance")})
                    
                # Release the processed trace from memory.
                root.remove(element)

        return pd.DataFrame(rows, columns=COLS + ["concept:instance"])




# below this pending to check !!!!!
    def create_activity_log(self, source):
        """3.2.1: Arrival time imputed activity log creation.
        
        This method converts lifecycle events into observed active segments.

        Schedule is a queue-arrival proxy. In its absence use latest prior completion
        or case start. Suspend/abort closes a segment; resume opens another segment.
        Matching uses concept:instance when present, otherwise case/activity FIFO.
        """
        df = self.load_log(source)
        missing = set(COLS) - set(df)
        if missing:
            raise ValueError(f'Missing XES columns: {sorted(missing)}')
        if 'concept:instance' not in df:
            df['concept:instance'] = None
        df = df[COLS + ['concept:instance']].copy()
        # XES timestamps carry offsets; naive CSV timestamps are interpreted in configured zone.
        values = df['time:timestamp']
        parsed = pd.to_datetime(values, utc=True, errors='coerce', format='mixed') if int(pd.__version__.split('.')[0]) >= 2 else pd.to_datetime(values, utc=True, errors='coerce')
        # Detect naive values individually only if necessary.
        naive = ~values.astype(str).str.contains(r'(?:Z|[+-]\d\d:?\d\d)$', regex=True)
        for i in np.flatnonzero(naive.to_numpy()):
            try:
                parsed.iloc[i] = self._time(values.iloc[i])
            except (ValueError, TypeError):
                parsed.iloc[i] = pd.NaT
        df['_t'] = parsed.astype('datetime64[ns, UTC]').astype('int64') / 1e9
        good = parsed.notna() & df[COLS[0]].notna() & df[COLS[1]].notna()
        self.diagnostics['invalid_events'] = int((~good).sum())
        df = df.loc[good].sort_values([COLS[0], '_t'], kind='stable')
        if df.empty:
            raise ValueError('No valid events')
        self.observation_start = self._date(df['_t'].min())
        self.observation_end = self._date(df['_t'].max())
        output = []
        for case, group in df.groupby(COLS[0], sort=False):
            scheduled, running, paused = defaultdict(deque), defaultdict(deque), defaultdict(deque)
            first = float(group['_t'].iloc[0]); last_complete = first
            for activity, res, life, instance, t in group[[COLS[1],COLS[2],COLS[4],'concept:instance','_t']].itertuples(index=False,name=None):
                activity, life, t = str(activity), str(life).lower(), float(t)
                resource = None if pd.isna(res) else str(res)
                key = (activity, None if pd.isna(instance) else str(instance))
                is_work = not self.workflow_only or activity.startswith('W_')
                if is_work:
                    if life in ('schedule','arrival'):
                        scheduled[key].append(t)
                    elif life in ('start','resume'):
                        if life == 'resume':
                            if paused[key]:
                                ended = paused[key].popleft()
                            else:
                                self.diagnostics['unmatched_resume'] += 1
                                ended = t
                            arrival = ended if self.resume_pending else t
                        elif scheduled[key]:
                            arrival = scheduled[key].popleft()
                            self.diagnostics['scheduled_arrivals'] += 1
                        else:
                            arrival = last_complete if self.arrival_imputer is None else float(self.arrival_imputer(str(case), activity, t, last_complete))
                            self.diagnostics['imputed_arrivals'] += 1
                        if running[key]:
                            self.diagnostics['ambiguous_parallel_starts'] += 1
                        running[key].append((min(arrival,t), t, resource))
                    elif life in ('suspend','complete','ate_abort','abort','withdraw'):
                        # Prefer matching start resource, otherwise FIFO (start resource owns the work).
                        q = running[key]
                        if q:
                            idx = next((i for i, item in enumerate(q) if item[2] == resource), 0)
                            arrival, start, owner = q[idx]; del q[idx]
                            if owner is None or owner in self.excluded_resources or t <= start:
                                self.diagnostics['discarded_segments'] += 1
                            else:
                                if resource is not None and owner != resource:
                                    self.diagnostics['endpoint_resource_mismatch'] += 1
                                output.append(ActivityInstance(str(case),activity,owner,arrival,start,t))
                            if life == 'suspend':
                                paused[key].append(t)
                        elif paused[key] and life != 'suspend':
                            paused[key].popleft()
                        elif scheduled[key] and life in ('withdraw','ate_abort','abort'):
                            scheduled[key].popleft()
                        else:
                            self.diagnostics['unmatched_end'] += 1
                if life == 'complete':
                    last_complete = t
            self.diagnostics['open_segments'] += sum(map(len,running.values()))
            self.diagnostics['unused_schedules'] += sum(map(len,scheduled.values()))
        self.diagnostics['segments'] = len(output)
        if not output:
            raise ValueError('No positive-duration work segments could be reconstructed')
        return output


    def fit(self):
        """fit method to learn patterns from the event log.
        """
        pass

    @staticmethod
    def _available(record):
        """_available
        Checks availability for a specific record of a resource.
        """
        return [(p.start,p.end) for p in record if p.status == AVAILABLE]

    def _distance(self, a, b):
        """_distance
        Weighted mismatch duration and absolute difference in available duration.
        """
        a,b = self._available(a),self._available(b)
        la,lb = sum(y-x for x,y in a),sum(y-x for x,y in b)
        overlap = sum(max(0,min(y,v)-max(x,u)) for x,y in a for u,v in b)
        return (self.distance_weight*(la+lb-2*overlap)+(1-self.distance_weight)*abs(la-lb))/DAY


    def generate_calendar(self, start_date, end_date, *, seed=None):
        """generate_calendar
        Creates resource availability calendars using DIRECT SAMPLING (first method proposed in the paper).

        For each resource and target date, randomly selects a historical daily availability record belonging to the same date classification.
        Sampling is performed uniformly and with replacement.
        ----
        Params:
            - start_date: first date of the generated calendar.
            - end_date: last date of the generated calendar.
            - seed: random seed used to ensure reproducibility.
        ----
        Return:
            - self: model instance containing the generated resource
                    availability calendars.
        """
        # Verify that historical daily records have been retrieved.
        if not self._fitted:
            raise RuntimeError("Call fit() first")

        # Convert the input dates.
        start = pd.Timestamp(start_date).date()
        end = pd.Timestamp(end_date).date()

        if end < start: # To avoid breaking 
            raise ValueError("end_date precedes start_date")

        # Initialize the random number generator.
        rng = random.Random(self.seed if seed is None else seed)

        calendar = {}
        absolute = {}

        # Generate an availability calendar for each resource.
        for resource in self.resources:

            day = start
            spans = []

            while day <= end:

                # Identify the corresponding date classification.
                key = (resource, self.date_classifier(day))

                # Retrieve the candidate daily availability records.
                records = self._groups.get(key)

                if not records:
                    raise ValueError(f"No historical records for date class {key}")

                # Randomly select one daily availability record.
                record = rng.choice(records)

                # Assign the selected record to the target date.
                calendar[resource, day] = record

                # Convert available periods into absolute timestamps.
                for a, b in self._available(record):

                    x = self._time(pd.Timestamp(day) + pd.Timedelta(seconds=a)).timestamp()

                    y = self._time(pd.Timestamp(day) + pd.Timedelta(seconds=b)).timestamp()

                    if x < y:
                        spans.append((x, y))

                # Move to the following calendar date.
                day += timedelta(days=1)

            # Merge contiguous availability intervals.
            spans = _merge(spans)

            # Store absolute timestamps for the DES engine.
            absolute[resource] = (np.array([a for a, b in spans]), 
                                  np.array([b for a, b in spans]))

        # Store the results in the class instance.
        self.calendar = calendar
        self._absolute = absolute

        self.calendar_start = start
        self.calendar_end = end

        return self

    def _lookup(self, resource, timestamp):
        if not self.calendar: raise RuntimeError('Call generate_calendar() first')
        r = str(getattr(resource,'resource_id',resource)); t = self._time(timestamp).timestamp()
        if r not in self._absolute: raise KeyError(f'Unknown resource: {r}')
        if not self.calendar_start <= self._date(t) <= self.calendar_end:
            raise ValueError('Timestamp outside generated calendar horizon')
        a,b = self._absolute[r]; i = int(np.searchsorted(a,t,side='right'))-1
        return t,a,b,i

    def _return_time(self, seconds, original):
        value = pd.Timestamp(seconds,unit='s',tz='UTC')
        ts = pd.Timestamp(original)
        value = value.tz_convert(ts.tzinfo or self.timezone)
        return (value if ts.tzinfo is not None else value.tz_localize(None)).to_pydatetime()

    # Contract
    def is_available(self, resource, timestamp: datetime) -> bool:
        """Return True if the resource is on shift at timestamp."""
        t,a,b,i = self._lookup(resource,timestamp)
        return bool(i >= 0 and t < b[i])
    
    # Contract
    def next_available_time(self, resource, timestamp: datetime) -> datetime:
        """Return the earliest timestamp >= timestamp when the resource is on shift."""
        t,a,b,i = self._lookup(resource,timestamp)
        if i >= 0 and t < b[i]: return timestamp
        if i+1 >= len(a): raise LookupError('No available period remaining in generated horizon')
        return self._return_time(a[i+1],timestamp)

    # Contract
    def shift_end_after(self, resource, timestamp: datetime) -> datetime | None:
        """Return the end of the current shift after timestamp, or None for no interruption."""
        t,a,b,i = self._lookup(resource,timestamp)
        return self._return_time(b[i],timestamp) if i >= 0 and t < b[i] else None

    def to_dataframe(self, *, sampled=False, raw=False):
        """Export daily records as resource/date/start/end/status (wall-clock seconds)."""
        records = self.calendar if sampled else self.raw_daily_records if raw else self.daily_records
        return pd.DataFrame(((r,d,p.start,p.end,p.status) for (r,d),ps in records.items() for p in ps),columns=['resource','date','start_seconds','end_seconds','status'])

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Quick check if it works on BPCI 2017 data

# import pm4py
# LOG_PATH = "../data/BPI Challenge 2017.xes.gz"
# model = AdvancedAvailability().fit(pm4py.read_xes(LOG_PATH))
# model.is_available(Resource("User_2"), datetime(2017, 2, 6, 10))
