"""resource_availabilities.py

This is the implementation of section 1.6 Resource availability Task.

AUTHOR: Milena Fernanda Rivera Hernández
OBJECTIVE: Build a model that simulates resource availabilities.
VERSION DATE: 19/12/2026
"""
#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Imports
from __future__ import annotations
import random
import zlib
from collections.abc import Iterable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal, TypeAlias
import pandas as pd
from src.simulator.interfaces import Resource, ResourceAvailability

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_

CalendarMode: TypeAlias = Literal["basic", "advanced"] # Depending on what we chose to use, ends being an hyperparameter for final simulator evaluation :)
TimeInterval: TypeAlias = tuple[time, time]
SecInterval: TypeAlias = tuple[int, int] # (start, end) in seconds since midnight, end may be 86400 (24:00:00)


class CalendarResourceAvailability(ResourceAvailability):
    """
    Manages the working schedules for resources in the simulation.
    Determines when a resource is on shift and when they will be available next.
    """

    def __init__(self, calendar: pd.DataFrame | str | Path | dict[str, Any], mode: CalendarMode = "basic", *,
                 seed: int = 0, start_date: date | None = None, always_available: Iterable[str] = (),
                 min_rest_hours: float | None = 11.0) -> None:
        """
        Initializes the resource availability manager by loading and normalizing the
        discovered calendar into an internal fast-lookup schedule for the selected mode.
        -------
        Params:
            - calendar (pd.DataFrame | str | Path | dict[str, Any]): Discovered resource calendar (DataFrame or CSV file path). In "advanced" mode it is the stage 2 pool (columns resource, day_class, record_id, weight, start, end).
            - mode (Literal["basic", "advanced"]): Schema mode used to parse the calendar. Defaults to "basic".
            - seed (int): Seed of the per (resource, date) draws in "advanced" mode. Defaults to 0.
            - start_date (date | None): First date of the simulation in "advanced" mode. The calendar of each resource is generated forward from it, so passing it makes the calendar independent of the order of the queries. If None, the first date queried for each resource is used. Defaults to None.
            - always_available (Iterable[str]): Resources that are available 24/7 in "advanced" mode (e.g. automated resources, which are not in the pool). Defaults to ().
            - min_rest_hours (float | None): Minimum rest between two working days when drawing the advanced calendar (ATW: 11 h). None disables the filter. Defaults to 11.0.
        -------
        Return:
            - None: Initializes the internal schedule structures in place.
        """
        self.mode: CalendarMode = mode
        self._schedules: dict[str, dict[int, list[TimeInterval]]] = {}
        self._always_available: set[str] = set()

        # Advanced mode state
        self._seed = int(seed)
        self._start_date = start_date
        self._min_rest_h = min_rest_hours
        self._adv_always: set[str] = {str(r) for r in always_available}
        self._pool: dict[str, dict[str, list[tuple[str, float, list[SecInterval]]]]] = {}
        self._pool_scheme: str = "dow"
        self._adv_days: dict[str, dict[date, list[SecInterval]]] = {}
        self._adv_anchor: dict[str, date] = {}
        self._adv_next: dict[str, date] = {}
        self._adv_last_end: dict[str, datetime] = {}

        if mode == "basic":
            self._load_basic_calendar(calendar)
        elif mode == "advanced":
            self._load_advanced_calendar(calendar)
        else:
            raise ValueError(f"Unsupported calendar mode: '{mode}'. Expected 'basic' or 'advanced'.")

    @staticmethod
    def _extract_resource_id(resource: Resource) -> str:
        """
        Extracts the canonical string identifier from a Resource instance, handling
        both plain string aliases and object/dataclass representations.
        -------
        Params:
            - resource (Resource): Resource identifier or resource object from the simulation engine.
        -------
        Return:
            - str: String identifier used as lookup key in the availability schedules.
        """
        if isinstance(resource, str):
            return resource
        if hasattr(resource, "id"):
            return str(resource.id)
        if hasattr(resource, "name"):
            return str(resource.name)
        return str(resource)

    @staticmethod
    def _parse_time_str(t_str: str) -> time:
        """
        Parses a 24-hour time string in 'HH:MM:SS' or 'HH:MM' format into a datetime.time
        object, mapping '24:00:00' to the end-of-day boundary '23:59:59'.
        -------
        Params:
            - t_str (str): Formatted time string representing a shift boundary.
        -------
        Return:
            - datetime.time: Parsed naive time object.
        """
        t_str = t_str.strip()
        if t_str == "24:00:00":
            return time(23, 59, 59)
        parts = [int(p) for p in t_str.split(":")]
        if len(parts) == 2:
            return time(parts[0], parts[1], 0)
        return time(parts[0], parts[1], parts[2])

    @staticmethod
    def _combine_tz(d: datetime, t: time) -> datetime:
        """
        Combines the calendar date of a reference datetime with a target time object
        while preserving the original timezone information.
        -------
        Params:
            - d (datetime): Reference datetime providing the date and timezone (tzinfo).
            - t (datetime.time): Target time of day to attach to the date.
        -------
        Return:
            - datetime: Combined datetime object with the same tzinfo as the input datetime.
        """
        return datetime.combine(d.date(), t, tzinfo=d.tzinfo)

    def _get_resource_schedule(self, res_id: str) -> dict[int, list[TimeInterval]]:
        """
        Retrieves the normalized weekly shift intervals for a given resource ID,
        raising a KeyError if the resource is not registered in the calendar.
        -------
        Params:
            - res_id (str): Canonical string identifier of the resource.
        -------
        Return:
            - dict[int, list[tuple[datetime.time, datetime.time]]]: Mapping from weekday index (0=Mon to 6=Sun) to sorted (start, end) shift intervals.
        """
        if res_id not in self._schedules:
            raise KeyError(f"Resource '{res_id}' not found in the availability calendar.")
        return self._schedules[res_id]

    
    # Calendar Loaders

    def _load_basic_calendar(self, calendar: pd.DataFrame | str | Path | dict[str, Any]) -> None:
        """
        Parses a 'basic' weekly availability calendar (one continuous shift per weekday)
        from a DataFrame or CSV path and populates the internal schedule dictionary.
        -------
        Params:
            - calendar (pd.DataFrame | str | Path | dict[str, Any]): Long-format calendar table or CSV file path containing 'Resource', 'Weekday_Num', 'Available', 'Start_Time', and 'End_Time'.
        -------
        Return:
            - None: Populates self._schedules and self._always_available in place.
        """
        if isinstance(calendar, (str, Path)):
            df = pd.read_csv(calendar)
        elif isinstance(calendar, pd.DataFrame):
            df = calendar.copy()
        else:
            raise TypeError("In 'basic' mode, calendar must be a pandas DataFrame or a CSV file path.")

        required_cols = {"Resource", "Weekday_Num", "Available", "Start_Time", "End_Time"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Basic calendar is missing required columns: {missing}")

        for resource, group in df.groupby("Resource"):
            res_id = str(resource)
            week_map: dict[int, list[TimeInterval]] = {wd: [] for wd in range(7)}

            is_system_type = ("Resource_Type" in group.columns and (group["Resource_Type"] == "System").all())
            all_days_full = (len(group) == 7 and group["Available"].all() and (group["Start_Time"].astype(str) == "00:00:00").all() and (group["End_Time"].astype(str).isin(["23:59:59", "24:00:00"])).all())

            if is_system_type or all_days_full:
                self._always_available.add(res_id)
                for wd in range(7):
                    week_map[wd] = [(time(0, 0, 0), time(23, 59, 59))]
                self._schedules[res_id] = week_map
                continue

            for _, row in group.iterrows():
                if not bool(row["Available"]):
                    continue
                wd = int(row["Weekday_Num"])
                start_t = self._parse_time_str(str(row["Start_Time"]))
                end_t = self._parse_time_str(str(row["End_Time"]))
                if start_t < end_t:
                    week_map[wd].append((start_t, end_t))

            for wd in range(7):
                week_map[wd].sort(key=lambda iv: iv[0])

            self._schedules[res_id] = week_map

    def _load_advanced_calendar(self, calendar: pd.DataFrame | str | Path | dict[str, Any]) -> None:
        """
        Parses the 'advanced' calendar: the stage 2 pools (cluster medoids weighted by cluster size, or all training
        days with weight 1 when direct sampling is used, as in the final configuration). Each (resource, day_class)
        pool holds the candidate days with their weight. The calendar of a concrete date is not stored: it is drawn 
        lazily and cached by _advanced_day.
        -------
        Params:
            - calendar (pd.DataFrame | str | Path | dict[str, Any]): Pool table or CSV path with columns 'resource', 'day_class', 'record_id', 'weight', 'start' and 'end'. An unavailable day is one row with empty start/end. Intervals may end at '24:00:00'.
        -------
        Return:
            - None: Populates self._pool, self._pool_scheme and self._adv_always in place.
        """
        if isinstance(calendar, (str, Path)):
            df = pd.read_csv(calendar, dtype={"resource": str, "day_class": str, "record_id": str, "start": str, "end": str})
        elif isinstance(calendar, pd.DataFrame):
            df = calendar.copy()
        else:
            raise TypeError("In 'advanced' mode, calendar must be a pandas DataFrame or a CSV file path.")

        required_cols = {"resource", "day_class", "record_id", "weight", "start", "end"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Advanced calendar is missing required columns: {missing}")

        for col in ("resource", "day_class", "record_id"):
            df[col] = df[col].astype(str)
        labels = set(df["day_class"].unique())
        if labels <= {"weekday", "weekend"}:
            self._pool_scheme = "weekday_weekend"
        elif labels <= {str(i) for i in range(7)}:
            self._pool_scheme = "dow"
        else:
            raise ValueError(f"Unsupported day_class values in the advanced calendar: {sorted(labels)}")

        for (res, cls, rid), g in df.groupby(["resource", "day_class", "record_id"], sort=False):
            intervals: list[SecInterval] = []
            for a, b in zip(g["start"], g["end"]):
                if pd.isna(a) or pd.isna(b):
                    continue
                s_sec, e_sec = self._to_seconds(str(a)), self._to_seconds(str(b))
                if e_sec > s_sec:
                    intervals.append((s_sec, e_sec))
            intervals.sort()
            self._pool.setdefault(res, {}).setdefault(cls, []).append((rid, float(g["weight"].iloc[0]), intervals))

        self._always_available |= self._adv_always

    @staticmethod
    def _to_seconds(t_str: str) -> int:
        """
        Parses 'HH:MM:SS' or 'HH:MM' into seconds since midnight. Unlike _parse_time_str it keeps '24:00:00' as 86400
        so a shift that ends at midnight is not shortened by one second.
        -------
        Params:
            - t_str (str): Formatted time string representing an interval boundary.
        -------
        Return:
            - int: Seconds since midnight (0 to 86400).
        """
        parts = [int(p) for p in t_str.strip().split(":")]
        while len(parts) < 3:
            parts.append(0)
        return parts[0] * 3600 + parts[1] * 60 + parts[2]

    def _advanced_class(self, d: date) -> str:
        """
        Date class of a calendar date under the classification mechanism the pool was built with.
        -------
        Params:
            - d (date): Calendar date.
        -------
        Return:
            - str: '0'..'6' (Monday to Sunday) or 'weekday' / 'weekend'.
        """
        if self._pool_scheme == "dow":
            return str(d.weekday())
        return "weekday" if d.weekday() < 5 else "weekend"

    def _advanced_check(self, res_id: str) -> None:
        """
        Raises if a resource cannot be queried in advanced mode: unknown resources raise KeyError (as in basic mode)
        and resources whose pools have no available interval at all raise ValueError.
        -------
        Params:
            - res_id (str): Canonical string identifier of the resource.
        -------
        Return:
            - None: Only raises on invalid resources.
        """
        if res_id not in self._pool:
            raise KeyError(f"Resource '{res_id}' not found in the availability calendar.")
        if not any(iv for recs in self._pool[res_id].values() for _, _, iv in recs):
            raise ValueError(f"Resource '{res_id}' has no active shifts in the calendar.")

    def _advanced_draw(self, res_id: str, d: date, prev_end: datetime | None) -> list[SecInterval]:
        """
        Draws the working intervals of a resource on a date: one medoid of the pool of the date class, with probability
        proportional to its weight. The draw is seeded with (seed, resource, date), so it does not depend on the
        order of the queries. Candidates leaving less than min_rest_hours after prev_end are filtered out first (a day
        starting at 00:00 right after one ending at 24:00 is a continuation of the same shift). If the filter would
        remove every candidate it is ignored.
        -------
        Params:
            - res_id (str): Canonical string identifier of the resource.
            - d (date): Calendar date to draw.
            - prev_end (datetime | None): End (naive wall clock) of the last working interval before d, or None.
        -------
        Return:
            - list[tuple[int, int]]: Sorted (start, end) intervals in seconds since midnight. Empty list = unavailable day.
        """
        cands = self._pool[res_id].get(self._advanced_class(d))
        if not cands:
            return []
        weights = [c[1] for c in cands]
        if prev_end is not None and self._min_rest_h:
            midnight = datetime.combine(d, time(0, 0, 0))
            ok = []
            for _, _, iv in cands:
                if not iv:
                    ok.append(True)
                    continue
                first = midnight + timedelta(seconds=iv[0][0])
                ok.append(first == prev_end or (first - prev_end).total_seconds() / 3600 >= self._min_rest_h)
            if any(ok):
                weights = [w if o else 0.0 for w, o in zip(weights, ok)]
        rng = random.Random(zlib.crc32(f"{self._seed}|{res_id}|{d.isoformat()}".encode()))
        return cands[rng.choices(range(len(cands)), weights=weights, k=1)[0]][2]

    def _advanced_day(self, res_id: str, d: date) -> list[SecInterval]:
        """
        Returns (and caches) the working intervals of a resource on a date. Days are generated sequentially from the
        anchor date (start_date, or the first date queried for the resource) so the rest filter can look at the previous
        working day. Dates before the anchor are drawn independently, without rest filter.
        -------
        Params:
            - res_id (str): Canonical string identifier of the resource.
            - d (date): Calendar date to query.
        -------
        Return:
            - list[tuple[int, int]]: Sorted (start, end) intervals in seconds since midnight. Empty list = unavailable day.
        """
        cache = self._adv_days.setdefault(res_id, {})
        if d in cache:
            return cache[d]
        anchor = self._adv_anchor.setdefault(res_id, self._start_date or d)
        if d < anchor:
            cache[d] = self._advanced_draw(res_id, d, None)
            return cache[d]
        cur = self._adv_next.get(res_id, anchor)
        while cur <= d:
            iv = self._advanced_draw(res_id, cur, self._adv_last_end.get(res_id))
            cache[cur] = iv
            if iv:
                self._adv_last_end[res_id] = datetime.combine(cur, time(0, 0, 0)) + timedelta(seconds=iv[-1][1])
            cur += timedelta(days=1)
        self._adv_next[res_id] = cur
        return cache[d]

    @staticmethod
    def _at(d: date, seconds: int, tz: Any) -> datetime:
        """
        Builds the timestamp of a given second of a calendar date, keeping the timezone of the query.
        -------
        Params:
            - d (date): Calendar date.
            - seconds (int): Seconds since midnight of d (86400 gives the next midnight).
            - tz (tzinfo | None): Timezone of the queried timestamp.
        -------
        Return:
            - datetime: Timestamp d 00:00 + seconds.
        """
        return datetime.combine(d, time(0, 0, 0), tzinfo=tz) + timedelta(seconds=seconds)

    def _advanced_is_available(self, res_id: str, timestamp: datetime) -> bool:
        """
        Determines whether a resource is available at the exact given timestamp in advanced mode (see is_available).
        -------
        Params:
            - res_id (str): Identifier of the resource to query.
            - timestamp (datetime): Timestamp at which availability is checked.
        -------
        Return:
            - bool: True if the resource is always available or timestamp falls inside one of its available intervals of that day (start inclusive, end exclusive), False otherwise.
        """
        if res_id in self._always_available:
            return True
        self._advanced_check(res_id)
        sec = timestamp.hour * 3600 + timestamp.minute * 60 + timestamp.second + timestamp.microsecond / 1e6
        return any(s <= sec < e for s, e in self._advanced_day(res_id, timestamp.date()))

    def _advanced_next_available(self, res_id: str, timestamp: datetime, lookahead_days: int = 60) -> datetime:
        """
        Finds the earliest moment at or after the given timestamp at which the resource is available in advanced mode (see next_available_time).
        -------
        Params:
            - res_id (str): Identifier of the resource to query.
            - timestamp (datetime): Timestamp from which the search starts.
            - lookahead_days (int): Maximum number of days after the day of timestamp that are searched. Defaults to 60.
        -------
        Return:
            - datetime: timestamp itself if the resource is already available (or always available), otherwise the start of its next available interval, in the timezone of timestamp.
        -------
        Raises:
            - RuntimeError: If the resource has no available interval within lookahead_days.
        """
        if res_id in self._always_available:
            return timestamp
        self._advanced_check(res_id)
        day0 = timestamp.date()
        for off in range(lookahead_days + 1):
            d = day0 + timedelta(days=off)
            for s, e in self._advanced_day(res_id, d):
                start, end = self._at(d, s, timestamp.tzinfo), self._at(d, e, timestamp.tzinfo)
                if off == 0:
                    if start <= timestamp < end:
                        return timestamp
                    if timestamp < start:
                        return start
                else:
                    return start
        raise RuntimeError(f"Could not resolve next available time for resource '{res_id}' within {lookahead_days} days.")

    def _advanced_shift_end(self, res_id: str, timestamp: datetime, max_days: int = 14) -> datetime | None:
        """
        Finds the end of the shift that contains the given timestamp in advanced mode (see shift_end_after).
        A shift that reaches midnight and continues at 00:00 of the next day is followed across days, up to max_days days.
        -------
        Params:
            - res_id (str): Identifier of the resource to query.
            - timestamp (datetime): Timestamp that must fall inside one of the resource's available intervals.
            - max_days (int): Maximum number of consecutive days followed when the shift continues across midnight. Defaults to 14.
        -------
        Return:
            - datetime | None: End of the shift, in the timezone of timestamp. None if the resource is always available (no shift end) or is not on shift at timestamp.
        """        
        if res_id in self._always_available:
            return None
        self._advanced_check(res_id)
        d = timestamp.date()
        sec = timestamp.hour * 3600 + timestamp.minute * 60 + timestamp.second + timestamp.microsecond / 1e6
        end_sec = next((e for s, e in self._advanced_day(res_id, d) if s <= sec < e), None)
        if end_sec is None:
            return None
        for _ in range(max_days):
            if end_sec < 86400:
                break
            nxt = self._advanced_day(res_id, d + timedelta(days=1))
            if not nxt or nxt[0][0] != 0:
                break
            d, end_sec = d + timedelta(days=1), nxt[0][1]
        return self._at(d, end_sec, timestamp.tzinfo)


    # ResourceAvailability Protocol Implementation

    def is_available(self, resource: Resource, timestamp: datetime) -> bool:
        """
        Determines whether a resource is actively on shift at the exact given timestamp.
        -------
        Params:
            - resource (Resource): Resource identifier or object to query.
            - timestamp (datetime): Simulation timestamp at which availability is checked.
        -------
        Return:
            - bool: True if the resource is on shift at timestamp, False otherwise.
        """
        res_id = self._extract_resource_id(resource)
        if self.mode == "advanced":
            return self._advanced_is_available(res_id, timestamp)
        schedule = self._get_resource_schedule(res_id)
        if res_id in self._always_available:
            return True

        intervals = schedule.get(timestamp.weekday(), [])
        current_time = timestamp.timetz().replace(tzinfo=None)

        return any(start_t <= current_time < end_t for start_t, end_t in intervals)

    def next_available_time(self, resource: Resource, timestamp: datetime) -> datetime:
        """
        Finds the earliest timestamp greater than or equal to the given timestamp at which
        the resource is on shift, searching across the weekly cycle.
        -------
        Params:
            - resource (Resource): Resource identifier or object to query.
            - timestamp (datetime): Reference simulation timestamp from which to search forward.
        -------
        Return:
            - datetime: Earliest timestamp >= timestamp when the resource is available on shift.
        """
        res_id = self._extract_resource_id(resource)
        if self.mode == "advanced":
            return self._advanced_next_available(res_id, timestamp)
        schedule = self._get_resource_schedule(res_id)
        if res_id in self._always_available:
            return timestamp

        if not any(schedule.values()):
            raise ValueError(f"Resource '{res_id}' has no active shifts in the calendar.")

        for day_offset in range(8):
            candidate_day = timestamp + timedelta(days=day_offset)
            intervals = schedule.get(candidate_day.weekday(), [])

            for start_t, end_t in intervals:
                shift_start = self._combine_tz(candidate_day, start_t)
                shift_end = self._combine_tz(candidate_day, end_t)

                if day_offset == 0:
                    if shift_start <= timestamp < shift_end:
                        return timestamp
                    if timestamp < shift_start:
                        return shift_start
                else:
                    return shift_start

        raise RuntimeError(f"Could not resolve next available time for resource '{res_id}'.")

    def shift_end_after(self, resource: Resource, timestamp: datetime) -> datetime | None:
        """
        Returns the end timestamp of the resource's active shift containing timestamp,
        or None if the resource operates uninterruptedly (24/7) or is currently off duty.
        -------
        Params:
            - resource (Resource): Resource identifier or object to query.
            - timestamp (datetime): Simulation timestamp within the current shift.
        -------
        Return:
            - datetime | None: End timestamp of the current shift after timestamp, or None for no interruption.
        """
        res_id = self._extract_resource_id(resource)
        if self.mode == "advanced":
            return self._advanced_shift_end(res_id, timestamp)
        schedule = self._get_resource_schedule(res_id)
        if res_id in self._always_available:
            return None

        intervals = schedule.get(timestamp.weekday(), [])
        current_time = timestamp.timetz().replace(tzinfo=None)

        for start_t, end_t in intervals:
            if start_t <= current_time < end_t:
                return self._combine_tz(timestamp, end_t)

        return None
