"""resource_availabilities.py

This is the implementation of section 1.6 Resource availability Task.

AUTHOR: Milena Fernanda Rivera Hernández
OBJECTIVE: Build a model that simulates resource availabilities.
VERSION DATE: 10/12/2026
"""
#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
# Imports
from __future__ import annotations
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal, TypeAlias
import pandas as pd
from src.simulator.interfaces import Resource, ResourceAvailability

#-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_

CalendarMode: TypeAlias = Literal["basic", "advanced"] # Depending on what we chose to use, ends being an hyperparameter for final simulator evaluation :)
TimeInterval: TypeAlias = tuple[time, time]


class CalendarResourceAvailability(ResourceAvailability):
    """
    Manages the working schedules for resources in the simulation.
    Determines when a resource is on shift and when they will be available next.
    """

    def __init__(self, calendar: pd.DataFrame | str | Path | dict[str, Any], mode: CalendarMode = "basic") -> None:
        """
        Initializes the resource availability manager by loading and normalizing the
        discovered calendar into an internal fast-lookup schedule for the selected mode.
        -------
        Params:
            - calendar (pd.DataFrame | str | Path | dict[str, Any]): Discovered resource calendar (DataFrame, CSV file path, or structured mapping depending on the mode).
            - mode (Literal["basic", "advanced"]): Schema mode used to parse the calendar. Defaults to "basic".
        -------
        Return:
            - None: Initializes the internal schedule structures in place.
        """
        self.mode: CalendarMode = mode
        self._schedules: dict[str, dict[int, list[TimeInterval]]] = {}
        self._always_available: set[str] = set()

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

    def _load_advanced_calendar(self, calendar: Any) -> None:
        """
        Placeholder loader for the 'advanced' calendar format (e.g., multi-shift days,
        explicit break splits, or date-specific overrides). Populates internal schedules
        once the advanced schema is finalized.
        -------
        Params:
            - calendar (Any): Structured calendar input following the advanced schema specification.
        -------
        Return:
            - None: Populates self._schedules and self._always_available in place.
        """
        raise NotImplementedError("The 'advanced' calendar format is not yet defined hehehe")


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
        schedule = self._get_resource_schedule(res_id)
        if res_id in self._always_available:
            return None

        intervals = schedule.get(timestamp.weekday(), [])
        current_time = timestamp.timetz().replace(tzinfo=None)

        for start_t, end_t in intervals:
            if start_t <= current_time < end_t:
                return self._combine_tz(timestamp, end_t)

        return None


