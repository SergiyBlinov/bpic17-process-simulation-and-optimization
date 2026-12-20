# How to use 1.6 Resource Availabilities module?

## resource_availabilities.py

`CalendarResourceAvailability` implements the `ResourceAvailability` interface (1.6). Given a resource and a timestamp, it answers whether the resource is on shift and when it will be available next.

Requires `pandas` and `src.simulator.interfaces` (from the simulator repo).

### **Usage Examples**

In basic mode, system resources are detected from the Resource_Type column of the calendar, so the always_available argument is not needed.

```python
from datetime import date, datetime
from resource_availabilities import CalendarResourceAvailability

avail = CalendarResourceAvailability("calendars/resource_availability_advanced_stage2_with_eval_direct_final.csv",
                                     mode="advanced",
                                     start_date=date(2017, 2, 1), # This should be first simulated date (always pass it!)
                                     always_available=["User_1"], # Automated resources, not in the pool
                                     seed=0)

t = datetime(2017, 2, 6, 9, 30)
# For certain resource, in this example it is with User_10
avail.is_available("User_10", t) # bool: on shift at t?
avail.next_available_time("User_10", t) # earliest datetime >= t on shift
avail.shift_end_after("User_10", t) # end of the current shift (None if 24/7 or off duty)
```

**NOTE:** A resource can be a string id or an object with `.id` / `.name`.

### **Modes**

| Mode | Input | Behaviour |
|---|---|---|
| `"basic"` | Weekly calendar (DataFrame or CSV) with columns `Resource`, `Weekday_Num`, `Available`, `Start_Time`, `End_Time` (optional `Resource_Type`; `System` = 24/7) | Same shifts every week |
| `"advanced"` | Stage 2 pool (DataFrame or CSV) with columns `resource`, `day_class`, `record_id`, `weight`, `start`, `end` | Each date draws one observed day of its weekday class, with probability proportional to `weight`; the draw is deterministic given `seed`, resource and date. An empty `start`/`end` means an unavailable day |

**As a quick REMINDER:** The advanced pool is produced by Stage 2 of the availability notebook (`resource_availabilities_segments_final.ipynb`).

### **Advanced-mode options**

| Parameter | Default | Purpose |
|---|---|---|
| `start_date` | `None` | First simulated date. Makes the calendar independent of the order of queries (a warning is issued if omitted) |
| `always_available` | `()` | Resources available 24/7 (e.g. `User_1`). Resources neither here nor in the pool raise `KeyError` |
| `min_rest_hours` | `11.0` | Minimum rest between working days (ATW); `None` disables it |
| `seed` | `0` | Seed of the daily draws |
| `tz` | `None` | Timezone of the calendar (`"Europe/Amsterdam"`). Set it only if the simulator passes timezone-aware timestamps in another zone, e.g. UTC; naive timestamps are always treated as local |
| `lookahead_days` | `366` | Days searched by `next_available_time` before raising `RuntimeError` |

## **Some checks:**

- At load time the class warns about resources with an empty pool and about resources that may have no shift within `lookahead_days`.

- `avail.shift_gap_risk()` returns, per resource, the probability of having no shift in the lookahead window. Use it to find resources to exclude or treat separately.