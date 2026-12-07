"""Chicago TNP pilot reader and data-quality validation.

IMPORTANT:
The 2,400-row pilot is for technical validation only.
It is not a representative population demand sample.

Original CSV records are never modified.
"""

from __future__ import annotations

import csv
import math

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


REQUIRED_COLUMNS = (
    "trip_id",
    "trip_start_timestamp",
    "trip_end_timestamp",
    "trip_seconds",
    "trip_miles",
    "shared_trip_authorized",
    "shared_trip_match",
    "trips_pooled",
    "pickup_community_area",
    "dropoff_community_area",
    "pickup_centroid_latitude",
    "pickup_centroid_longitude",
    "dropoff_centroid_latitude",
    "dropoff_centroid_longitude",
    "_sample_month",
)


@dataclass(frozen=True)
class HistoricalTrip:
    trip_id: str
    start_time: datetime
    end_time: datetime
    trip_seconds: float
    trip_miles: float

    shared_trip_authorized: bool | None
    shared_trip_match: bool | None
    trips_pooled: int | None

    pickup_community_area: str | None
    dropoff_community_area: str | None

    pickup_latitude: float | None
    pickup_longitude: float | None

    dropoff_latitude: float | None
    dropoff_longitude: float | None

    sample_month: str

    # Preserve original source values.
    raw_fields: tuple[tuple[str, str], ...]

    @property
    def pooling_allowed(self) -> bool:
        """Consent-based eligibility, not historical matching."""
        return self.shared_trip_authorized is True

    @property
    def pickup_coordinates_complete(self) -> bool:
        return (
            self.pickup_latitude is not None
            and self.pickup_longitude is not None
        )

    @property
    def dropoff_coordinates_complete(self) -> bool:
        return (
            self.dropoff_latitude is not None
            and self.dropoff_longitude is not None
        )

    @property
    def complete_od_coordinates(self) -> bool:
        return (
            self.pickup_coordinates_complete
            and self.dropoff_coordinates_complete
        )


def _text(row, name, required=False):
    value = (row.get(name) or "").strip()

    if required and not value:
        raise ValueError(f"{name} is missing")

    return value or None


def _timestamp(row, name):
    value = _text(row, name, required=True)

    try:
        result = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid {name}: {value}") from exc

    if result.tzinfo is not None:
        raise ValueError(f"{name} must remain timezone-naive")

    # Source timestamps are rounded to 15-minute intervals.
    if (
        result.minute % 15 != 0
        or result.second != 0
        or result.microsecond != 0
    ):
        raise ValueError(
            f"{name} violates the 15-minute source resolution"
        )

    return result


def _optional_float(row, name, required=False):
    value = _text(row, name)

    if value is None:
        if required:
            raise ValueError(f"{name} is missing")
        return None

    try:
        result = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric field {name}") from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")

    return result


def _optional_bool(row, name):
    value = _text(row, name)

    if value is None:
        return None

    value = value.lower()

    if value == "true":
        return True

    if value == "false":
        return False

    raise ValueError(f"Invalid Boolean field {name}: {value}")


def _optional_int(row, name):
    value = _optional_float(row, name)

    if value is None:
        return None

    if not value.is_integer():
        raise ValueError(f"{name} must be an integer")

    result = int(value)

    if result < 0:
        raise ValueError(f"{name} cannot be negative")

    return result


def _coordinate(row, name, minimum, maximum):
    value = _optional_float(row, name)

    if value is not None and not minimum <= value <= maximum:
        raise ValueError(f"{name} outside valid geographic range")

    return value


def _parse_trip(row):
    trip_id = _text(row, "trip_id", required=True)

    start = _timestamp(row, "trip_start_timestamp")
    end = _timestamp(row, "trip_end_timestamp")

    if end < start:
        raise ValueError("Trip end precedes trip start")

    month = _text(row, "_sample_month", required=True)

    if month != start.strftime("%Y-%m"):
        raise ValueError("Sample month disagrees with start timestamp")

    duration = _optional_float(
        row, "trip_seconds", required=True
    )

    distance = _optional_float(
        row, "trip_miles", required=True
    )

    if duration < 0 or distance < 0:
        raise ValueError("Negative historical duration or distance")

    pickup_lat = _coordinate(
        row, "pickup_centroid_latitude", -90, 90
    )
    pickup_lon = _coordinate(
        row, "pickup_centroid_longitude", -180, 180
    )

    dropoff_lat = _coordinate(
        row, "dropoff_centroid_latitude", -90, 90
    )
    dropoff_lon = _coordinate(
        row, "dropoff_centroid_longitude", -180, 180
    )

    return HistoricalTrip(
        trip_id=trip_id,
        start_time=start,
        end_time=end,
        trip_seconds=duration,
        trip_miles=distance,

        shared_trip_authorized=_optional_bool(
            row, "shared_trip_authorized"
        ),
        shared_trip_match=_optional_bool(
            row, "shared_trip_match"
        ),
        trips_pooled=_optional_int(row, "trips_pooled"),

        pickup_community_area=_text(
            row, "pickup_community_area"
        ),
        dropoff_community_area=_text(
            row, "dropoff_community_area"
        ),

        pickup_latitude=pickup_lat,
        pickup_longitude=pickup_lon,
        dropoff_latitude=dropoff_lat,
        dropoff_longitude=dropoff_lon,

        sample_month=month,

        raw_fields=tuple(
            (str(k), "" if v is None else str(v))
            for k, v in row.items()
            if k is not None
        ),
    )


def load_chicago_pilot(path: str | Path) -> list[HistoricalTrip]:
    """Load and validate pilot records without modifying source data."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    trips = []
    seen_ids = set()

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:

        reader = csv.DictReader(handle)

        if not reader.fieldnames:
            raise ValueError("CSV has no header")

        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("CSV contains duplicate column names")

        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        for line_number, row in enumerate(reader, start=2):
            try:
                trip = _parse_trip(row)

                if trip.trip_id in seen_ids:
                    raise ValueError(
                        f"Duplicate trip_id: {trip.trip_id}"
                    )

                seen_ids.add(trip.trip_id)
                trips.append(trip)

            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"{path}:{line_number}: {exc}"
                ) from exc

    if not trips:
        raise ValueError("No historical trips loaded")

    return trips


def pilot_quality_summary(trips: list[HistoricalTrip]) -> dict:
    """Summarise source coverage without inferring population demand."""

    monthly = Counter(t.sample_month for t in trips)

    cross_tab = Counter(
        (t.shared_trip_authorized, t.shared_trip_match)
        for t in trips
    )

    def flag(value):
        return "missing" if value is None else str(value).lower()

    cross_tab_output = {
        f"authorized={flag(a)},matched={flag(m)}": count
        for (a, m), count in sorted(
            cross_tab.items(),
            key=lambda item: (
                flag(item[0][0]),
                flag(item[0][1]),
            )
        )
    }

    pickup = sum(t.pickup_coordinates_complete for t in trips)
    dropoff = sum(t.dropoff_coordinates_complete for t in trips)
    complete_od = sum(t.complete_od_coordinates for t in trips)

    return {
        "record_count": len(trips),
        "unique_trip_ids": len({t.trip_id for t in trips}),
        "pickup_coordinate_pairs": pickup,
        "dropoff_coordinate_pairs": dropoff,
        "complete_od_coordinates": complete_od,
        "incomplete_od_coordinates": len(trips) - complete_od,
        "authorized_records": sum(
            t.shared_trip_authorized is True for t in trips
        ),
        "historically_matched_records": sum(
            t.shared_trip_match is True for t in trips
        ),
        "matched_without_authorization": sum(
            t.shared_trip_authorized is False
            and t.shared_trip_match is True
            for t in trips
        ),
        "monthly_counts": dict(sorted(monthly.items())),
        "authorization_match_cross_tab": cross_tab_output,
    }
