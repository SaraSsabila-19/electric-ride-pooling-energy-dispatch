import csv
import tempfile
import unittest

from pathlib import Path

from fleets.demand import (
    REQUIRED_COLUMNS,
    load_chicago_pilot,
    pilot_quality_summary,
)


def make_row(**changes):
    row = {
        "trip_id": "trip-001",
        "trip_start_timestamp": "2023-01-01T08:00:00.000",
        "trip_end_timestamp": "2023-01-01T08:15:00.000",
        "trip_seconds": "600",
        "trip_miles": "2.5",
        "shared_trip_authorized": "true",
        "shared_trip_match": "false",
        "trips_pooled": "1",
        "pickup_community_area": "1",
        "dropoff_community_area": "2",
        "pickup_centroid_latitude": "41.90",
        "pickup_centroid_longitude": "-87.65",
        "dropoff_centroid_latitude": "41.92",
        "dropoff_centroid_longitude": "-87.70",
        "_sample_month": "2023-01",
    }

    row.update(changes)
    return row


def write_csv(path, rows, columns=REQUIRED_COLUMNS):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


class ChicagoDemandLoaderTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "pilot.csv"

    def tearDown(self):
        self.temp.cleanup()

    def test_load_preserves_source_and_consent(self):
        write_csv(self.path, [make_row()])

        trips = load_chicago_pilot(self.path)

        self.assertEqual(len(trips), 1)
        self.assertTrue(trips[0].pooling_allowed)
        self.assertFalse(trips[0].shared_trip_match)
        self.assertTrue(trips[0].complete_od_coordinates)
        self.assertEqual(trips[0].trip_seconds, 600)
        self.assertIn(
            ("shared_trip_authorized", "true"),
            trips[0].raw_fields,
        )

    def test_incomplete_coordinates_are_retained(self):
        write_csv(
            self.path,
            [make_row(
                pickup_centroid_latitude="",
                pickup_centroid_longitude="",
            )],
        )

        trips = load_chicago_pilot(self.path)

        self.assertEqual(len(trips), 1)
        self.assertFalse(trips[0].complete_od_coordinates)

    def test_duplicate_trip_ids_rejected(self):
        write_csv(
            self.path,
            [make_row(), make_row()],
        )

        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_chicago_pilot(self.path)

    def test_missing_required_column_rejected(self):
        columns = [
            c for c in REQUIRED_COLUMNS
            if c != "trip_id"
        ]

        row = make_row()

        # Remove the missing column from both the CSV header
        # and its data row so the loader receives a valid CSV.
        row_without_missing_column = {
            key: value
            for key, value in row.items()
            if key in columns
        }

        write_csv(
            self.path,
            [row_without_missing_column],
            columns,
        )

        with self.assertRaisesRegex(ValueError, "Missing"):
            load_chicago_pilot(self.path)

    def test_non_quarter_hour_timestamp_rejected(self):
        write_csv(
            self.path,
            [make_row(
                trip_start_timestamp="2023-01-01T08:07:00.000"
            )],
        )

        with self.assertRaisesRegex(ValueError, "15-minute"):
            load_chicago_pilot(self.path)

    def test_invalid_boolean_rejected(self):
        write_csv(
            self.path,
            [make_row(shared_trip_authorized="unknown")],
        )

        with self.assertRaisesRegex(ValueError, "Boolean"):
            load_chicago_pilot(self.path)

    def test_historical_matching_is_separate_from_consent(self):
        write_csv(
            self.path,
            [make_row(
                shared_trip_authorized="false",
                shared_trip_match="true",
            )],
        )

        trip = load_chicago_pilot(self.path)[0]

        self.assertFalse(trip.pooling_allowed)
        self.assertTrue(trip.shared_trip_match)

    def test_quality_summary(self):
        write_csv(
            self.path,
            [
                make_row(),
                make_row(
                    trip_id="trip-002",
                    shared_trip_authorized="false",
                    shared_trip_match="true",
                ),
            ],
        )

        summary = pilot_quality_summary(
            load_chicago_pilot(self.path)
        )

        self.assertEqual(summary["record_count"], 2)
        self.assertEqual(summary["unique_trip_ids"], 2)
        self.assertEqual(summary["complete_od_coordinates"], 2)
        self.assertEqual(summary["matched_without_authorization"], 1)


if __name__ == "__main__":
    unittest.main()
