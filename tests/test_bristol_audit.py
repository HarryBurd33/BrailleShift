"""Offline checks of how Bristol timing and missing inputs are counted."""

import unittest
from unittest.mock import patch

import numpy as np

from brailleshift.data import MANIFEST, audit_input_coverage, audit_trigger_timing, load


class BristolAuditTests(unittest.TestCase):
    def test_field_trial_and_span_denominators(self):
        delays = np.array(
            [
                [10_000] * 8,  # Exactly at the cutoff.
                [9_900] * 7 + [10_100],  # One later region.
                [15_000, 15_600] + [15_100] * 6,  # All eight later.
            ]
        )
        self.assertEqual(
            audit_trigger_timing(delays),
            {
                "cutoff_us": 10_000,
                "fields": 24,
                "trials": 3,
                "fields_after_cutoff": 9,
                "trials_any_after_cutoff": 2,
                "trials_all_after_cutoff": 1,
                "span_min_us": 0.0,
                "span_median_us": 200.0,
                "span_max_us": 600.0,
            },
        )

    def test_reject_incomplete_or_malformed_timing(self):
        for invalid in (
            np.zeros((0, 8)),
            np.zeros((1, 7)),
            np.zeros(8),
            np.full((1, 8), np.nan),
            np.full((1, 8), np.inf),
        ):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                audit_trigger_timing(invalid)

    def test_depth_and_timing_include_trials_missing_duration(self):
        # Deliberately interleave regions. The two A trials have different depths.
        rows = [
            dict(
                braille_letter=letter,
                trial_index=str(trial),
                indentation_depth_mm=depth,
                robot_x_mm="0.0",
                stimulation_region_index=str(region),
                number_of_pulses="4",
                phase_amplitude_uA="4",
                phase_duration_us=duration,
                trigger_delay_us=delay,
            )
            for region in range(8)
            for letter, trial, depth, duration, delay in (
                ("Z", 0, "0.4", "", "22000"),
                ("A", 1, "0.4", "", "11000"),
                ("A", 0, "0.1", "50", "3000"),
            )
        ]
        encoded = list(MANIFEST)[1]
        with patch(
            "brailleshift.data.table",
            side_effect=lambda folder, key: iter(rows if key == encoded else ()),
        ):
            views, timing, audit, _ = load("unused")
        self.assertEqual(views["input"][1].shape, (1, 8, 4))
        self.assertEqual(timing[1].ravel().tolist(), [3000, 11000, 22000])
        self.assertEqual(audit["trigger_timing"]["trials_all_after_cutoff"], 2)
        self.assertEqual(
            audit["input_coverage"],
            {
                "robot_x_mm_values": [0.0],
                "by_depth": [
                    dict(
                        depth_mm=0.1,
                        trials=1,
                        incomplete=0,
                        cube_trials=1,
                        cube_incomplete=0,
                    ),
                    dict(
                        depth_mm=0.4,
                        trials=2,
                        incomplete=2,
                        cube_trials=1,
                        cube_incomplete=1,
                    ),
                ],
            },
        )

    def test_reject_conflicting_or_nonfinite_trial_metadata(self):
        row = dict(
            braille_letter="A",
            trial_index="0",
            indentation_depth_mm="0.1",
            robot_x_mm="0.0",
        )
        for change in (
            dict(indentation_depth_mm="0.2"),
            dict(robot_x_mm="1"),
            dict(robot_x_mm="nan"),
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "metadata"),
            ):
                audit_input_coverage([row, row | change], [("A", 0)], [True])
