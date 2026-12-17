"""ReCell test suite. Run with:  python -m unittest discover -s tests -v"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recell import cli  # noqa: E402
from recell.data import (  # noqa: E402
    FEATURE_COLUMNS, FEATURE_RANGES, TARGET_COLUMN, generate_dataset,
    validate_battery)
from recell.grading import estimate_rul, grade_battery, safety_violations  # noqa: E402
from recell.model import train_and_evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def healthy_battery(**overrides):
    battery = {
        "chemistry": "LFP", "age_years": 6, "equivalent_full_cycles": 1400,
        "mean_temp_c": 28, "max_temp_c": 45, "avg_c_rate": 0.5,
        "depth_of_discharge": 0.7, "mean_soc": 0.55,
        "fast_charge_fraction": 0.15, "nominal_capacity_kwh": 40,
        "internal_resistance_growth_pct": 45, "dqdv_peak_shift_mv": 30,
        "charge_curve_slope_change_pct": -8,
        "self_discharge_pct_per_month": 1.2, "cell_imbalance_mv": 25,
        "swelling_flag": 0,
    }
    battery.update(overrides)
    return battery


class TestGenerator(unittest.TestCase):
    def test_deterministic_for_seed(self):
        a = generate_dataset(200, seed=123)
        b = generate_dataset(200, seed=123)
        pd.testing.assert_frame_equal(a, b)

    def test_different_seed_differs(self):
        a = generate_dataset(200, seed=1)
        b = generate_dataset(200, seed=2)
        self.assertFalse(a[TARGET_COLUMN].equals(b[TARGET_COLUMN]))

    def test_ranges_and_no_nans(self):
        df = generate_dataset(2000, seed=42)
        self.assertFalse(df.isna().any().any())
        for col, (lo, hi) in FEATURE_RANGES.items():
            self.assertGreaterEqual(df[col].min(), lo, col)
            self.assertLessEqual(df[col].max(), hi, col)
        self.assertTrue(df[TARGET_COLUMN].between(35, 98).all())
        self.assertEqual(set(df["chemistry"]), {"LFP", "NMC"})

    def test_no_target_leakage_columns(self):
        df = generate_dataset(2600, seed=42)
        # No feature may be (near-)perfectly correlated with the target,
        # and none may be an exact affine copy of it.
        for col in FEATURE_COLUMNS:
            if col == "chemistry":
                continue
            corr = abs(np.corrcoef(df[col], df[TARGET_COLUMN])[0, 1])
            self.assertLess(corr, 0.95, f"{col} looks leaky (r={corr:.3f})")
        self.assertNotIn(TARGET_COLUMN, FEATURE_COLUMNS)

    def test_harsher_use_means_lower_soh(self):
        # Physics sanity: hotter, harder-used packs should age faster.
        df = generate_dataset(4000, seed=42)
        hot = df[df["mean_temp_c"] > 35][TARGET_COLUMN].mean()
        cool = df[df["mean_temp_c"] < 23][TARGET_COLUMN].mean()
        self.assertLess(hot, cool)
        many_cycles = df[df["equivalent_full_cycles"] > 2800][TARGET_COLUMN].mean()
        few_cycles = df[df["equivalent_full_cycles"] < 700][TARGET_COLUMN].mean()
        self.assertLess(many_cycles, few_cycles)


class TestGrading(unittest.TestCase):
    def test_safety_override_beats_high_soh(self):
        result = grade_battery(healthy_battery(swelling_flag=1), soh_pct=92)
        self.assertEqual(result["grade"], "Recycle")
        self.assertTrue(result["safety_override"])

    def test_each_safety_limit_triggers(self):
        for overrides in [
                {"self_discharge_pct_per_month": 12},
                {"internal_resistance_growth_pct": 220},
                {"cell_imbalance_mv": 180}]:
            battery = healthy_battery(**overrides)
            self.assertTrue(safety_violations(battery), overrides)
            self.assertEqual(grade_battery(battery, 88)["grade"], "Recycle")

    def test_grade_boundaries(self):
        battery = healthy_battery()
        self.assertEqual(grade_battery(battery, 85)["grade"], "A")
        self.assertEqual(grade_battery(battery, 75)["grade"], "B")
        self.assertEqual(grade_battery(battery, 65)["grade"], "C")
        self.assertEqual(grade_battery(battery, 55)["grade"], "Recycle")

    def test_rul_decreases_with_soh_and_zero_at_end_of_life(self):
        self.assertGreater(estimate_rul(85, "LFP")["rul_cycles"],
                           estimate_rul(70, "LFP")["rul_cycles"])
        self.assertEqual(estimate_rul(60, "LFP")["rul_cycles"], 0)
        self.assertEqual(estimate_rul(50, "NMC")["rul_cycles"], 0)
        # LFP lasts longer than NMC at the same SOH under gentle duty.
        self.assertGreater(estimate_rul(80, "LFP")["rul_cycles"],
                           estimate_rul(80, "NMC")["rul_cycles"])

    def test_interval_crossing_boundary_flags_lab_test(self):
        battery = healthy_battery()
        crossing = grade_battery(battery, 81, soh_interval=(76, 86))
        self.assertTrue(crossing["send_for_lab_test"])
        clear = grade_battery(battery, 88, soh_interval=(85, 91))
        self.assertFalse(clear["send_for_lab_test"])


class TestValidation(unittest.TestCase):
    def test_missing_field_rejected(self):
        battery = healthy_battery()
        del battery["age_years"]
        with self.assertRaises(ValueError):
            validate_battery(battery)

    def test_out_of_range_and_bad_chemistry_rejected(self):
        with self.assertRaises(ValueError):
            validate_battery(healthy_battery(age_years=99))
        with self.assertRaises(ValueError):
            validate_battery(healthy_battery(chemistry="lead-acid"))


class TestModel(unittest.TestCase):
    """One shared training run for the model-level tests (small n for speed)."""

    @classmethod
    def setUpClass(cls):
        cls.df = generate_dataset(2600, seed=42)
        cls.model, cls.metrics = train_and_evaluate(cls.df, seed=42)

    def test_selected_model_beats_ridge_baseline(self):
        ridge = self.metrics["models"]["ridge"]["held_out_test"]
        best = self.metrics["models"][self.metrics["selected_model"]] \
            ["held_out_test"]
        self.assertLess(best["mae_pct_points"], ridge["mae_pct_points"])
        self.assertGreater(best["r2"], ridge["r2"])

    def test_interval_contains_point_estimate(self):
        sample = self.df.head(200)
        point = self.model.predict_soh(sample)
        lo, hi = self.model.predict_interval(sample)
        self.assertTrue(np.all(lo <= point))
        self.assertTrue(np.all(point <= hi))
        self.assertTrue(np.all(hi > lo))

    def test_interval_coverage_is_reasonable(self):
        coverage = self.metrics["interval"]["held_out_test_coverage"]
        self.assertGreaterEqual(coverage, 0.80)
        self.assertLessEqual(coverage, 0.98)

    def test_grade_one_returns_complete_result(self):
        result = self.model.grade_one(healthy_battery())
        for key in ["predicted_soh_pct", "soh_interval_90_pct", "grade",
                    "rul_cycles", "top_factors", "send_for_lab_test"]:
            self.assertIn(key, result)
        self.assertIn(result["grade"], ["A", "B", "C", "Recycle"])
        self.assertEqual(len(result["top_factors"]), 3)


class TestCLI(unittest.TestCase):
    def test_predict_on_sample_battery(self):
        sample = ROOT / "examples" / "battery.json"
        self.assertTrue(sample.exists())
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.pkl"
            # Train a small model via the CLI train path's internals is slow;
            # instead save one trained on a small synthetic set.
            model, _ = train_and_evaluate(generate_dataset(1200, seed=3),
                                          seed=3)
            model.save(model_path)
            rc = cli.main(["predict", "--input", str(sample),
                           "--model", str(model_path)])
            self.assertEqual(rc, 0)

    def test_sample_battery_json_is_valid(self):
        battery = json.loads((ROOT / "examples" / "battery.json").read_text())
        cleaned = validate_battery(battery)
        self.assertEqual(set(cleaned), set(FEATURE_COLUMNS))


if __name__ == "__main__":
    unittest.main()
