"""Integrity checks for the packaged LPBF data and trained artifacts."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from prep import COLS, PHYS, ROOT, load  # noqa: E402
from train_final import dataset_metadata, load_or_train  # noqa: E402
from upload_validation import UPLOAD_COLUMNS, UploadValidationError, validate_measured_frame  # noqa: E402


class DatasetIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load()

    def test_raw_and_processed_datasets_match(self):
        raw = pd.read_table(ROOT / "data" / "raw_DAT.txt", header=None).dropna(axis=1, how="all")
        self.assertEqual(raw.shape, (112, len(COLS)))
        cached = pd.read_csv(ROOT / "data" / "lpbf_316L_clean.csv")
        self.assertEqual(list(cached.columns), list(self.data.columns))
        pd.testing.assert_frame_equal(
            cached,
            self.data,
            check_dtype=False,
            check_exact=False,
            rtol=1e-9,
            atol=1e-10,
        )

    def test_units_targets_and_derived_features_are_consistent(self):
        d = self.data
        self.assertTrue(d[COLS].notna().all().all())
        self.assertTrue((d[["P_W", "v_mm_s", "t_mm", "h_mm", "powder_um"]] > 0).all().all())
        self.assertTrue(d.RD_pct.between(0, 100).all())
        np.testing.assert_allclose(d.porosity_pct, 100 - d.RD_pct, rtol=0, atol=1e-12)
        np.testing.assert_allclose(d.E_vol, d.P_W / (d.v_mm_s * d.h_mm * d.t_mm), rtol=1e-12)
        np.testing.assert_allclose(d.E_lin, d.P_W / d.v_mm_s, rtol=1e-12)
        self.assertEqual(d.study_block.nunique(), 15)


class TrainedArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load()
        cls.model, cls.load_status = load_or_train(cls.data)

    def test_saved_model_identifies_current_dataset(self):
        self.assertIn(self.load_status, {"loaded", "retrained"})
        self.assertEqual(self.model["metadata"], dataset_metadata(self.data))
        self.assertEqual(self.model["features"], PHYS)
        self.assertEqual(self.model["reg"].n_features_in_, len(PHYS))
        self.assertEqual(len(self.model["clfs"]), 10)
        self.assertGreater(self.model["novelty_threshold"], 0)

    def test_saved_models_return_finite_predictions(self):
        sample = self.data.iloc[:5]
        features = sample[PHYS]
        rd = self.model["reg"].predict(features)
        scores = np.mean([c.predict_proba(features)[:, 1] for c in self.model["clfs"]], axis=0)
        self.assertTrue(np.isfinite(rd).all())
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())


class PresentationUploadSampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = load()[['P_W', 'v_mm_s', 't_mm', 'h_mm', 'powder_um', 'RD_pct']].drop_duplicates()
        cls.required = ['P_W', 'v_mm_s', 't_mm', 'h_mm', 'powder_um', 'RD_pct']

    def test_demo_csvs_match_upload_schema_and_source_rows(self):
        for filename in ('demo_upload_mixed_density.csv', 'demo_upload_high_density.csv'):
            with self.subTest(filename=filename):
                sample = pd.read_csv(ROOT / 'data' / filename)
                self.assertEqual(list(sample.columns), self.required)
                self.assertGreater(len(sample), 0)
                self.assertTrue(np.isfinite(sample.to_numpy(dtype=float)).all())
                self.assertTrue((sample[['P_W', 'v_mm_s', 't_mm', 'h_mm', 'powder_um']] > 0).all().all())
                self.assertTrue(sample.RD_pct.between(0, 100).all())
                source_rows = set(map(tuple, self.source[self.required].to_numpy()))
                self.assertTrue(all(tuple(row) in source_rows for row in sample[self.required].to_numpy()))

    def test_demo_files_have_distinct_presentation_ranges(self):
        mixed = pd.read_csv(ROOT / 'data' / 'demo_upload_mixed_density.csv')
        dense = pd.read_csv(ROOT / 'data' / 'demo_upload_high_density.csv')
        self.assertLess(mixed.RD_pct.min(), 98)
        self.assertGreater(mixed.RD_pct.max(), 99)
        self.assertGreaterEqual(dense.RD_pct.min(), 98.0)

    def test_demo_files_pass_the_dashboard_upload_validator(self):
        for filename in ('demo_upload_mixed_density.csv', 'demo_upload_high_density.csv'):
            with self.subTest(filename=filename):
                validated = validate_measured_frame(pd.read_csv(ROOT / 'data' / filename))
                self.assertEqual(list(validated.columns), UPLOAD_COLUMNS)
                self.assertTrue(np.isfinite(validated.to_numpy(dtype=float)).all())

    def test_upload_validator_rejects_missing_and_empty_tables(self):
        with self.assertRaisesRegex(UploadValidationError, 'Missing required columns'):
            validate_measured_frame(pd.DataFrame({'P_W': [100]}))
        with self.assertRaisesRegex(UploadValidationError, 'no rows'):
            validate_measured_frame(pd.DataFrame(columns=UPLOAD_COLUMNS))

    def test_upload_validator_rejects_bad_numbers_and_ranges(self):
        valid_row = dict(P_W=100, v_mm_s=500, t_mm=.03, h_mm=.08, powder_um=35, RD_pct=98)
        for column, value, expected_message in (
            ('P_W', 'not-a-number', 'finite numeric'),
            ('v_mm_s', np.inf, 'finite numeric'),
            ('t_mm', 0, 'finite numeric'),
            ('RD_pct', 100.1, 'between 0 and 100'),
            ('RD_pct', -0.1, 'between 0 and 100'),
        ):
            with self.subTest(column=column, value=value):
                invalid = valid_row.copy()
                invalid[column] = value
                with self.assertRaisesRegex(UploadValidationError, expected_message):
                    validate_measured_frame(pd.DataFrame([invalid]))

    def test_upload_validator_preserves_optional_columns(self):
        row = dict(P_W=100, v_mm_s=500, t_mm=.03, h_mm=.08, powder_um=35, RD_pct=98, note='demo')
        validated = validate_measured_frame(pd.DataFrame([row]))
        self.assertEqual(validated.note.iloc[0], 'demo')


if __name__ == "__main__":
    unittest.main()
