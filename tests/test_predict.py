"""Regression tests for lazy loading of inference artifacts."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import api
import predict


class TestArtifactLoading(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model_path = Path(directory.name) / "model.joblib"
        self.imputer_path = Path(directory.name) / "imputer.joblib"
        self.model_path.touch()
        self.imputer_path.touch()
        cache = patch.multiple(
            predict,
            MODEL_PATH=self.model_path,
            IMPUTER_PATH=self.imputer_path,
            _model=None,
            _imputer=None,
        )
        cache.start()
        self.addCleanup(cache.stop)
        self.model = Mock()
        self.imputer = Mock()

    def test_failed_imputer_load_can_retry(self):
        with patch.object(
            predict.joblib,
            "load",
            side_effect=[self.model, OSError("temporary read error"),
                         self.model, self.imputer],
        ) as load:
            with self.assertRaises(OSError):
                predict.get_model()
            self.assertIsNone(predict._model)
            self.assertIsNone(predict._imputer)

            self.assertIs(predict.get_model(), self.model)
            self.assertIs(predict._imputer, self.imputer)

            self.model.predict.return_value = [500_000]
            self.assertEqual(predict.predict_price(40.7, -74.0, 2, 2, 1000), 500_000)
            self.imputer.transform.assert_called_once()
            self.model.predict.assert_called_once_with(self.imputer.transform.return_value)
            self.assertEqual(load.call_args_list, [
                call(self.model_path), call(self.imputer_path),
                call(self.model_path), call(self.imputer_path),
            ])

    def test_health_remains_unready_until_both_artifacts_load(self):
        with patch.object(
            predict.joblib,
            "load",
            side_effect=[self.model, FileNotFoundError("imputer unavailable"),
                         self.model, FileNotFoundError("imputer unavailable"),
                         self.model, self.imputer],
        ) as load:
            self.assertFalse(api.health().model_loaded)
            self.assertFalse(api.health().model_loaded)
            self.assertTrue(api.health().model_loaded)
            self.assertTrue(api.health().model_loaded)
            self.assertEqual(load.call_count, 6)


if __name__ == "__main__":
    unittest.main()
