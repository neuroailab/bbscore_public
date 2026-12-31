import unittest
import numpy as np
from metrics.bidirectional import BidirectionalMappingMetric


class TestBidirectionalMappingMetric(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.source = rng.random((100, 40))
        self.target = rng.random((100, 30))
        self.test_source = rng.random((50, 40))
        self.test_target = rng.random((50, 30))

    def _check_shapes(self, result, n_rows):
        for key in ("pearson", "r2"):
            self.assertIn(f"final_{key}", result)
            self.assertEqual(result[f"raw_{key}"].shape, (n_rows, 30))
            self.assertEqual(result[f"raw_{key}_ts"].shape, (n_rows, 40))

    def test_bidirectional_kfold(self):
        result = BidirectionalMappingMetric().compute(
            self.source, self.target)
        self._check_shapes(result, 10)

    def test_bidirectional_with_test_set(self):
        result = BidirectionalMappingMetric().compute(
            self.source, self.target, self.test_source, self.test_target)
        self._check_shapes(result, 1)

    def test_ceiling_only_on_model_to_brain(self):
        rho = np.full(30, 0.25)
        result = BidirectionalMappingMetric(ceiling=rho).compute(
            self.source, self.target, self.test_source, self.test_target)
        np.testing.assert_allclose(result["ceiled_r2"],
                                   result["raw_r2"] / 0.25)
        np.testing.assert_allclose(result["ceiled_pearson"],
                                   result["raw_pearson"] / (1 / 1.5))
        for key in ("pearson_ts", "r2_ts"):
            np.testing.assert_array_equal(result[f"ceiled_{key}"],
                                          result[f"raw_{key}"])


if __name__ == '__main__':
    unittest.main()
