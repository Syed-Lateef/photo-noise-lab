"""Small, deterministic checks for the core calculations."""

import unittest
import numpy as np
import analyse as a


class TestAnalysis(unittest.TestCase):
    def test_exact_match(self):
        img = np.zeros((8, 8), np.uint8)
        self.assertTrue(np.isinf(a.psnr(img, img)))
        self.assertEqual(a.psnr(img, img + 255), 0)

    def test_constant_image(self):
        x = np.full((32, 32), 120, np.uint8)
        for result in a.restore(x, 10):
            np.testing.assert_allclose(result, x, atol=1)

    def test_zero_noise(self):
        x = np.array([[0, 255]], np.uint8)
        np.testing.assert_array_equal(a.corrupt(x, 0, np.random.default_rng(0)), x)

    def test_saved_comparison(self):
        import json

        rows = json.loads((a.OUT / "summary.json").read_text())
        self.assertGreaterEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(len(row), 4)
            self.assertTrue(np.isfinite(list(row.values())[1:]).all())


if __name__ == "__main__":
    unittest.main()
