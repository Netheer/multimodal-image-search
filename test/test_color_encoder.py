import unittest

import numpy as np
from PIL import Image, ImageCms

from color.color_encoder import (COLOR_DIMENSION, color_embedding, color_candidates, load_codebook,
                           rerank_color, srgb_to_lab, wasserstein_distance)


class ColorEmbeddingTests(unittest.TestCase):
    def vector(self, color, size=(128, 128)):
        return color_embedding(Image.new('RGB', size, color))

    def test_normalized_and_reproducible(self):
        red = self.vector((255, 0, 0))
        self.assertEqual(red.shape, (COLOR_DIMENSION,))
        self.assertAlmostEqual(float(np.dot(red, red)), 1.0, places=6)
        np.testing.assert_array_equal(red, self.vector((255, 0, 0), (600, 300)))
        self.assertLess(float(np.dot(red, self.vector((0, 0, 255)))), 0.1)

    def test_close_red_colors(self):
        near_red = self.vector((255, 0, 5))
        red = self.vector((255, 5, 0))
        self.assertGreater(float(np.dot(red, near_red)), 0.98)

    def test_lab_reference_colors(self):
        lab = srgb_to_lab(np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0]], dtype=np.uint8))
        np.testing.assert_allclose(lab, [[0, 0, 0], [100, 0, 0], [53.24, 80.09, 67.20]], atol=0.03)

    def test_transport(self):

        x = np.zeros(COLOR_DIMENSION, np.float32)
        y = x.copy()
        x[0] = 1.0
        y[0], y[1] = np.sqrt(0.75), np.sqrt(0.25)
        cost = float(load_codebook()['cost'][0, 1])
        self.assertAlmostEqual(wasserstein_distance(x, x), 0.0, places=6)
        self.assertAlmostEqual(wasserstein_distance(x, y), 0.25 * cost, places=3)
        self.assertAlmostEqual(wasserstein_distance(y, x), wasserstein_distance(x, y), places=5)
        matrix = np.stack((y, x, self.vector((0, 255, 0))))
        candidates, scores = color_candidates(x, matrix, count=2, block_rows=1)
        self.assertEqual(int(candidates[0]), 1)
        ids, distances, similarities = rerank_color(x, matrix, candidates)
        self.assertEqual(int(ids[0]), 1)
        self.assertEqual(float(distances[0]), 0.0)
        self.assertEqual(float(similarities[0]), 1.0)

    def test_black_white_alpha(self):
        white = self.vector((255, 255, 255))
        black = self.vector((0, 0, 0))
        self.assertEqual(float(np.dot(white, black)), 0.0)
        transparent = color_embedding(Image.new('RGBA', (32, 32), (0, 0, 255, 0)))
        np.testing.assert_array_equal(white, transparent)

    def test_icc(self):
        image = Image.new('RGB', (32, 32), (55, 100, 140))
        expected = color_embedding(image)
        image.info['icc_profile'] = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        np.testing.assert_array_equal(expected, color_embedding(image))
        image.info['icc_profile'] = b'not an ICC profile'
        np.testing.assert_array_equal(expected, color_embedding(image))


if __name__ == '__main__':
    unittest.main()
