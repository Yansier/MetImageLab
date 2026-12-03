from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import phase1a


class Phase1ATests(unittest.TestCase):
    def test_webp_png_jpg_and_unicode_paths_decode(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            rgb = np.zeros((17, 23, 3), dtype=np.uint8)
            rgb[:, :] = [21, 87, 143]
            for name in ("测试.webp", "测试.png", "测试.jpg"):
                path = root / name
                Image.fromarray(rgb, "RGB").save(path)
                loaded = phase1a.read_image_preserving_mode(path)
                self.assertEqual(loaded.size, (23, 17))

    def test_mask_is_bounded_and_binary(self) -> None:
        detections = [phase1a.Detection([[-4, -2], [12, 0], [12, 9], [0, 9]], True)]
        mask = phase1a.make_mask(10, 8, detections, dilation=2)
        self.assertEqual(mask.shape, (8, 10))
        self.assertTrue(set(np.unique(mask)).issubset({0, 255}))

    def test_foreground_mask_is_smaller_than_polygon_mask(self) -> None:
        rgb = np.zeros((20, 30, 3), dtype=np.uint8)
        rgb[8:12, 10:20] = 255
        detection = phase1a.Detection([[5, 5], [24, 5], [24, 15], [5, 15]], True)
        polygon = phase1a.make_mask(30, 20, [detection], dilation=0)
        foreground = phase1a.make_mask(30, 20, [detection], dilation=0, rgb=rgb, mask_mode="foreground")
        self.assertGreater(np.count_nonzero(foreground), 0)
        self.assertLess(np.count_nonzero(foreground), np.count_nonzero(polygon))

    def test_pixel_protection_changes_only_mask(self) -> None:
        original = np.zeros((8, 10, 3), dtype=np.uint8)
        proposed = np.full((8, 10, 3), 255, dtype=np.uint8)
        mask = np.zeros((8, 10), dtype=np.uint8)
        mask[2:4, 3:7] = 255
        result = phase1a.protect_original_pixels(original, proposed, mask)
        self.assertEqual(int(np.count_nonzero(result[mask == 0])), 0)
        self.assertTrue(np.all(result[mask > 0] == 255))

    def test_alpha_is_preserved_outside_and_inside_mask(self) -> None:
        rgb = np.zeros((5, 6, 3), dtype=np.uint8)
        alpha = np.arange(30, dtype=np.uint8).reshape(5, 6)
        original = Image.fromarray(np.dstack((rgb, alpha)), "RGBA")
        restored = phase1a.restore_mode(np.full_like(rgb, 200), original)
        self.assertTrue(np.array_equal(np.asarray(restored.getchannel("A")), alpha))

    def test_input_safety_limit(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            for index in range(21):
                (root / f"{index:02d}.jpg").touch()
            with self.assertRaisesRegex(ValueError, "at most 20"):
                phase1a.list_inputs(root)


if __name__ == "__main__":
    unittest.main()
