import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import path_safety as safety
import phase1a3 as english


def box(text, x, y, width, height, score=0.99):
    return english.TextBox([[x, y], [x + width, y], [x + width, y + height], [x, y + height]], text, score)


class EnglishNamingTests(unittest.TestCase):
    def test_multiline_title_order_and_normalization(self):
        boxes = [box("Ways 2", 30, 240, 80, 21), box("JONG", 64, 214, 52, 18), box("MAH", 24, 213, 36, 20)]
        self.assertEqual(english.merge_title(boxes), "MAH JONG Ways 2")
        self.assertEqual(english.normalize_name("Mahjong\nWays 2"), "MAHJONGWAYS2")
        self.assertEqual(english.normalize_name("Kraken's Gold-Rush! 1000"), "KRAKENSGOLDRUSH1000")
        self.assertEqual(english.normalize_name("麻将！"), "")

    def test_manufacturer_artwork_and_feature_have_distinct_permissions(self):
        rgb = np.full((296, 222, 3), 235, np.uint8)
        boxes = [
            box("PGSOFT", 66, 245, 90, 18), box("MAHJONG", 37, 193, 148, 24),
            box("X-HUGE", 46, 224, 128, 22), box("RANDOM ART", 11, 100, 180, 30),
        ]
        title, repair, issues = english.classify(boxes, rgb, "PG", english.PROFILE)
        self.assertEqual(title, "MAHJONG")
        self.assertEqual([b.text for b in repair], ["MAHJONG"])
        self.assertIn("feature_scope_uncertain", issues)
        self.assertEqual(boxes[0].role, "vendor_or_footer")
        self.assertEqual(boxes[3].role, "embedded_or_outside_title")
        self.assertFalse(boxes[2].naming or boxes[2].repair)

    def test_uncertain_or_absent_ocr_returns_temporary_review_name(self):
        directory = Path("outputs/phase1a3/test")
        row = {"group": "PG", "original_filename": "pg65.webp", "normalized_name": "",
               "source_sha256": "abc", "naming_reasons": []}
        english.assign_names([row], directory, ".webp")
        self.assertEqual(row["new_filename"], "jhyl_PG_UNRECOGNIZED_pg65.webp")
        self.assertEqual(row["naming_status"], "needs_review")
        self.assertIn("empty_normalized_name", row["naming_reasons"])

    def test_inner_digit_ambiguity_blocks_naming_but_not_repair(self):
        rgb = np.full((296, 222, 3), 235, np.uint8)
        for text in ("TH0R2", "888 G0LD"):
            title, repair, issues = english.classify(
                [box(text, 34, 221, 155, 27)], rgb, "CQ9", english.PROFILE
            )
            self.assertEqual(title, text)
            self.assertEqual([item.text for item in repair], [text])
            self.assertIn("ambiguous_letter_digit", issues)
            row = {"group": "CQ9", "original_filename": "cover.webp",
                   "normalized_name": english.normalize_name(title), "source_sha256": "abc",
                   "naming_reasons": issues}
            english.assign_names([row], Path("outputs"), ".webp")
            self.assertEqual(row["new_filename"], "jhyl_CQ9_UNRECOGNIZED_cover.webp")
            self.assertEqual(row["naming_status"], "needs_review")

    def test_case_insensitive_conflicts_get_stable_unique_names(self):
        with tempfile.TemporaryDirectory(dir=safety.WORKSPACE) as tmp:
            directory = Path(tmp)
            occupied = directory / "JHYL_pg_maHjOngWaYs.webp"
            occupied.write_bytes(b"existing")
            def rows(order):
                return [{"group": "PG", "original_filename": f"pg{i}.webp",
                         "normalized_name": "MAHJONGWAYS", "source_sha256": f"{i:064x}",
                         "naming_reasons": []} for i in order]
            forward, reverse = rows((64, 65)), rows((65, 64))
            for batch in (forward, reverse):
                english.assign_names(batch, directory, ".webp")
                self.assertTrue(all(row["naming_status"] == "needs_review" for row in batch))
            by_name = lambda batch: {row["original_filename"]: row["new_filename"] for row in batch}
            self.assertEqual(by_name(forward), by_name(reverse))
            self.assertEqual(forward[1]["new_filename"], "jhyl_PG_MAHJONGWAYS__pg65.webp")
            self.assertEqual(occupied.read_bytes(), b"existing")

    def test_windows_name_constraint_falls_back(self):
        row = {"group": "PG", "original_filename": "file.webp", "normalized_name": "A" * 310,
               "source_sha256": "abc", "naming_reasons": []}
        english.assign_names([row], Path("outputs"), ".png")
        self.assertEqual(row["new_filename"], "jhyl_PG_UNRECOGNIZED_file.png")
        self.assertIn("windows_filename_constraint", row["naming_reasons"])


class EnglishOutputTests(unittest.TestCase):
    def test_lossless_webp_rgba_keeps_hidden_rgb_and_alpha(self):
        with tempfile.TemporaryDirectory(dir=safety.WORKSPACE) as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(123)
            pixels = rng.integers(0, 256, (11, 15, 4), dtype=np.uint8)
            pixels[::2, :, 3] = 0
            mask = np.zeros((11, 15), np.uint8)
            mask[1:4, 5:7] = 255
            protected = np.zeros_like(mask)
            protected[9:] = 255
            altered = pixels.copy()
            altered[mask > 0, :3] = 123
            original = Image.fromarray(pixels)
            proposed = Image.fromarray(altered)
            for fmt, suffix in (("WEBP", ".webp"), ("PNG", ".png")):
                path = root / f"valid{suffix}"
                self.assertEqual(english.encode_checked(proposed, original, mask, protected, path, fmt), (0, 0, 0))
                with Image.open(path) as decoded:
                    self.assertEqual(decoded.format, fmt)
                    self.assertTrue(np.array_equal(np.asarray(decoded), altered))
                with self.assertRaises(FileExistsError):
                    english.encode_checked(proposed, original, mask, protected, path, fmt)

    def test_roundtrip_rejects_protected_or_outside_pixel_change_before_write(self):
        with tempfile.TemporaryDirectory(dir=safety.WORKSPACE) as tmp:
            path = Path(tmp) / "invalid.webp"
            original = Image.new("RGB", (16, 12), "red")
            altered = original.copy()
            altered.putpixel((2, 2), (255, 255, 255))
            mask = np.zeros((12, 16), np.uint8)
            protected = mask.copy()
            protected[2, 2] = 255
            with self.assertRaisesRegex(ValueError, "round trip mismatch"):
                english.encode_checked(altered, original, mask, protected, path, "WEBP")
            self.assertFalse(path.exists())
            mask[2, 2] = 255
            with self.assertRaisesRegex(ValueError, "intersects"):
                english.encode_checked(altered, original, mask, protected, path, "WEBP")

    def test_both_source_roots_are_protected_without_aliases(self):
        with tempfile.TemporaryDirectory(dir=safety.WORKSPACE) as tmp:
            workspace = Path(tmp)
            zh, en = workspace / "zh", workspace / "en"
            zh.mkdir()
            en.mkdir()
            with patch.object(safety, "SOURCE_ROOT", zh), patch.object(safety, "EN_SOURCE_ROOT", en):
                for folder in (zh, en):
                    for overwrite in (False, True):
                        with self.assertRaisesRegex(ValueError, "protected"):
                            safety.check_destination(folder / "future.webp", overwrite=overwrite)
                self.assertTrue(safety.check_destination(workspace / "local.webp").is_relative_to(workspace))


if __name__ == "__main__":
    unittest.main()
