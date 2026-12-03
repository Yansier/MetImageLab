from __future__ import annotations

import csv
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import path_safety as safety
import phase1a as core


class PathSafetyTests(unittest.TestCase):
    def test_cli_source_protection_including_overwrite_and_reports(self):
        with tempfile.TemporaryDirectory(dir=safety.WORKSPACE) as tmp:
            root = Path(tmp)
            samples, source = root / "samples", root / "originals"
            samples.mkdir()
            source.mkdir()
            marker = source / "report.json"
            marker.write_bytes(b"original")
            with patch.object(safety, "SOURCE_ROOT", source):
                for option in ("--output", "--report-dir"):
                    for overwrite in ([], ["--overwrite"]):
                        output = source / "nested" if option == "--output" else root / "out"
                        report = source if option == "--report-dir" else root / "reports"
                        args = core.build_parser().parse_args([
                            "--input", str(samples), "--output", str(output),
                            "--report-dir", str(report), "--engine", "opencv", *overwrite,
                        ])
                        with self.assertRaisesRegex(ValueError, "protected"):
                            core.run(args)
                with self.assertRaises(ValueError):
                    safety.validate_run_paths(samples, samples / "outputs", root / "reports")
                with self.assertRaises(ValueError):
                    safety.validate_run_paths(samples, root / "out", root / "out/reports")
                with self.assertRaises(ValueError):
                    safety.check_destination(source / marker.name, overwrite=True)
                self.assertEqual(marker.read_bytes(), b"original")
                self.assertEqual(list(source.iterdir()), [marker])

    @unittest.skipUnless(os.name == "nt", "Windows junction and hardlink test")
    def test_windows_junction_and_hardlink_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=safety.WORKSPACE) as tmp:
            root = Path(tmp)
            source, link = root / "original", root / "alias"
            source.mkdir()
            marker = source / "cover.webp"
            marker.write_bytes(b"original")
            created = subprocess.run(
                ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(source)],
                capture_output=True, text=True, errors="replace",
            )
            self.assertEqual(created.returncode, 0, created.stdout + created.stderr)
            alias_file = root / "cover.webp"
            os.link(marker, alias_file)
            with patch.object(safety, "SOURCE_ROOT", source):
                with self.assertRaisesRegex(ValueError, "reparse"):
                    safety.check_destination(link / marker.name, overwrite=True)
                with self.assertRaisesRegex(ValueError, "unshared"):
                    safety.check_destination(alias_file, overwrite=True)
            self.assertEqual(marker.read_bytes(), b"original")

    def test_exclusive_and_explicit_artifact_writes(self):
        with tempfile.TemporaryDirectory(dir=safety.WORKSPACE) as tmp:
            path = Path(tmp) / "result.png"
            with safety.artifact(path) as handle:
                handle.write(b"first")
            with self.assertRaises(FileExistsError):
                with safety.artifact(path):
                    self.fail("Existing path must be rejected before opening")
            with safety.artifact(path, overwrite=True) as handle:
                handle.write(b"second")
            self.assertEqual(path.read_bytes(), b"second")


class RegressionTests(unittest.TestCase):
    def test_smooth_gradient_gate_rejects_texture(self):
        yy, xx = np.mgrid[:60, :80]
        smooth = np.dstack((25 + xx, 35 + yy, 50 + xx + yy)).astype(np.uint8)
        box = core.Detection([[21, 18], [48, 18], [48, 28], [21, 28]], True)
        smooth[19:27, 22:48] = 255
        protected = np.zeros((60, 80), np.uint8)
        fitted, error = core.fit_smooth_background(smooth, [box], protected)
        self.assertLess(error, 1)
        self.assertIsNotNone(fitted)
        textured = np.random.default_rng(123).integers(0, 255, smooth.shape, dtype=np.uint8)
        fitted, error = core.fit_smooth_background(textured, [box], protected)
        self.assertGreater(error, 6)
        self.assertIsNone(fitted)

    def test_clips_polygon_and_dilation_to_protected_pixels(self):
        selected = core.Detection([[2, 8], [16, 8], [16, 17], [2, 17]], True)
        non_target = core.Detection([[12, 5], [18, 5], [18, 11], [12, 11]], False)
        protected = core.protected_pixels((20, 20), [selected, non_target], 0.2)
        info = core.MaskDiagnostics()
        mask = core.make_mask(20, 20, [selected, non_target], 3, protected=protected, diagnostics=info)
        self.assertGreater(info.protection_conflicts, 0)
        self.assertGreater(np.count_nonzero(mask), 0)
        self.assertEqual(np.count_nonzero(mask & protected), 0)

    def test_records_fallback_and_conservative_mode_skips_unreliable_box(self):
        rgb = np.zeros((20, 20, 3), np.uint8)
        box = core.Detection([[5, 5], [15, 5], [15, 15], [5, 15]], True)
        for strategy in ("foreground", "light", "contrast"):
            with self.subTest(strategy=strategy):
                info = core.MaskDiagnostics()
                mask = core.make_mask(20, 20, [box], 1, rgb, strategy, diagnostics=info)
                self.assertEqual(info.fallbacks, 1)
                self.assertEqual(bool(np.any(mask)), strategy == "foreground")

    def test_l_alpha_and_palette_transparency_survive_png_roundtrip(self):
        with tempfile.TemporaryDirectory(dir=safety.WORKSPACE) as tmp:
            root = Path(tmp)
            palette = Image.new("P", (3, 2))
            palette.putpalette([65, 5, 99, 4, 100, 40] + [0] * 762)
            palette.putdata([0, 1, 1, 0, 1, 0])
            images = [
                ("la", Image.frombytes("LA", (3, 2), bytes(range(12))), {}),
                ("palette", palette, {"transparency": b"\x00\x80"}),
                ("rgb_key", Image.new("RGB", (3, 2), (12, 13, 14)), {"transparency": (12, 13, 14)}),
            ]
            for label, image, params in images:
                with self.subTest(mode=label):
                    source = root / f"{label}.png"
                    image.save(source, **params)
                    original = core.read_image_preserving_mode(source)
                    mask = np.zeros((2, 3), dtype=np.uint8)
                    mask[0, 0] = 255
                    rgb = core.image_to_rgb_array(original)
                    changed = core.protect_original_pixels(rgb, np.full_like(rgb, 230), mask)
                    restored = core.restore_mode(changed, original)
                    saved = core.save_png_checked(restored, root / f"{label}_output.png", original, mask, False)
                    self.assertEqual(saved, (3, 2, "PNG", 0, 0, 0))
                    self.assertTrue(np.array_equal(
                        np.asarray(original.convert("RGBA").getchannel("A")), np.asarray(restored.getchannel("A"))
                    ))

    def test_single_failure_and_cross_group_filename_isolation(self):
        with tempfile.TemporaryDirectory(dir=safety.WORKSPACE) as tmp:
            root = Path(tmp)
            source_a, source_b = root / "source/A", root / "source/B"
            for source in (source_a, source_b):
                source.mkdir(parents=True)
                Image.new("RGB", (24, 24), "white" if source == source_a else "red").save(source / "cover.png")
            (source_a / "bad_hash.png").touch()
            (source_a / "bad_image.png").write_bytes(b"not an image")

            def read_hash(path):
                if path.name == "bad_hash.png":
                    raise PermissionError("synthetic permission failure")
                return hash_file(path)

            def no_ocr(*_args, **_kwargs):
                return [], None

            hash_file = core.sha256_file
            for group, source in (("A", source_a), ("B", source_b)):
                args = core.build_parser().parse_args([
                    "--input", str(source), "--output", str(root / "out" / group),
                    "--report-dir", str(root / "report" / group), "--engine", "opencv",
                ])
                with patch.object(core, "sha256_file", side_effect=read_hash), patch.object(core.traceback, "format_exc", return_value="Synthetic fault"):
                    self.assertEqual(core.run(args, ocr=no_ocr), int(group == "A"))
                with (root / "report" / group / "results.csv").open(encoding="utf-8-sig") as handle:
                    rows = {row["filename"]: row for row in csv.DictReader(handle)}
                self.assertEqual(rows["cover.png"]["review_flags"], "suspected_target_miss")
                self.assertEqual(rows["cover.png"]["outside_mask_changed_pixels"], "0")
                if group == "A":
                    self.assertEqual(rows["bad_hash.png"]["status"], "failed")
                    self.assertEqual(rows["bad_image.png"]["status"], "failed")
            for group, color in (("A", (255, 255, 255)), ("B", (255, 0, 0))):
                with Image.open(root / "out" / group / "results/cover.png") as image:
                    self.assertEqual(image.getpixel((0, 0)), color)

    def test_same_stem_in_one_group_is_rejected_even_with_overwrite(self):
        with tempfile.TemporaryDirectory(dir=safety.WORKSPACE) as tmp:
            root = Path(tmp)
            source = root / "input"
            source.mkdir()
            (source / "cover.webp").touch()
            (source / "cover.png").touch()
            args = core.build_parser().parse_args([
                "--input", str(source), "--output", str(root / "out"),
                "--report-dir", str(root / "reports"), "--overwrite",
            ])
            with self.assertRaisesRegex(ValueError, "collide"):
                core.run(args)
            self.assertFalse((root / "out").exists())
