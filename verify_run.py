#!/usr/bin/env python3
"""Independent post-run integrity checks for Phase 1A artifacts and selected sources."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from path_safety import artifact


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    reports = Path("reports")
    with (reports / "sample_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    checks = []
    for row in manifest:
        source = Path(row["source_path"])
        sample = Path(row["sample_path"])
        expected_hash = row["sha256"]
        result = Path("outputs/results") / f"{Path(row['filename']).stem}.png"
        mask_path = Path("outputs/masks") / f"{Path(row['filename']).stem}_mask.png"
        source_ok = source.is_file() and sha256_file(source) == expected_hash
        sample_ok = sample.is_file() and sha256_file(sample) == expected_hash
        with Image.open(sample) as original_image, Image.open(result) as output_image, Image.open(mask_path) as mask_image:
            original_image.load()
            output_image.load()
            mask_image.load()
            compare_mode = "RGBA" if "A" in original_image.getbands() else "RGB"
            original = np.asarray(original_image.convert(compare_mode), dtype=np.uint8)
            output = np.asarray(output_image.convert(compare_mode), dtype=np.uint8)
            mask = np.asarray(mask_image.convert("L"), dtype=np.uint8)
            size_ok = output_image.size == original_image.size
            format_ok = output_image.format == "PNG"
            outside_changed = int(np.count_nonzero(np.any(output[mask == 0] != original[mask == 0], axis=1)))
        checks.append(
            {
                "filename": row["filename"],
                "source_hash_unchanged": source_ok,
                "sample_hash_matches_source": sample_ok,
                "result_size_matches": size_ok,
                "result_is_png": format_ok,
                "outside_mask_changed_pixels": outside_changed,
            }
        )
    passed = all(
        item["source_hash_unchanged"]
        and item["sample_hash_matches_source"]
        and item["result_size_matches"]
        and item["result_is_png"]
        and item["outside_mask_changed_pixels"] == 0
        for item in checks
    )
    summary = {"passed": passed, "checked_count": len(checks), "checks": checks}
    with artifact(reports / "integrity_check.json", overwrite=True, encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"passed": passed, "checked_count": len(checks)}, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
