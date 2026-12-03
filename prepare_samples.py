#!/usr/bin/env python3
"""Select a deterministic, complexity-stratified Phase 1A sample set."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from path_safety import artifact, check_destination, save_png, validate_run_paths
from phase1a import sha256_file


def complexity(path: Path) -> tuple[float, int, int, str]:
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        mode = image.mode
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    return float(np.mean(np.abs(laplacian))), width, height, mode


def choose_stratified(candidates: list[dict[str, object]], count: int) -> list[dict[str, object]]:
    ordered = sorted(candidates, key=lambda item: (float(item["complexity"]), str(item["name"])))
    if count >= len(ordered):
        return ordered
    indices = [round(i * (len(ordered) - 1) / max(1, count - 1)) for i in range(count)]
    return [ordered[index] for index in indices]


def contact_sheet(selected: list[dict[str, object]], destination: Path) -> None:
    columns, thumb_w, thumb_h, label_h = 6, 222, 296, 36
    rows = (len(selected) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * thumb_w, rows * (thumb_h + label_h)), "#202020")
    draw = ImageDraw.Draw(canvas)
    for index, item in enumerate(selected):
        with Image.open(Path(str(item["destination"]))) as image:
            panel = image.convert("RGB")
        panel.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        col, row = index % columns, index // columns
        base_x, base_y = col * thumb_w, row * (thumb_h + label_h)
        canvas.paste(panel, (base_x + (thumb_w - panel.width) // 2, base_y + label_h))
        draw.text((base_x + 4, base_y + 5), str(item["name"])[:25], fill="white", font=ImageFont.load_default())
        draw.text((base_x + 4, base_y + 19), f"complexity={float(item['complexity']):.1f}", fill="#b8e6ff")
    save_png(canvas, destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=Path("samples"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--count", type=int, default=18)
    parser.add_argument("--candidate-count", type=int, default=72)
    args = parser.parse_args()
    if not (1 <= args.count <= 20):
        raise ValueError("Sample count must be between 1 and 20")
    source, destination, reports = validate_run_paths(args.source, args.destination, args.report_dir)
    for name in ("sample_manifest.csv", "sample_contact_sheet.png"):
        check_destination(reports / name)
    all_files = sorted(source.glob("*.webp"), key=lambda path: path.name.lower())
    if len(all_files) < args.count:
        raise ValueError(f"Only {len(all_files)} WebP files found")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Destination is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    candidate_count = min(max(args.candidate_count, args.count), len(all_files))
    indices = sorted({round(i * (len(all_files) - 1) / max(1, candidate_count - 1)) for i in range(candidate_count)})
    candidates: list[dict[str, object]] = []
    for index in indices:
        path = all_files[index]
        score, width, height, mode = complexity(path)
        candidates.append(
            {"source": path, "name": path.name, "complexity": score, "width": width, "height": height, "mode": mode}
        )
    selected = choose_stratified(candidates, args.count)
    manifest_rows = []
    for item in selected:
        source_path = Path(str(item["source"]))
        destination_path = destination / source_path.name
        source_hash = sha256_file(source_path)
        with source_path.open("rb") as source_file, artifact(destination_path) as sample_file:
            shutil.copyfileobj(source_file, sample_file)
        copied_hash = sha256_file(destination_path)
        if copied_hash != source_hash:
            raise IOError(f"Copy verification failed: {source_path.name}")
        item["destination"] = destination_path
        manifest_rows.append(
            {
                "filename": source_path.name,
                "source_path": str(source_path),
                "sample_path": str(destination_path),
                "sha256": source_hash,
                "width": item["width"],
                "height": item["height"],
                "mode": item["mode"],
                "complexity_score": round(float(item["complexity"]), 4),
                "selection_note": "complexity-stratified automatic selection; expected title generally in lower area",
            }
        )
    with artifact(reports / "sample_manifest.csv", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    contact_sheet(selected, reports / "sample_contact_sheet.png")
    print(f"Copied and hash-verified {len(selected)} samples from {len(candidates)} inspected candidates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
