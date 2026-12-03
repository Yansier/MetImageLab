"""Run the frozen PP validation and format local Phase 1A.2 review material."""

import argparse
import csv
import json
import random
import shutil
import statistics
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import phase1a as core
from experiment_phase1a1 import panel_grid, sample_folder, sample_manifest
from inventory_phase1a1 import source_metadata
from path_safety import SOURCE_ROOT, WORKSPACE, artifact, check_destination, save_png, validate_run_paths

REPORTS = WORKSPACE / "reports/phase1a2"
OUTPUTS = WORKSPACE / "outputs/phase1a2"
SAMPLES = WORKSPACE / "samples/phase1a2/PP_ZH"
PP = SOURCE_ROOT / "PP_ZH"
PREVIOUS = WORKSPACE / "outputs/phase1a1"
SEED = 2026120302
MODEL_SHA256 = "7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c"
CROSS = ("9GAME", "CQ9", "JDB", "PG")
JDB_WITHHOLD = {"jdb14094.webp", "jdb14097.webp", "jdb14103.webp"}
LEGACY_ISSUES = ("ppvs10fireice", "ppvs20cbrhst", "ppvs5balidragon")
BATCHES = ("batch_01", "batch_02")


def write_json(path, obj):
    with artifact(path, encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def complexity(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").resize((222, 296), Image.Resampling.LANCZOS))
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    title_region = laplacian[round(296 * 0.55):round(296 * 0.89)]
    return float((laplacian.mean() + title_region.mean()) / 2)


def prepare():
    check_destination(REPORTS / "sample_manifest.json")
    originals = sorted(PP.glob("*.webp"), key=lambda path: path.name.casefold())
    previous = sample_manifest()["PP_ZH"]
    exclusions = {row["filename"].casefold() for row in previous}
    exclusions.update(path.name.casefold() for path in sample_folder("PP_ZH").glob("*.webp"))
    # Exclude the 72 candidates inspected when preparing the Phase 1A sample set.
    exclusions.update(originals[round(i * (len(originals) - 1) / 71)].name.casefold() for i in range(72))
    exclusions.add("pgvs10bbrttr.webp")  # Phase 1A's separate RapidOCR smoke-test image.
    eligible = [path for path in originals if path.name.casefold() not in exclusions]
    rng = random.Random(SEED)
    pool = rng.sample(eligible, 96)
    ranked = sorted(((complexity(path), path.name, path) for path in pool), key=lambda row: row[:2])
    seen_hashes = {row["sha256"] for row in previous}
    selections = {batch: [] for batch in BATCHES}
    source_before = source_metadata()
    for stratum in range(4):
        candidates = ranked[stratum * 24:(stratum + 1) * 24]
        rng.shuffle(candidates)
        picked = []
        for score, _, source in candidates:
            digest = core.sha256_file(source)
            if digest not in seen_hashes:
                seen_hashes.add(digest)
                picked.append((score, source, digest))
            if len(picked) == 10:
                break
        if len(picked) != 10:
            raise ValueError(f"Not enough distinct files in complexity stratum {stratum + 1}")
        for index, (score, source, digest) in enumerate(picked):
            batch = BATCHES[index // 5]
            target = SAMPLES / batch / source.name
            with source.open("rb") as original, artifact(target) as sample:
                shutil.copyfileobj(original, sample)
            if core.sha256_file(target) != digest:
                raise IOError(f"Copy hash mismatch: {source.name}")
            selections[batch].append({
                "filename": source.name, "sha256": digest,
                "complexity_quartile": stratum + 1, "complexity_score": round(score, 4),
            })
    write_json(REPORTS / "sample_manifest.json", {
        "seed": SEED, "algorithm": "96 uniform random candidates, then 10 random unique files per complexity quartile",
        "complexity": "Mean of full-image and title-band absolute Laplacian, measured at 222x296",
        "source_count": len(originals), "eligible_count": len(eligible),
        "excluded_names": sorted(exclusions),
        "random_pool": [{"filename": name, "complexity_score": round(score, 4)} for score, name, _ in ranked],
        "batches": selections,
    })
    write_json(REPORTS / "source_metadata_before.json", source_before)
    print(f"Selected 40 distinct files from {len(eligible)} eligible source paths", flush=True)


def run():
    manifest = read_json(REPORTS / "sample_manifest.json")
    summary = read_json(WORKSPACE / "reports/phase1a1/PP_ZH/run_summary.json")
    settings = {
        key: value for key, value in summary["arguments"].items()
        if key not in {"input", "output", "report_dir", "overwrite"}
    }
    model_path = WORKSPACE / settings["model"]
    if core.sha256_file(model_path) != MODEL_SHA256:
        raise ValueError("LaMa weight hash does not match the validated model")
    if set(manifest["batches"]) != set(BATCHES):
        raise ValueError("Expected exactly two validation batches")
    paths = {}
    for batch in BATCHES:
        input_path, out, reports = validate_run_paths(SAMPLES / batch, OUTPUTS / "PP_ZH" / batch, REPORTS / batch)
        inputs = core.list_inputs(input_path)
        expected = {row["filename"]: row["sha256"] for row in manifest["batches"][batch]}
        if len(inputs) != 20 or {path.name for path in inputs} != set(expected):
            raise ValueError(f"{batch} does not match the approved twenty-file manifest")
        if len({path.stem.casefold() for path in inputs}) != len(inputs):
            raise ValueError(f"{batch} has a filename stem collision")
        for path in inputs:
            if core.sha256_file(path) != expected[path.name]:
                raise ValueError(f"Unexpected sample content: {path}")
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Output for first-pass validation exists: {out}")
        check_destination(reports / "results.csv")
        check_destination(reports / "run_summary.json")
        paths[batch] = inputs, out, reports

    args = core.build_parser().parse_args([])
    for key, value in settings.items():
        setattr(args, key, value)
    args.model = model_path
    args.overwrite = False
    write_json(REPORTS / "frozen_settings.json", {
        "copied_from": "reports/phase1a1/PP_ZH/run_summary.json",
        "arguments": settings, "overwrite": args.overwrite,
        "sha256_core": core.sha256_file(WORKSPACE / "phase1a.py"), "sha256_model": MODEL_SHA256,
    })
    started = time.perf_counter()
    ocr = core.RapidOCR()
    ocr_load = time.perf_counter() - started
    lama = core.LamaRunner(args.model, args.device)
    write_json(REPORTS / "environment.json", {
        "python": core.sys.version, "python_executable": core.sys.executable, "torch": core.torch.__version__,
        "cuda": core.torch.version.cuda, "device": str(lama.device),
        "gpu": core.torch.cuda.get_device_name(0) if core.torch.cuda.is_available() else None,
        "ocr_load_seconds": ocr_load, "lama_load_seconds": lama.load_seconds,
        "execution": "One process, two serial batches of 20; shared OCR and LaMa instances",
    })
    failures = 0
    process = core.psutil.Process()
    for batch, (inputs, out, reports) in paths.items():
        output_paths = core.prepare_output_directories(out)
        records = []
        start = time.perf_counter()
        cpu_at_start = sum(process.cpu_times()[:2])
        for index, path in enumerate(inputs):
            record, _ = core.process_one(path, output_paths, ocr, lama, args, index)
            records.append(record)
            print(f"{batch} {index + 1:02d}/20 {record.filename} {record.status} "
                  f"({record.review_flags or record.model}) {record.total_seconds:.2f}s", flush=True)
        wall = time.perf_counter() - start
        cpu_seconds = sum(process.cpu_times()[:2]) - cpu_at_start
        peak_vram = [row.gpu_peak_memory_mb for row in records if isinstance(row.gpu_peak_memory_mb, (int, float))]
        core.write_csv(records, reports / "results.csv")
        failures += sum(row.status in {"failed", "failed_validation"} for row in records)
        write_json(reports / "run_summary.json", {
            "input_count": len(inputs), "status_counts": Counter(row.status for row in records),
            "model_counts": Counter(row.model for row in records),
            "wall_seconds": wall, "mean_seconds": statistics.mean(row.total_seconds for row in records),
            "median_seconds": statistics.median(row.total_seconds for row in records),
            "process_cpu_seconds": cpu_seconds,
            "max_sampled_rss_mib": max(row.process_rss_mb for row in records),
            "max_torch_allocated_vram_mib": max(peak_vram, default=None),
        })
    return int(bool(failures))


def panels_for(original, root):
    stem = original.stem
    return [
        ("Original", original), ("Mask", root / "masks" / f"{stem}_mask.png"),
        ("Result", root / "results" / f"{stem}.png"),
    ]


def review_sheet(rows, path, *, note=None):
    # Two sample columns. Each sample has three native-size image panels.
    header_h, sample_h, label_h, gap = 29, 20, 19, 14
    with Image.open(rows[0][1][0][1]) as image:
        width, height = image.size
    row_h = sample_h + label_h + height + gap
    sheet_w = 6 * width + 3 * gap
    canvas = Image.new("RGB", (sheet_w, header_h + ((len(rows) + 1) // 2) * row_h), "#f4f4f4")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 7), note or path.stem, fill="#111111")
    for index, (name, panels) in enumerate(rows):
        x = gap + index % 2 * (3 * width + gap)
        y = header_h + index // 2 * row_h
        draw.text((x, y), name, fill="#111111")
        for col, (label, source) in enumerate(panels):
            left = x + col * width
            draw.text((left + 3, y + sample_h), label, fill="#333333")
            if source is None:
                canvas.paste("black", (left, y + sample_h + label_h, left + width, y + sample_h + label_h + height))
                continue
            with Image.open(source) as image:
                if image.size != (width, height):
                    raise ValueError(f"Unexpected display size: {source}")
                canvas.paste(image.convert("RGB"), (left, y + sample_h + label_h))
    save_png(canvas, path)


def visuals():
    for batch in BATCHES:
        rows = [
            (item["filename"], panels_for(SAMPLES / batch / item["filename"], OUTPUTS / "PP_ZH" / batch))
            for item in read_csv(REPORTS / batch / "results.csv")
        ]
        by_size = {}
        for row in rows:
            with Image.open(row[1][0][1]) as image:
                by_size.setdefault(image.size, []).append(row)
        for (width, height), group in by_size.items():
            for offset in range(0, len(group), 4):
                path = OUTPUTS / f"PP_ZH/review/{batch}_{width}x{height}_{offset // 4 + 1:02d}.png"
                review_sheet(group[offset:offset + 4], path)
    for group in CROSS:
        rows = [
            (entry["filename"], panels_for(sample_folder(group) / entry["filename"], PREVIOUS / group))
            for entry in sample_manifest()[group]
        ]
        if group == "JDB":
            review_sheet(rows, OUTPUTS / "cross/JDB_phase1a1_evidence.png",
                         note="JDB | Historical Phase 1A.1 diagnostic results only; tags were affected")
            rows = [
                (name, [panels[0], ("Mask withheld", None), ("Result: original retained", panels[0][1])])
                if name in JDB_WITHHOLD else (name, panels)
                for name, panels in rows
            ]
        review_sheet(rows, OUTPUTS / f"cross/{group}_contact_sheet.png")
    for stem in LEGACY_ISSUES:
        panel_grid([
            ("Original", sample_folder("PP_ZH") / f"{stem}.webp"),
            ("Phase 1A Mask", WORKSPACE / f"outputs/masks/{stem}_mask.png"),
            ("Phase 1A Result", WORKSPACE / f"outputs/results/{stem}.png"),
            ("Phase 1A.1 Mask", PREVIOUS / f"PP_ZH/masks/{stem}_mask.png"),
            ("Phase 1A.1 Result", PREVIOUS / f"PP_ZH/results/{stem}.png"),
        ], OUTPUTS / f"PP_ZH/legacy/{stem}_new_vs_old.png", 5)


def verify():
    results = {}
    checks = []
    for batch, entries in read_json(REPORTS / "sample_manifest.json")["batches"].items():
        results[batch] = {row["filename"]: row for row in read_csv(REPORTS / batch / "results.csv")}
        for entry in entries:
            name = entry["filename"]
            stem = Path(name).stem
            sample = SAMPLES / batch / name
            root = OUTPUTS / "PP_ZH" / batch
            row = results[batch][name]
            check = {
                "batch": batch, **entry,
                "source_hash_matches": core.sha256_file(PP / name) == entry["sha256"],
                "sample_hash_matches": core.sha256_file(sample) == entry["sha256"],
                "record_hash_matches": row["sha256"] == entry["sha256"],
                "process_status": row["status"],
            }
            try:
                original = core.read_image_preserving_mode(sample)
                mode = "RGBA" if core.has_alpha(original) else "RGB"
                reference = np.asarray(original.convert(mode))
                mask = np.asarray(core.read_image_preserving_mode(root / "masks" / f"{stem}_mask.png"))
                protected = np.asarray(core.read_image_preserving_mode(root / "protected" / f"{stem}_protected.png"))
                with Image.open(root / "results" / f"{stem}.png") as image:
                    image.load()
                    check.update(size_matches=image.size == original.size, png=image.format == "PNG")
                    pixels = np.asarray(image.convert(mode))
                changed = np.any(pixels != reference, axis=2)
                check.update(
                    binary_mask=set(np.unique(mask)) <= {0, 255},
                    binary_protected=set(np.unique(protected)) <= {0, 255},
                    outside_changed=int(np.count_nonzero(changed & (mask == 0))),
                    protected_changed=int(np.count_nonzero(changed & (protected != 0))),
                    mask_protection_overlap=int(np.count_nonzero(mask & protected)),
                    alpha_changed=int(np.count_nonzero(pixels[:, :, 3] != reference[:, :, 3])) if mode == "RGBA" else 0,
                )
                check["passed"] = all(check[key] for key in (
                    "size_matches", "png", "binary_mask", "binary_protected", "source_hash_matches",
                    "sample_hash_matches", "record_hash_matches",
                )) and not any(check[key] for key in (
                    "outside_changed", "protected_changed", "mask_protection_overlap", "alpha_changed",
                )) and row["status"] not in {"failed", "failed_validation"}
            except (OSError, ValueError) as exc:
                check.update(passed=False, verification_error=str(exc))
            checks.append(check)
    before = read_json(REPORTS / "source_metadata_before.json")
    unchanged = before == [list(entry) for entry in source_metadata()]
    passed = unchanged and len(checks) == 40 and all(check["passed"] for check in checks)
    write_json(REPORTS / "integrity_check.json", {
        "passed": passed, "checked_count": len(checks), "source_entry_count": len(before),
        "source_metadata_unchanged": unchanged, "checks": checks,
    })
    print(f"Integrity: {sum(check['passed'] for check in checks)}/40; source metadata unchanged: {unchanged}")
    return int(not passed)


def failure_visuals():
    review = read_csv(REPORTS / "visual_review.csv")
    for row in review:
        if row["status"] != "needs_refinement":
            continue
        batch, name = row["batch"], row["filename"]
        original = SAMPLES / batch / name
        panel_grid(panels_for(original, OUTPUTS / "PP_ZH" / batch),
                   OUTPUTS / f"PP_ZH/failures/{batch}/{original.stem}_failure.png", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"prepare": prepare, "run": run, "visuals": visuals, "verify": verify, "failure-visuals": failure_visuals}
    parser.add_argument("command", choices=commands)
    raise SystemExit(commands[parser.parse_args().command]())
