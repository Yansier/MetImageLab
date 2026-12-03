"""Run the bounded Phase 1A.1 sample, comparison, and independent integrity checks."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import phase1a as core
from inventory_phase1a1 import OUTPUTS, REPORTS, sheet
from path_safety import SOURCE_ROOT, WORKSPACE, artifact, save_png

SAMPLES = WORKSPACE / "samples"
FOCUS = {
    "ppvs10fireice.webp", "ppvs20cbrhst.webp", "ppvs25dwarves_new.webp",
    "ppvs40sh.webp", "ppvs5balidragon.webp",
}
DEVELOPMENT = {
    "9GAME": ("pt180101.webp", "pt190214.webp", "pt220402.webp"),
    "CQ9": ("cq9137.webp", "cq9161.webp", "cq9188.webp"),
    "JDB": ("jdb14033.webp", "jdb14097.webp", "jdb14103.webp"),
    "PG": ("pg117.webp", "pg1655268.webp", "pg61.webp"),
}
# Measured on the layout previews, before opening the four holdouts.
CROSS_LAYOUTS = {
    "9GAME": (0.29, 0.0),
    "CQ9": (0.27, 0.12),
    "JDB": (0.35, 0.0),
    "PG": (0.30, 0.0),
}


def sample_manifest():
    return json.loads((REPORTS / "samples.json").read_text(encoding="utf-8"))


def sample_folder(group):
    return SAMPLES if group == "PP_ZH" else SAMPLES / "phase1a1" / group


def prepare():
    inventory = json.loads((REPORTS / "inventory.json").read_text(encoding="utf-8"))["groups"]
    with (WORKSPACE / "reports/sample_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        baseline = list(csv.DictReader(handle))
    groups = {
        "PP_ZH": [{key: row[key] for key in ("filename", "sha256")} | {"role": "regression"} for row in baseline]
    }
    for group, development in DEVELOPMENT.items():
        source = SOURCE_ROOT / group
        unseen = sorted(
            p.name for p in source.glob("*.webp") if p.name not in inventory[group]["preview_files"]
        )
        holdout = unseen[len(unseen) // 2]
        groups[group] = []
        for index, name in enumerate((*development, holdout)):
            original = source / name
            sample = sample_folder(group) / name
            digest = core.sha256_file(original)
            with original.open("rb") as src, artifact(sample) as dst:
                shutil.copyfileobj(src, dst)
            if digest != core.sha256_file(sample):
                raise IOError(f"Copy hash mismatch: {original}")
            groups[group].append({
                "filename": name, "sha256": digest, "role": "holdout" if index == 3 else "development",
            })
    for group, rows in groups.items():
        sheet([sample_folder(group) / row["filename"] for row in rows], OUTPUTS / group / "originals.png")
    with artifact(REPORTS / "samples.json", encoding="utf-8") as handle:
        json.dump(groups, handle, indent=2)


def run_group(group, extra, *, diagnostic=None, ocr=None, lama=None, selected=None):
    out = OUTPUTS / group
    reports = REPORTS / group
    if diagnostic:
        out = out / "diagnostics" / diagnostic
        reports = reports / "diagnostics" / diagnostic
    args = core.build_parser().parse_args([
        "--input", str(sample_folder(group)), "--output", str(out), "--report-dir", str(reports), *extra,
    ])
    return core.run(args, ocr=ocr, lama=lama, selected_names=selected)


def diagnose():
    ocr = core.RapidOCR()
    lama = core.LamaRunner(WORKSPACE / "models/big-lama.pt", "auto")
    trials = (
        ("light", 1, "lama"), ("light", 2, "lama"), ("light", 3, "lama"),
        ("light", 1, "opencv"), ("light", 2, "opencv"), ("light", 3, "opencv"),
        ("light", 1, "ns"), ("light", 2, "ns"), ("light", 3, "ns"),
        ("contrast", 2, "lama"),
    )
    failures = []
    for mode, radius, engine in trials:
        name = f"{mode}_d{radius}_{engine}"
        print(f"[diagnostic] {name}", flush=True)
        failed = run_group("PP_ZH", [
            "--mask-mode", mode, "--dilation", str(radius), "--engine", engine, "--skip-residual-check",
        ], diagnostic=name, ocr=ocr, lama=lama if engine == "lama" else None, selected=FOCUS)
        if failed:
            failures.append(name)
    for filename in sorted(FOCUS):
        stem = Path(filename).stem
        panels = [("Original", SAMPLES / filename), ("Old result", WORKSPACE / "outputs/results" / f"{stem}.png")]
        for mode, radius, engine in trials:
            name = f"{mode}_d{radius}_{engine}"
            path = OUTPUTS / "PP_ZH/diagnostics" / name / "results" / f"{stem}.png"
            if path.is_file():
                panels.append((name, path))
        panel_grid(panels, OUTPUTS / "PP_ZH/diagnostics" / f"{stem}_candidates.png", 4)
    return int(bool(failures))


def cross():
    ocr_at = core.time.perf_counter()
    ocr = core.RapidOCR()
    ocr_load = core.time.perf_counter() - ocr_at
    lama = core.LamaRunner(WORKSPACE / "models/big-lama.pt", "auto")
    failures = [
        run_group(group, [
            "--mask-mode", "light", "--dilation", "2", "--engine", "hybrid",
            "--target-bottom-fraction", str(band), "--target-side-margin", str(margin),
        ], ocr=ocr, lama=lama)
        for group, (band, margin) in CROSS_LAYOUTS.items()
    ]
    with artifact(REPORTS / "cross_model_load.json", encoding="utf-8") as handle:
        json.dump({"ocr_load_seconds": ocr_load, "lama_load_seconds": lama.load_seconds}, handle, indent=2)
    return int(any(failures))


def gradient_trial():
    return run_group("PP_ZH", ["--mask-mode", "light", "--dilation", "2", "--engine", "hybrid"],
                     diagnostic="light_d2_hybrid", selected=FOCUS)


def panel_grid(panels, path, columns):
    with Image.open(panels[0][1]) as first:
        width, height = first.size
    label_height = 24
    rows = (len(panels) + columns - 1) // columns
    canvas = Image.new("RGB", (width * columns, (height + label_height) * rows), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, source) in enumerate(panels):
        x, y = (index % columns) * width, (index // columns) * (height + label_height)
        with Image.open(source) as image:
            if image.size != (width, height):
                raise ValueError(f"Panel size mismatch: {source}")
            canvas.paste(image.convert("RGB"), (x, y + label_height))
        draw.text((x + 4, y + 4), label, fill="black")
    save_png(canvas, path)


def compare():
    paths = []
    for row in sample_manifest()["PP_ZH"]:
        name = row["filename"]
        stem = Path(name).stem
        path = OUTPUTS / f"PP_ZH/regression/{stem}_new_vs_old.png"
        panel_grid([
            ("Original", SAMPLES / name),
            ("Old Mask", WORKSPACE / f"outputs/masks/{stem}_mask.png"),
            ("Old Result", WORKSPACE / f"outputs/results/{stem}.png"),
            ("New Mask", OUTPUTS / f"PP_ZH/masks/{stem}_mask.png"),
            ("New Result", OUTPUTS / f"PP_ZH/results/{stem}.png"),
        ], path, 5)
        paths.append((stem, path))
    core.save_contact_sheet(paths, OUTPUTS / "PP_ZH/regression/contact_sheet.png", columns=1)


def verify():
    checks = []
    for group, rows in sample_manifest().items():
        for entry in rows:
            name = entry["filename"]
            stem = Path(name).stem
            sample = sample_folder(group) / name
            run_root = OUTPUTS / group
            original = core.read_image_preserving_mode(sample)
            result_path = run_root / "results" / f"{stem}.png"
            mask = np.asarray(core.read_image_preserving_mode(run_root / "masks" / f"{stem}_mask.png"))
            protected = np.asarray(core.read_image_preserving_mode(run_root / "protected" / f"{stem}_protected.png"))
            mode = "RGBA" if core.has_alpha(original) else "RGB"
            with Image.open(result_path) as result:
                result.load()
                size_ok, png = result.size == original.size, result.format == "PNG"
                pixels = np.asarray(result.convert(mode))
            source = SOURCE_ROOT / group / name
            reference = np.asarray(original.convert(mode))
            different = np.any(pixels != reference, axis=2)
            checks.append({
                "group": group, **entry,
                "source_hash_matches": core.sha256_file(source) == entry["sha256"],
                "sample_hash_matches": core.sha256_file(sample) == entry["sha256"],
                "size_matches": size_ok, "png": png, "mask_binary": set(np.unique(mask)) <= {0, 255},
                "outside_changed": int(np.count_nonzero(different & (mask == 0))),
                "protected_changed": int(np.count_nonzero(different & (protected != 0))),
                "mask_protection_overlap": int(np.count_nonzero(mask & protected)),
                "alpha_changed": int(np.count_nonzero(pixels[:, :, 3] != reference[:, :, 3])) if mode == "RGBA" else 0,
            })
    passed = all(
        all(row[key] for key in ("source_hash_matches", "sample_hash_matches", "size_matches", "png", "mask_binary"))
        and not any(row[key] for key in ("outside_changed", "protected_changed", "mask_protection_overlap", "alpha_changed"))
        for row in checks
    )
    summary = {"passed": passed, "count": len(checks), "checks": checks}
    with artifact(REPORTS / "integrity_check.json", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"checked={len(checks)} passed={passed}", flush=True)
    return int(not passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {
        "prepare": prepare, "diagnose": diagnose, "gradient-trial": gradient_trial,
        "cross": cross, "compare": compare, "verify": verify,
    }
    parser.add_argument("command", choices=commands)
    raise SystemExit(commands[parser.parse_args().command]())
