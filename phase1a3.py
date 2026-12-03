"""Evaluate English OCR, conservative title removal and lossless file naming."""

import argparse
import csv
import io
import json
import random
import re
import shutil
import statistics
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import phase1a as core
from experiment_phase1a2 import MODEL_SHA256, read_csv, read_json, review_sheet, write_json
from inventory_phase1a1 import sheet
from inventory_phase1a3 import OUTPUTS, REPORTS, SEED, source_metadata
from path_safety import EN_SOURCE_ROOT, SOURCE_ROOT, WORKSPACE, artifact, save_png, validate_run_paths, writable

SAMPLES = WORKSPACE / "samples/phase1a3"
PP_GROUP = "PRAGMATICPLAY"
DIAGNOSTIC = {
    "9GAME": ("pt180101.webp", "pt180906.webp", "pt210702.webp", "pt24121001.webp"),
    "CQ9": ("cq9108.webp", "cq9182.webp", "cq9229.webp", "cq964.webp"),
    "JDB": ("jdb14016.webp", "jdb8003.webp", "jdb14097.webp", "jdb14103.webp"),
    "PG": ("pg65.webp", "pg1929177.webp", "pg1935269.webp", "pg1312883.webp"),
    PP_GROUP: ("ppvs20bl.webp", "ppvs25goldpartya.webp", "ppvswaysdogs.webp", "ppcs5triple8gold.webp"),
}
FOOTER = {
    "9GAME": "PLAYTECH", "CQ9": "CQ9GAMING", "JDB": "JDBGAMING",
    "PG": "PGSOFT", PP_GROUP: "PRAGMATICPLAY",
}
FEATURE = re.compile(r"\b(?:MEGA\s*WAYS(?:\s*\d+)?|X\s*[-–]?\s*(?:HUGE|LOCK)|BUY|JACKPOT|HOT)\b", re.I)
MODEL = WORKSPACE / "models/big-lama.pt"
NAME_LIMIT = 240
PROFILE = {
    "scale": 2, "title_start": 0.65, "footer_fraction": 0.11,
    "min_confidence": 0.78, "min_light_fraction": 0.065,
    "dilation_at_222px": 2, "shadow_down_at_222px": 0, "max_mask_ratio": 0.25,
    "repair": "hybrid", "engine": "RapidOCR 1.4.4 bundled PP-OCRv4 detector and recognizer",
}


@dataclass
class TextBox:
    polygon: list
    text: str
    confidence: float
    role: str = ""
    naming: bool = False
    repair: bool = False

    @property
    def xy(self):
        return np.asarray(self.polygon, dtype=np.float32)


def normalize_name(value):
    return re.sub("[^A-Z0-9]", "", unicodedata.normalize("NFKC", value).upper(), flags=re.ASCII)


def merge_title(boxes):
    """Group by line center, then order words left-to-right."""
    lines = []
    for box in sorted(boxes, key=lambda box: float(box.xy[:, 1].mean())):
        y = float(box.xy[:, 1].mean())
        tolerance = max(3, 0.38 * float(np.ptp(box.xy[:, 1])))
        if lines and abs(y - lines[-1][0]) <= tolerance:
            lines[-1][1].append(box)
        else:
            lines.append((y, [box]))
    return " ".join(
        box.text.strip() for _, line in lines
        for box in sorted(line, key=lambda box: float(box.xy[:, 0].min())) if box.text.strip()
    )


def read_boxes(engine, rgb, profile):
    height, width = rgb.shape[:2]
    scale = profile["scale"]
    enlarged = cv2.resize(rgb, (width * scale, height * scale), interpolation=cv2.INTER_CUBIC)
    bgr = cv2.cvtColor(enlarged, cv2.COLOR_RGB2BGR)
    data, _ = engine(bgr, use_det=True, use_cls=False, use_rec=True, text_score=0.0)
    boxes = []
    for polygon, text, score in data or []:
        normalized = core.normalize_boxes([polygon], scale, width, height)
        if normalized:
            boxes.append(TextBox(normalized[0], str(text), float(score)))
    return boxes


def classify(boxes, rgb, group, profile):
    """Use layout, pixel appearance and recognized text to set separate permissions."""
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    light = (hsv[:, :, 1] <= 96) & (hsv[:, :, 2] >= 173)
    footer_y = h * (1 - profile["footer_fraction"])
    issues = set()
    for box in boxes:
        points = box.xy
        cx, cy = points.mean(axis=0)
        h_box = float(np.ptp(points[:, 1]))
        normalized = normalize_name(box.text)
        if cy >= footer_y or (
            cy >= 0.77 * h and normalized in {FOOTER[group], "PGSOFT", "PRAGMATICPLAY"}
        ):
            box.role = "vendor_or_footer"
            continue
        if cy < profile["title_start"] * h:
            box.role = "embedded_or_outside_title"
            continue
        inside = core.polygon_pixels((h, w), core.Detection(box.polygon, True)) > 0
        light_fraction = np.count_nonzero(light & inside) / max(1, np.count_nonzero(inside))
        if not (0.15 * w <= cx <= 0.85 * w) or h_box < 0.027 * h:
            box.role = "edge_or_small_badge"
            continue
        if FEATURE.search(box.text):
            box.role = "ambiguous_feature_label"
            issues.add("feature_scope_uncertain")
            continue
        if light_fraction < profile["min_light_fraction"]:
            box.role = "ambiguous_artwork_or_colored_text"
            if h_box > 0.040 * h:
                issues.add("artwork_or_title_uncertain")
            continue
        if not normalized or not re.search("[A-Z]", normalized) and not normalized.isdigit():
            box.role = "unread_title_like_box"
            issues.add("unread_title_line")
            continue
        if re.search(r"[^\x00-\x7F]", box.text) and any("\u3400" <= c <= "\u9fff" for c in box.text):
            box.role = "ambiguous_non_english_box"
            issues.add("non_english_or_misrecognized")
            continue
        box.role = "title"
        box.naming = True
        box.repair = box.confidence >= profile["min_confidence"]
        if not box.repair:
            issues.add("low_recognition_confidence")
        if re.search(r"(?<=[A-Z])[01](?=[A-Z])", box.text.upper()):
            issues.add("ambiguous_letter_digit")
        if points[:, 1].max() >= footer_y:
            issues.add("title_overlaps_footer")
    title_boxes = [box for box in boxes if box.naming]
    title = merge_title(title_boxes)
    safe_regions = [box for box in boxes if box.repair]
    if not title or not re.search("[A-Z]", normalize_name(title)):
        issues.add("title_not_reliably_recognized")
        safe_regions = []
        for box in boxes:
            box.repair = False
    return title, safe_regions, sorted(issues)


def safe_name(name, directory):
    return (bool(name) and len(name) <= 255 and len(str(directory / name)) <= NAME_LIMIT
            and re.fullmatch(r"[A-Za-z0-9_-]+\.(?:webp|png)", name, re.I) is not None
            and not Path(name).is_reserved())


def assign_names(rows, directory, suffix):
    """Reserve same-name collisions case-insensitively, including provisional names."""
    desired = {}
    for row in rows:
        normalized = row["normalized_name"]
        stem = re.sub("[^A-Za-z0-9_-]", "", Path(row["original_filename"]).stem)[:40] or "SOURCE"
        prefix = f"jhyl_{row['group']}_"
        filename = f"{prefix}{normalized}{suffix}"
        reasons = row["naming_reasons"]
        if not normalized and "title_not_reliably_recognized" not in reasons:
            reasons.append("empty_normalized_name")
        if normalized and not safe_name(filename, directory):
            reasons.append("windows_filename_constraint")
        if reasons:
            filename = f"{prefix}UNRECOGNIZED_{stem}{suffix}"
        desired[row["original_filename"]] = (filename, stem)
    counts = Counter(filename.casefold() for filename, _ in desired.values())
    occupied = {p.name.casefold() for p in directory.iterdir()} if directory.is_dir() else set()
    reserved = set(counts)
    for row in sorted(rows, key=lambda row: (row["original_filename"].casefold(), row["original_filename"])):
        filename, stem = desired[row["original_filename"]]
        key = filename.casefold()
        if counts[key] > 1 or key in occupied:
            row["naming_reasons"].append("case_insensitive_name_collision")
            base = Path(filename).stem
            candidate = f"{base}__{stem}{suffix}"
            if not safe_name(candidate, directory) or candidate.casefold() in occupied | reserved:
                candidate = f"jhyl_{row['group']}_COLLISION_{stem}_{row['source_sha256'][:12]}{suffix}"
            filename = candidate
        if not safe_name(filename, directory) or filename.casefold() in occupied:
            filename = ""
            row["naming_reasons"].append("no_valid_unique_output_name")
        if filename:
            occupied.add(filename.casefold())
        row["new_filename"] = filename
        row["naming_status"] = "needs_review" if row["naming_reasons"] else "auto_named_pending_visual"


def encode_checked(image, original, mask, protected, destination, image_format):
    mode = "RGBA" if core.has_alpha(original) else "RGB"
    reference = np.asarray(original.convert(mode))
    expected = np.asarray(image.convert(mode))
    if np.any((mask > 0) & (protected > 0)):
        raise ValueError("Final mask intersects a protected region")

    def verify_encoded(stream):
        with Image.open(stream) as saved:
            saved.load()
            if saved.format != image_format or saved.size != original.size:
                raise ValueError("Round trip format or size changed")
            if mode == "RGBA" and "A" not in saved.getbands():
                raise ValueError("Round trip dropped the alpha channel")
            pixels = np.asarray(saved.convert(mode))
        changed = np.any(pixels != reference, axis=2)
        outside = int(np.count_nonzero(changed & (mask == 0)))
        protected_changes = int(np.count_nonzero(changed & (protected > 0)))
        alpha = int(np.count_nonzero(pixels[:, :, 3] != reference[:, :, 3])) if mode == "RGBA" else 0
        if outside or protected_changes or alpha or not np.array_equal(pixels, expected):
            raise ValueError(f"Lossless round trip mismatch: outside={outside}, protected={protected_changes}, alpha={alpha}")
        return outside, protected_changes, alpha

    buffer = io.BytesIO()
    options = {"lossless": True, "exact": True} if image_format == "WEBP" else {}
    image.save(buffer, format=image_format, **options)
    verify_encoded(buffer)
    with artifact(destination) as handle:
        handle.write(buffer.getbuffer())
    return verify_encoded(destination)


def repair_one(row, original, boxes, profile, ocr, lama, base, image_format):
    group = row["group"]
    rgb = core.image_to_rgb_array(original)
    stem = Path(row["original_filename"]).stem
    detections = [core.Detection(box.polygon, box.repair) for box in boxes]
    protected = core.protected_pixels(rgb.shape[:2], detections, profile["footer_fraction"])
    diagnostics = core.MaskDiagnostics()
    mask = core.make_mask(original.width, original.height, detections,
                          max(1, round(profile["dilation_at_222px"] * original.width / 222)),
                          rgb=rgb, mask_mode="light", protected=protected, diagnostics=diagnostics)
    reasons = set(row["repair_reasons"])
    downward = round(profile.get("shadow_down_at_222px", 0) * original.width / 222)
    if downward and np.any(mask):
        mask = cv2.dilate(mask, np.ones((downward + 1, 3), np.uint8), anchor=(1, downward))
        if np.any(mask & protected):
            diagnostics.protection_conflicts = max(1, diagnostics.protection_conflicts)
        mask[protected > 0] = 0
    if diagnostics.protection_conflicts:
        reasons.add("mask_protection_conflict")
    if diagnostics.fallbacks:
        reasons.add("unreliable_glyph_mask")
    if np.count_nonzero(mask) / mask.size > profile["max_mask_ratio"]:
        reasons.add("oversize_mask")
        mask.fill(0)
    started = time.perf_counter()
    model = "none"
    proposed = rgb
    if np.any(mask):
        fitted = None
        if profile["repair"] == "hybrid" and not diagnostics.protection_conflicts and not diagnostics.fallbacks:
            fitted, row["gradient_error_p90"] = core.fit_smooth_background(rgb, detections, protected)
        if fitted is not None and np.count_nonzero(fitted[1]) / mask.size <= profile["max_mask_ratio"]:
            proposed, mask = fitted
            model = "quadratic_gradient_cpu"
        elif profile["repair"] == "telea":
            proposed = core.opencv_inpaint(rgb, mask)
            model = "opencv_telea_cpu"
        else:
            if lama.device.type == "cuda":
                core.torch.cuda.reset_peak_memory_stats()
            proposed = lama(rgb, mask)
            if lama.device.type == "cuda":
                core.torch.cuda.synchronize()
                row["torch_peak_mib"] = round(core.torch.cuda.max_memory_allocated() / 2**20, 2)
            model = f"lama_{lama.device}"
    else:
        reasons.add("no_pixels_eligible_for_repair")
    row["inpaint_seconds"] = round(time.perf_counter() - started, 6)
    composed = core.protect_original_pixels(rgb, proposed, mask)
    final = core.restore_mode(composed, original)
    if np.any(mask):
        residual, seconds = core.detect_text(ocr, composed, profile["scale"], 1-profile["title_start"],
                                              profile["footer_fraction"])
        row["residual_check_seconds"] = seconds
        row["residual_box_count"] = sum(
            item.selected and bool(np.any(core.polygon_pixels(mask.shape, item) & mask)) for item in residual
        )
        if row["residual_box_count"]:
            reasons.add("suspected_residual_text")
    directory = base / "results" / group
    destination = directory / row["new_filename"]
    outside, protected_changes, alpha = encode_checked(final, original, mask, protected, destination, image_format)
    out_mask = base / "masks" / group / f"{stem}_mask.png"
    save_png(Image.fromarray(mask), out_mask)
    save_png(Image.fromarray(protected), base / "protected" / group / f"{stem}_protected.png")
    overlay = core.overlay_image(original, detections, mask, 1-profile["title_start"], profile["footer_fraction"])
    draw = ImageDraw.Draw(overlay)
    for index, box in enumerate(boxes):
        x, y = box.xy.min(axis=0)
        draw.text((int(x), max(0, int(y)-10)), str(index+1), fill="#fff04d", stroke_width=1, stroke_fill="black")
    save_png(overlay, base / "overlays" / group / f"{stem}_overlay.png")
    row.update(model=model, width=original.width, height=original.height, format=image_format,
               mask_area_ratio=round(np.count_nonzero(mask) / mask.size, 6),
               protection_conflicts=diagnostics.protection_conflicts, mask_fallbacks=diagnostics.fallbacks,
               outside_mask_changed_pixels=outside, protected_changed_pixels=protected_changes,
               alpha_changed_pixels=alpha, output_relative_path=destination.relative_to(OUTPUTS).as_posix(),
               repair_reasons=sorted(reasons),
               repair_status="needs_review" if reasons else "auto_repaired_pending_visual")
    return out_mask, destination


def prepare(stage):
    if stage == "diagnostic":
        groups = DIAGNOSTIC
    else:
        diagnosis = read_json(REPORTS / "diagnostic_manifest.json")[PP_GROUP]
        inventory = read_json(REPORTS / "inventory.json")["groups"][PP_GROUP]
        excluded = {row["original_filename"] for row in diagnosis} | set(inventory["preview_names"])
        pool = sorted(p.name for p in (EN_SOURCE_ROOT / PP_GROUP).glob("*.webp")
                      if p.name not in excluded and p.name not in {x["filename"] for x in inventory["decode_errors"]})
        known = {row["source_sha256"] for row in diagnosis}
        known.update(core.sha256_file(EN_SOURCE_ROOT / PP_GROUP / name) for name in inventory["preview_names"])
        rng = random.Random(SEED)
        rng.shuffle(pool)
        selected = []
        for name in pool:
            digest = core.sha256_file(EN_SOURCE_ROOT / PP_GROUP / name)
            if digest not in known:
                known.add(digest)
                selected.append(name)
            if len(selected) == 20:
                break
        if len(selected) != 20:
            raise ValueError("Fewer than 20 unseen distinct PP images")
        groups = {PP_GROUP: tuple(selected)}
        write_json(REPORTS / "independent_sampling.json", {
            "seed": SEED, "selection": "seeded shuffle, first 20 distinct source hashes",
            "excluded_preview_and_diagnostic_names": sorted(excluded), "eligible_name_count": len(pool),
        })
    manifest = {}
    for group, names in groups.items():
        if not 1 <= len(names) <= core.MAX_INPUTS:
            raise ValueError("Sample count exceeds the 20-image safety limit")
        manifest[group] = []
        for name in names:
            original = EN_SOURCE_ROOT / group / name
            copied = SAMPLES / stage / group / name
            digest = core.sha256_file(original)
            with original.open("rb") as src, artifact(copied) as dst:
                shutil.copyfileobj(src, dst)
            if core.sha256_file(copied) != digest:
                raise IOError(f"Sample hash mismatch: {name}")
            manifest[group].append({
                "group": group, "original_relative_path": f"{group}/{name}",
                "original_filename": name, "source_sha256": digest,
            })
        paths = [SAMPLES / stage / group / name for name in names]
        for index in range(0, len(paths), 4):
            sheet(paths[index:index+4], OUTPUTS / stage / "originals" / f"{group}_{index//4+1:02d}.png", 4)
    write_json(REPORTS / f"{stage}_manifest.json", manifest)


def write_mapping(path, rows):
    keys = sorted({key for row in rows for key in row})
    with artifact(path, encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows({
            key: "|".join(value) if isinstance(value, list) else value for key, value in row.items()
        } for row in rows)


def run_stage(stage, profile, ocr, lama, image_format="WEBP", *, sample_stage=None, only_group=None):
    base = writable(OUTPUTS / stage)
    sample_stage = sample_stage or stage
    manifest = read_json(REPORTS / f"{sample_stage}_manifest.json")
    if only_group is not None:
        manifest = {only_group: manifest[only_group]}
    out_report = writable(REPORTS / stage)
    if (base / "results").exists() or out_report.exists():
        raise FileExistsError(f"Refusing to overwrite {stage}")
    all_rows, all_boxes = [], {}
    stage_started = time.perf_counter()
    group_seconds = {}
    for group, rows in manifest.items():
        group_started = time.perf_counter()
        sample_dir = SAMPLES / sample_stage / group
        source, group_output, _ = validate_run_paths(sample_dir, base / "results" / group, out_report / group)
        inputs = core.list_inputs(source)
        if {path.name for path in inputs} != {row["original_filename"] for row in rows}:
            raise ValueError(f"Sample manifest mismatch: {group}")
        if len({path.stem.casefold() for path in inputs}) != len(inputs):
            raise ValueError(f"Source filename stem collision: {group}")
        data = {}
        for row in rows:
            name = row["original_filename"]
            row.update(stage=stage, ocr_raw="", extracted_title="", normalized_name="", recognition_confidence="",
                       naming_reasons=[], repair_reasons=[], repair_status="failed", error="")
            started = time.perf_counter()
            try:
                path = source / name
                if core.sha256_file(path) != row["source_sha256"]:
                    raise ValueError("Sample does not match frozen SHA-256")
                original = core.read_image_preserving_mode(path)
                rgb = core.image_to_rgb_array(original)
                boxes = read_boxes(ocr, rgb, profile)
                title, _, issues = classify(boxes, rgb, group, profile)
                confidence = min((box.confidence for box in boxes if box.naming), default=None)
                repair_issues = [issue for issue in issues
                                 if issue not in {"title_not_reliably_recognized", "ambiguous_letter_digit"}]
                row.update(ocr_raw=" / ".join(box.text for box in boxes), extracted_title=title,
                           normalized_name=normalize_name(title), recognition_confidence=confidence,
                           naming_reasons=issues.copy(), repair_reasons=repair_issues,
                           naming_regions="|".join(str(i+1) for i, box in enumerate(boxes) if box.naming),
                           repair_regions="|".join(str(i+1) for i, box in enumerate(boxes) if box.repair))
                all_boxes[row["original_relative_path"]] = [vars(box) for box in boxes]
                data[name] = (original, boxes)
            except Exception as exc:
                row["naming_reasons"].append("ocr_or_input_failure")
                row["error"] = f"{type(exc).__name__}: {exc}"
            row["ocr_seconds"] = time.perf_counter() - started
        assign_names(rows, group_output, ".webp" if image_format == "WEBP" else ".png")
        visuals = []
        for row in rows:
            name = row["original_filename"]
            started = time.perf_counter()
            if name in data and row["new_filename"]:
                try:
                    mask, result = repair_one(row, *data[name], profile, ocr, lama, base, image_format)
                    visuals.append((name, [("Original", sample_dir/name), ("Mask", mask), ("Result", result)]))
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
            row["total_seconds"] = row["ocr_seconds"] + time.perf_counter() - started
            row["rss_mib"] = round(core.psutil.Process().memory_info().rss / 2**20, 2)
            print(stage, group, name, row["extracted_title"], row["naming_status"], row["repair_status"],
                  row["error"], flush=True)
        size_groups = {}
        for name, panels in visuals:
            size_groups.setdefault(data[name][0].size, []).append((name, panels))
        for (w, h), items in size_groups.items():
            for index in range(0, len(items), 4):
                review_sheet(items[index:index+4],
                             base / "comparisons" / f"{group}_{w}x{h}_{index//4+1:02d}.png",
                             note=f"{group} | {stage}")
        all_rows.extend(rows)
        group_seconds[group] = time.perf_counter() - group_started
    write_mapping(out_report / "filename_mapping.csv", all_rows)
    write_json(out_report / "ocr_regions.json", all_boxes)
    write_json(out_report / "run_summary.json", {
        "images": len(all_rows), "runtime_profile": profile,
        "naming": Counter(row["naming_status"] for row in all_rows),
        "repair": Counter(row["repair_status"] for row in all_rows),
        "sum_seconds": sum(row["total_seconds"] for row in all_rows),
        "wall_seconds_including_group_sheets": time.perf_counter() - stage_started,
        "wall_seconds_by_group": group_seconds,
        "median_seconds": statistics.median(row["total_seconds"] for row in all_rows),
        "peak_sampled_rss_mib": max(row["rss_mib"] for row in all_rows),
    })
    return all_rows


def independent_verify():
    checks = []
    for stage in ("diagnostic", "independent"):
        for row in read_csv(REPORTS / stage / "filename_mapping.csv"):
            group, name = row["group"], row["original_filename"]
            sample = SAMPLES / stage / group / name
            original = core.read_image_preserving_mode(sample)
            mode = "RGBA" if core.has_alpha(original) else "RGB"
            reference = np.asarray(original.convert(mode))
            stem = Path(name).stem
            item = {
                "stage": stage, "source": row["original_relative_path"],
                "source_sha256_unchanged": core.sha256_file(EN_SOURCE_ROOT / group / name) == row["source_sha256"],
                "sample_sha256_matches": core.sha256_file(sample) == row["source_sha256"],
            }
            try:
                root = OUTPUTS / stage
                mask = np.asarray(core.read_image_preserving_mode(root / "masks" / group / f"{stem}_mask.png"))
                protected = np.asarray(core.read_image_preserving_mode(root / "protected" / group / f"{stem}_protected.png"))
                with Image.open(OUTPUTS / row["output_relative_path"]) as result:
                    result.load()
                    item.update(format_ok=result.format == row["format"], size_ok=result.size == original.size,
                                mode_ok=mode != "RGBA" or "A" in result.getbands())
                    actual = np.asarray(result.convert(mode))
                changed = np.any(actual != reference, axis=2)
                item.update(
                    mask_binary=bool(np.isin(mask, [0, 255]).all() and np.isin(protected, [0, 255]).all()),
                    outside_mask_changed=int(np.count_nonzero(changed & (mask == 0))),
                    protected_changed=int(np.count_nonzero(changed & (protected > 0))),
                    mask_protection_overlap=int(np.count_nonzero(mask & protected)),
                    alpha_changed=int(np.count_nonzero(actual[:, :, 3] != reference[:, :, 3])) if mode == "RGBA" else 0,
                )
                item["passed"] = (
                    all(item[key] for key in ("source_sha256_unchanged", "sample_sha256_matches", "format_ok",
                                             "size_ok", "mask_binary", "mode_ok"))
                    and not any(item[key] for key in ("outside_mask_changed", "protected_changed",
                                                    "mask_protection_overlap", "alpha_changed"))
                )
            except (OSError, ValueError) as exc:
                item.update(passed=False, error=str(exc))
            checks.append(item)
    before = read_json(REPORTS / "source_metadata_before.json")
    unchanged = before == source_metadata()
    summary = {"source_metadata_unchanged": unchanged, "source_file_count": len(before),
               "source_files_by_language": Counter(row[0] for row in before),
               "passed": unchanged and len(checks) == 40 and all(item["passed"] for item in checks),
               "checks": checks}
    write_json(REPORTS / "integrity_check.json", summary)
    print(f"Independent integrity: {sum(item['passed'] for item in checks)}/{len(checks)}; "
          f"source metadata unchanged={unchanged}", flush=True)
    return int(not summary["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnostic", "shadow_trial", "independent", "verify"))
    parser.add_argument("--format", choices=("WEBP", "PNG"), default="WEBP")
    args = parser.parse_args()
    if args.stage == "verify":
        return independent_verify()
    if core.sha256_file(MODEL) != MODEL_SHA256:
        raise ValueError("Unexpected LaMa model SHA-256")
    if args.stage in {"diagnostic", "shadow_trial"}:
        profile = PROFILE.copy()
        if args.stage == "shadow_trial":
            profile.update(dilation_at_222px=3, shadow_down_at_222px=3)
    else:
        profile = read_json(REPORTS / "frozen_pp_profile.json")
    if args.stage != "shadow_trial":
        prepare(args.stage)
    started = time.perf_counter()
    ocr = core.RapidOCR()
    ocr_seconds = time.perf_counter() - started
    lama = core.LamaRunner(MODEL, "auto")
    write_json(REPORTS / f"{args.stage}_environment.json", {
        "python": core.sys.version, "torch": core.torch.__version__, "device": str(lama.device),
        "cuda": core.torch.version.cuda, "LaMa_sha256": MODEL_SHA256,
        "ocr_init_seconds": ocr_seconds, "lama_init_seconds": lama.load_seconds, "format": args.format,
    })
    shadow = args.stage == "shadow_trial"
    rows = run_stage(args.stage, profile, ocr, lama, args.format,
                     sample_stage="diagnostic" if shadow else None, only_group=PP_GROUP if shadow else None)
    return int(any(row["repair_status"] == "failed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
