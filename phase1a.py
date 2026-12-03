#!/usr/bin/env python3
"""MetImageLab Phase 1A: OCR-driven local text removal validation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw, ImageFont
from rapidocr_onnxruntime import RapidOCR


SUPPORTED_EXTENSIONS = {".webp", ".png", ".jpg", ".jpeg"}
MAX_INPUTS = 20


@dataclass
class Detection:
    polygon: list[list[float]]
    selected: bool


@dataclass
class Record:
    filename: str
    sha256: str
    original_width: int | str = ""
    original_height: int | str = ""
    original_mode: str = ""
    detection_count: int = 0
    target_detection_count: int = 0
    outside_target_count: int = 0
    detection_confidence: str = "unavailable_det_only"
    mask_area_ratio: float = 0.0
    detection_seconds: float = 0.0
    baseline_inpaint_seconds: float | str = "not_run"
    inpaint_seconds: float = 0.0
    total_seconds: float = 0.0
    model: str = ""
    device: str = ""
    process_rss_mb: float = 0.0
    gpu_peak_memory_mb: float | str = "not_measured"
    output_width: int | str = ""
    output_height: int | str = ""
    output_format: str = ""
    size_check: bool | str = ""
    outside_mask_changed_pixels: int | str = ""
    status: str = ""
    review_reason: str = ""
    error: str = ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_image_preserving_mode(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        opened.load()
        return opened.copy()


def image_to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def list_inputs(input_path: Path) -> list[Path]:
    input_path = input_path.resolve()
    if input_path.is_file():
        paths = [input_path] if input_path.suffix.lower() in SUPPORTED_EXTENSIONS else []
    elif input_path.is_dir():
        paths = sorted(
            (p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
            key=lambda p: p.name.lower(),
        )
    else:
        raise FileNotFoundError(f"Input does not exist: {input_path}")
    if not paths:
        raise ValueError("No supported WebP/PNG/JPG input files found")
    if len(paths) > MAX_INPUTS:
        raise ValueError(
            f"Safety limit: found {len(paths)} inputs; Phase 1A accepts at most {MAX_INPUTS}. "
            "Copy a representative sample set into the project first."
        )
    return paths


def normalize_boxes(raw_result: object, scale: float, width: int, height: int) -> list[list[list[float]]]:
    if raw_result is None:
        return []
    boxes: list[list[list[float]]] = []
    for item in raw_result:  # type: ignore[union-attr]
        candidate = item
        if (
            isinstance(item, (list, tuple))
            and len(item) > 0
            and isinstance(item[0], (list, tuple, np.ndarray))
            and len(item[0]) == 4
            and isinstance(item[0][0], (list, tuple, np.ndarray))
        ):
            candidate = item[0]
        arr = np.asarray(candidate, dtype=np.float32)
        if arr.shape != (4, 2):
            continue
        arr /= scale
        arr[:, 0] = np.clip(arr[:, 0], 0, width - 1)
        arr[:, 1] = np.clip(arr[:, 1], 0, height - 1)
        if cv2.contourArea(arr.astype(np.int32)) < 2:
            continue
        boxes.append(arr.tolist())
    return boxes


def detect_text(
    engine: RapidOCR,
    rgb: np.ndarray,
    detection_scale: float,
    target_bottom_fraction: float,
    preserve_footer_fraction: float,
) -> tuple[list[Detection], float]:
    height, width = rgb.shape[:2]
    if detection_scale != 1.0:
        enlarged = cv2.resize(
            rgb,
            (round(width * detection_scale), round(height * detection_scale)),
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        enlarged = rgb
    started = time.perf_counter()
    raw_result, _ = engine(enlarged, use_det=True, use_cls=False, use_rec=False)
    elapsed = time.perf_counter() - started
    boxes = normalize_boxes(raw_result, detection_scale, width, height)
    threshold_y = height * (1.0 - target_bottom_fraction)
    footer_y = height * (1.0 - preserve_footer_fraction)
    detections = []
    for polygon in boxes:
        points = np.asarray(polygon, dtype=np.float32)
        centroid_y = float(points[:, 1].mean())
        lower_edge = float(points[:, 1].max())
        selected = centroid_y >= threshold_y and lower_edge > threshold_y and centroid_y < footer_y
        detections.append(Detection(polygon=polygon, selected=selected))
    return detections, elapsed


def make_mask(
    width: int,
    height: int,
    detections: Sequence[Detection],
    dilation: int,
    rgb: np.ndarray | None = None,
    mask_mode: str = "polygon",
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV) if rgb is not None and mask_mode == "foreground" else None
    for detection in detections:
        if not detection.selected:
            continue
        polygon = np.rint(np.asarray(detection.polygon)).astype(np.int32)
        polygon_mask = np.zeros_like(mask)
        cv2.fillPoly(polygon_mask, [polygon], 255)
        selected_mask = polygon_mask
        if hsv is not None:
            # Current PP titles are light glyphs over colored artwork. Restricting the
            # OCR polygon to light, moderately saturated pixels avoids replacing the
            # entire rectangular text box while remaining a uniform automatic rule.
            value = hsv[:, :, 2]
            saturation = hsv[:, :, 1]
            foreground = ((value >= 165) & (saturation <= 145) & (polygon_mask > 0)).astype(np.uint8) * 255
            component_count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
            cleaned = np.zeros_like(mask)
            for component in range(1, component_count):
                if stats[component, cv2.CC_STAT_AREA] >= 2:
                    cleaned[labels == component] = 255
            polygon_area = max(1, int(np.count_nonzero(polygon_mask)))
            foreground_ratio = int(np.count_nonzero(cleaned)) / polygon_area
            if 0.03 <= foreground_ratio <= 0.70:
                selected_mask = cleaned
        mask = cv2.bitwise_or(mask, selected_mask)
    if dilation > 0 and np.any(mask):
        kernel_size = dilation * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def opencv_inpaint(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    repaired = cv2.inpaint(bgr, mask, 3.0, cv2.INPAINT_TELEA)
    return cv2.cvtColor(repaired, cv2.COLOR_BGR2RGB)


def protect_original_pixels(original_rgb: np.ndarray, proposed_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if proposed_rgb.shape[:2] != original_rgb.shape[:2]:
        proposed_rgb = proposed_rgb[: original_rgb.shape[0], : original_rgb.shape[1]]
    if proposed_rgb.shape != original_rgb.shape:
        raise ValueError(f"Inpaint shape {proposed_rgb.shape} cannot match original {original_rgb.shape}")
    result = original_rgb.copy()
    result[mask > 0] = proposed_rgb[mask > 0]
    return result


def restore_mode(result_rgb: np.ndarray, original: Image.Image) -> Image.Image:
    if "A" in original.getbands():
        alpha = np.asarray(original.getchannel("A"), dtype=np.uint8)
        return Image.fromarray(np.dstack((result_rgb, alpha)), "RGBA")
    return Image.fromarray(result_rgb, "RGB")


def overlay_image(
    original: Image.Image,
    detections: Sequence[Detection],
    mask: np.ndarray,
    target_bottom_fraction: float,
    preserve_footer_fraction: float,
) -> Image.Image:
    preview = original.convert("RGBA")
    tint = np.zeros((preview.height, preview.width, 4), dtype=np.uint8)
    tint[mask > 0] = [255, 30, 30, 85]
    preview = Image.alpha_composite(preview, Image.fromarray(tint, "RGBA"))
    draw = ImageDraw.Draw(preview)
    threshold = preview.height * (1.0 - target_bottom_fraction)
    footer = preview.height * (1.0 - preserve_footer_fraction)
    draw.line([(0, threshold), (preview.width - 1, threshold)], fill=(255, 215, 0, 220), width=1)
    draw.line([(0, footer), (preview.width - 1, footer)], fill=(0, 220, 255, 220), width=1)
    for detection in detections:
        points = [tuple(map(float, point)) for point in detection.polygon]
        color = (0, 255, 80, 255) if detection.selected else (255, 165, 0, 255)
        draw.line(points + [points[0]], fill=color, width=2)
    return preview.convert("RGB")


def make_comparison(
    original: Image.Image,
    mask: np.ndarray,
    result: Image.Image,
    baseline: Image.Image | None,
) -> Image.Image:
    panels = [original.convert("RGB"), Image.fromarray(mask, "L").convert("RGB")]
    labels = ["Original", "Mask"]
    if baseline is not None:
        panels.append(baseline.convert("RGB"))
        labels.append("OpenCV")
    panels.append(result.convert("RGB"))
    labels.append("LaMa" if baseline is not None else "Result")
    scale = 2
    label_height = 28
    panel_w, panel_h = original.width * scale, original.height * scale
    canvas = Image.new("RGB", (panel_w * len(panels), panel_h + label_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (panel, label) in enumerate(zip(panels, labels)):
        resized = panel.resize((panel_w, panel_h), Image.Resampling.NEAREST)
        x = index * panel_w
        canvas.paste(resized, (x, label_height))
        draw.text((x + 6, 7), label, fill="black", font=ImageFont.load_default())
    return canvas


def save_png_checked(
    image: Image.Image,
    destination: Path,
    original: Image.Image,
    mask: np.ndarray,
    overwrite: bool,
) -> tuple[int, int, str, int]:
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing result: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=False)
    with Image.open(destination) as checked:
        checked.load()
        width, height = checked.size
        fmt = checked.format or ""
        compare_mode = "RGBA" if "A" in original.getbands() else "RGB"
        checked_pixels = np.asarray(checked.convert(compare_mode), dtype=np.uint8)
    original_pixels = np.asarray(original.convert(compare_mode), dtype=np.uint8)
    outside_changed = int(
        np.count_nonzero(np.any(checked_pixels[mask == 0] != original_pixels[mask == 0], axis=1))
    )
    return width, height, fmt, outside_changed


def save_contact_sheet(images: Sequence[tuple[str, Path]], destination: Path, columns: int = 2) -> None:
    if not images:
        return
    thumb_w, thumb_h, label_h = 888, 310, 32
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (thumb_w * columns, (thumb_h + label_h) * rows), "#202020")
    draw = ImageDraw.Draw(sheet)
    for index, (label, path) in enumerate(images):
        with Image.open(path) as opened:
            panel = opened.convert("RGB")
            panel.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        col, row = index % columns, index // columns
        x = col * thumb_w + (thumb_w - panel.width) // 2
        y = row * (thumb_h + label_h) + label_h
        sheet.paste(panel, (x, y))
        draw.text((col * thumb_w + 4, row * (thumb_h + label_h) + 7), label[:32], fill="white")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination, format="PNG")


class LamaRunner:
    def __init__(self, model_path: Path, requested_device: str) -> None:
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        self.device = torch.device(requested_device)
        started = time.perf_counter()
        self.model = torch.jit.load(str(model_path.resolve()), map_location=self.device)
        self.model.eval()
        self.model.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started

    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        image_chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        mask_chw = mask[np.newaxis, ...].astype(np.float32) / 255.0
        height, width = rgb.shape[:2]
        padded_height = ((height + 7) // 8) * 8
        padded_width = ((width + 7) // 8) * 8
        image_chw = np.pad(
            image_chw,
            ((0, 0), (0, padded_height - height), (0, padded_width - width)),
            mode="symmetric",
        )
        mask_chw = np.pad(
            mask_chw,
            ((0, 0), (0, padded_height - height), (0, padded_width - width)),
            mode="symmetric",
        )
        image_tensor = torch.from_numpy(image_chw).unsqueeze(0).to(self.device)
        mask_tensor = (torch.from_numpy(mask_chw).unsqueeze(0).to(self.device) > 0) * 1
        with torch.inference_mode():
            inpainted = self.model(image_tensor, mask_tensor)
        result = inpainted[0].permute(1, 2, 0).detach().cpu().numpy()
        return np.clip(result[:height, :width] * 255, 0, 255).astype(np.uint8)


def prepare_output_directories(root: Path) -> dict[str, Path]:
    paths = {name: root / name for name in ("masks", "overlays", "results", "comparisons", "baselines")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def process_one(
    path: Path,
    output_paths: dict[str, Path],
    ocr: RapidOCR,
    lama: LamaRunner | None,
    args: argparse.Namespace,
    index: int,
) -> tuple[Record, Path | None]:
    started_total = time.perf_counter()
    record = Record(filename=path.name, sha256=sha256_file(path))
    comparison_path: Path | None = None
    try:
        original = read_image_preserving_mode(path)
        record.original_width, record.original_height = original.size
        record.original_mode = original.mode
        original_rgb = image_to_rgb_array(original)
        detections, record.detection_seconds = detect_text(
            ocr,
            original_rgb,
            args.detection_scale,
            args.target_bottom_fraction,
            args.preserve_footer_fraction,
        )
        record.detection_count = len(detections)
        record.target_detection_count = sum(item.selected for item in detections)
        record.outside_target_count = record.detection_count - record.target_detection_count
        mask = make_mask(
            original.width,
            original.height,
            detections,
            args.dilation,
            rgb=original_rgb,
            mask_mode=args.mask_mode,
        )
        record.mask_area_ratio = round(float(np.count_nonzero(mask)) / mask.size, 6)

        stem = path.stem
        mask_path = output_paths["masks"] / f"{stem}_mask.png"
        overlay_path = output_paths["overlays"] / f"{stem}_overlay.png"
        result_path = output_paths["results"] / f"{stem}.png"
        comparison_path = output_paths["comparisons"] / f"{stem}_comparison.png"
        baseline_path = output_paths["baselines"] / f"{stem}_opencv.png"
        expected = [mask_path, overlay_path, result_path, comparison_path, baseline_path]
        if any(item.exists() for item in expected) and not args.overwrite:
            raise FileExistsError(f"Output exists for {path.name}; pass --overwrite for an explicit replacement")

        Image.fromarray(mask, "L").save(mask_path, format="PNG")
        overlay_image(
            original,
            detections,
            mask,
            args.target_bottom_fraction,
            args.preserve_footer_fraction,
        ).save(overlay_path, format="PNG")

        baseline_image: Image.Image | None = None
        if record.target_detection_count == 0:
            proposed = original_rgb.copy()
            record.model = "none"
            record.device = "none"
            record.status = "undetected"
            record.review_reason = "No target-region text was detected; no inpainting was applied"
        else:
            run_baseline = args.engine == "opencv" or (args.engine == "both" and index < args.baseline_count)
            if run_baseline:
                baseline_started = time.perf_counter()
                baseline_proposed = opencv_inpaint(original_rgb, mask)
                record.baseline_inpaint_seconds = time.perf_counter() - baseline_started
                baseline_rgb = protect_original_pixels(original_rgb, baseline_proposed, mask)
                baseline_image = restore_mode(baseline_rgb, original)
                baseline_image.save(baseline_path, format="PNG")
                if args.engine == "opencv":
                    proposed = baseline_proposed
                    record.inpaint_seconds = float(record.baseline_inpaint_seconds)
                    record.model = "OpenCV Telea"
                    record.device = "CPU"
            if args.engine in {"lama", "both"}:
                if lama is None:
                    raise RuntimeError("LaMa engine was not initialized")
                if lama.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                inpaint_started = time.perf_counter()
                proposed = lama(original_rgb, mask)
                if lama.device.type == "cuda":
                    torch.cuda.synchronize()
                    record.gpu_peak_memory_mb = round(torch.cuda.max_memory_allocated() / 1048576, 2)
                record.inpaint_seconds = time.perf_counter() - inpaint_started
                record.model = "LaMa big-lama TorchScript"
                record.device = str(lama.device)
            result_rgb = protect_original_pixels(original_rgb, proposed, mask)
            record.status = "success"
            reasons = []
            if record.outside_target_count:
                reasons.append(f"{record.outside_target_count} OCR candidate(s) outside target region were preserved")
            if record.mask_area_ratio > args.max_mask_ratio:
                reasons.append(f"large mask ratio {record.mask_area_ratio:.3f}")
            if "A" in original.getbands() and np.any(mask > 0):
                reasons.append("alpha channel preserved; visual transparency review required")
            if reasons:
                record.status = "needs_review"
                record.review_reason = "; ".join(reasons)
            proposed = result_rgb

        result_rgb = protect_original_pixels(original_rgb, proposed, mask)
        result_image = restore_mode(result_rgb, original)
        out_w, out_h, out_format, changed = save_png_checked(
            result_image, result_path, original, mask, args.overwrite
        )
        record.output_width, record.output_height, record.output_format = out_w, out_h, out_format
        record.size_check = (out_w, out_h) == original.size
        record.outside_mask_changed_pixels = changed
        if not record.size_check or out_format != "PNG" or changed != 0:
            record.status = "failed_validation"
            record.error = f"size_ok={record.size_check}, format={out_format}, outside_changed={changed}"
        make_comparison(original, mask, result_image, baseline_image).save(comparison_path, format="PNG")
    except Exception as exc:  # Continue processing later samples.
        record.status = "failed"
        record.error = f"{type(exc).__name__}: {exc}"
        print(traceback.format_exc(), file=sys.stderr)
    record.total_seconds = time.perf_counter() - started_total
    record.process_rss_mb = round(psutil.Process().memory_info().rss / 1048576, 2)
    return record, comparison_path if comparison_path and comparison_path.exists() else None


def write_csv(records: Iterable[Record], path: Path) -> None:
    rows = [asdict(record) for record in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(Record(filename="", sha256="")).keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("samples"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--engine", choices=("lama", "opencv", "both"), default="lama")
    parser.add_argument("--model", type=Path, default=Path("models/big-lama.pt"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--detection-scale", type=float, default=2.0)
    parser.add_argument("--target-bottom-fraction", type=float, default=0.45)
    parser.add_argument(
        "--preserve-footer-fraction",
        type=float,
        default=0.11,
        help="Preserve OCR candidates whose centroid lies in this bottom footer fraction",
    )
    parser.add_argument("--dilation", type=int, default=2)
    parser.add_argument(
        "--mask-mode",
        choices=("foreground", "polygon"),
        default="foreground",
        help="Use light-glyph extraction inside OCR polygons, or fill each polygon completely",
    )
    parser.add_argument("--max-mask-ratio", type=float, default=0.25)
    parser.add_argument("--baseline-count", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace prior Phase 1A artifacts")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not (1.0 <= args.detection_scale <= 4.0):
        raise ValueError("--detection-scale must be between 1 and 4")
    if not (0.1 <= args.target_bottom_fraction <= 0.9):
        raise ValueError("--target-bottom-fraction must be between 0.1 and 0.9")
    if not (0.0 <= args.preserve_footer_fraction < args.target_bottom_fraction):
        raise ValueError("--preserve-footer-fraction must be nonnegative and smaller than target region")
    if not (0 <= args.dilation <= 10):
        raise ValueError("--dilation must be between 0 and 10")
    inputs = list_inputs(args.input)
    output_paths = prepare_output_directories(args.output)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    print(f"[init] {len(inputs)} input(s); OCR=RapidOCR ONNX Runtime; engine={args.engine}")
    ocr_started = time.perf_counter()
    ocr = RapidOCR()
    ocr_load_seconds = time.perf_counter() - ocr_started
    lama: LamaRunner | None = None
    if args.engine in {"lama", "both"}:
        if not args.model.is_file():
            raise FileNotFoundError(f"LaMa model missing: {args.model}")
        lama = LamaRunner(args.model, args.device)
        print(f"[init] LaMa device={lama.device}; load={lama.load_seconds:.3f}s")

    batch_started = time.perf_counter()
    records: list[Record] = []
    comparisons: list[tuple[str, Path]] = []
    for index, path in enumerate(inputs):
        print(f"[{index + 1:02d}/{len(inputs):02d}] {path.name}", flush=True)
        record, comparison = process_one(path, output_paths, ocr, lama, args, index)
        records.append(record)
        if comparison:
            comparisons.append((path.stem, comparison))
        print(
            f"  status={record.status}; detections={record.target_detection_count}/{record.detection_count}; "
            f"mask={record.mask_area_ratio:.3%}; total={record.total_seconds:.3f}s",
            flush=True,
        )
    batch_seconds = time.perf_counter() - batch_started
    results_csv = args.report_dir / "results.csv"
    write_csv(records, results_csv)
    save_contact_sheet(comparisons, output_paths["comparisons"] / "contact_sheet.png")
    successful_times = [item.total_seconds for item in records if item.status not in {"failed", "failed_validation"}]
    status_counts: dict[str, int] = {}
    for record in records:
        status_counts[record.status] = status_counts.get(record.status, 0) + 1
    summary = {
        "input_count": len(inputs),
        "status_counts": status_counts,
        "ocr_load_seconds": round(ocr_load_seconds, 4),
        "lama_load_seconds": round(lama.load_seconds, 4) if lama else None,
        "device": str(lama.device) if lama else "CPU",
        "batch_seconds_excluding_model_load": round(batch_seconds, 4),
        "mean_total_seconds": round(statistics.mean(successful_times), 4) if successful_times else None,
        "median_total_seconds": round(statistics.median(successful_times), 4) if successful_times else None,
        "torch_version": torch.__version__,
        "torch_compiled_cuda": torch.version.cuda,
        "torch_cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.report_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] results={results_csv}; batch={batch_seconds:.3f}s; statuses={status_counts}")
    return 1 if any(item.status in {"failed", "failed_validation"} for item in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
