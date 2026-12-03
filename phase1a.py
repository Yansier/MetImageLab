#!/usr/bin/env python3
"""MetImageLab Phase 1A: OCR-driven local text removal validation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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

from path_safety import WORKSPACE, artifact, check_destination, save_png, validate_run_paths, writable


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
    protection_conflicts: int = 0
    mask_fallbacks: int = 0
    residual_detection_count: int = 0
    residual_check_seconds: float = 0.0
    gradient_error_p90: float | str = ""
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
    protected_changed_pixels: int | str = ""
    alpha_changed_pixels: int | str = ""
    status: str = ""
    review_flags: str = ""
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
        if getattr(opened, "n_frames", 1) != 1:
            raise ValueError("Animated or multi-page images are unsupported")
        opened.load()
        return opened.copy()


def image_to_rgb_array(image: Image.Image) -> np.ndarray:
    if image.mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "CMYK"}:
        raise ValueError(f"Unsupported decoded image mode: {image.mode}")
    if has_alpha(image):
        image = image.convert("RGBA")
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def has_alpha(image: Image.Image) -> bool:
    return "A" in image.getbands() or "transparency" in image.info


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
    preserve_top_fraction: float = 0.0,
    target_side_margin: float = 0.0,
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
    threshold_y = height * max(1.0 - target_bottom_fraction, preserve_top_fraction)
    footer_y = height * (1.0 - preserve_footer_fraction)
    detections = []
    for polygon in boxes:
        points = np.asarray(polygon, dtype=np.float32)
        centroid_y = float(points[:, 1].mean())
        lower_edge = float(points[:, 1].max())
        centroid_x = float(points[:, 0].mean())
        selected = (
            threshold_y <= centroid_y < footer_y and lower_edge > threshold_y
            and width * target_side_margin <= centroid_x < width * (1.0 - target_side_margin)
        )
        detections.append(Detection(polygon=polygon, selected=selected))
    return detections, elapsed


@dataclass
class MaskDiagnostics:
    fallbacks: int = 0
    protection_conflicts: int = 0


def polygon_pixels(shape: tuple[int, int], detection: Detection) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    points = np.rint(np.asarray(detection.polygon)).astype(np.int32)
    cv2.fillPoly(mask, [points], 255)
    return mask


def protected_pixels(shape, detections, footer_fraction, top_fraction=0.0) -> np.ndarray:
    height, _ = shape
    protected = np.zeros(shape, dtype=np.uint8)
    protected[int(np.ceil(height * (1.0 - footer_fraction))):] = 255
    protected[:int(np.ceil(height * top_fraction))] = 255
    for detection in detections:
        if not detection.selected:
            protected |= polygon_pixels(shape, detection)
    return protected


def make_mask(
    width: int,
    height: int,
    detections: Sequence[Detection],
    dilation: int,
    rgb: np.ndarray | None = None,
    mask_mode: str = "polygon",
    protected: np.ndarray | None = None,
    diagnostics: MaskDiagnostics | None = None,
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV) if rgb is not None and mask_mode != "polygon" else None
    if hsv is not None:
        saturation, value = hsv[:, :, 1], hsv[:, :, 2]
        if mask_mode == "contrast":
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            light = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
            dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    for detection in detections:
        if not detection.selected:
            continue
        polygon_mask = polygon_pixels(mask.shape, detection)
        if diagnostics is not None and protected is not None and np.any(polygon_mask & protected):
            diagnostics.protection_conflicts += 1
        selected_mask = polygon_mask
        if hsv is not None:
            inside = polygon_mask > 0
            if mask_mode == "contrast":
                # Pick the polarity with the stronger local stroke response in this OCR box.
                light_score = float(np.percentile(light[inside], 85))
                dark_score = float(np.percentile(dark[inside], 85))
                response = light if light_score >= dark_score else dark
                threshold = max(17, round(0.63 * max(light_score, dark_score)))
                foreground = inside & (response >= threshold)
            elif mask_mode == "light":
                threshold = int(np.clip(np.percentile(value[inside], 78) - 12, 178, 230))
                foreground = inside & (value >= threshold) & (saturation <= 92)
            else:
                foreground = inside & (value >= 165) & (saturation <= 145)
            foreground = foreground.astype(np.uint8) * 255
            _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
            keep = stats[:, cv2.CC_STAT_AREA] >= 2
            keep[0] = False
            cleaned = keep[labels].astype(np.uint8) * 255
            polygon_area = max(1, int(np.count_nonzero(polygon_mask)))
            foreground_ratio = int(np.count_nonzero(cleaned)) / polygon_area
            if 0.03 <= foreground_ratio <= 0.70:
                selected_mask = cleaned
            else:
                if diagnostics is not None:
                    diagnostics.fallbacks += 1
                if mask_mode != "foreground":
                    # Conservative modes leave an unreliable OCR box intact for review.
                    continue
        mask = cv2.bitwise_or(mask, selected_mask)
    if dilation > 0 and np.any(mask):
        kernel_size = dilation * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.dilate(mask, kernel, iterations=1)
    if protected is not None:
        if diagnostics is not None and not diagnostics.protection_conflicts and np.any(mask & protected):
            diagnostics.protection_conflicts = 1
        mask[protected > 0] = 0
    return mask


def opencv_inpaint(rgb: np.ndarray, mask: np.ndarray, method: int = cv2.INPAINT_TELEA) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    repaired = cv2.inpaint(bgr, mask, 3.0, method)
    return cv2.cvtColor(repaired, cv2.COLOR_BGR2RGB)


def fit_smooth_background(rgb, detections, protected, *, max_error=6.0):
    """Estimate a local gradient only when its surrounding pixels fit a smooth surface."""
    points = np.concatenate([item.polygon for item in detections if item.selected])
    height, width = rgb.shape[:2]
    left, top = np.floor(points.min(axis=0)).astype(int)
    right, bottom = np.ceil(points.max(axis=0)).astype(int) + 1
    x0, x1 = max(0, left - 10), min(width, right + 10)
    y0, y1 = max(0, top - 10), min(height, bottom + 10)
    roi = rgb[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    # A broad diagnostic region includes shadows extending beyond the bright strokes.
    target = (xx >= left - 3) & (xx < right + 3) & (yy >= top - 3) & (yy < bottom + 3)
    available = protected[y0:y1, x0:x1] == 0
    context = ~target & available
    if np.count_nonzero(context) < 80 or np.count_nonzero(target & available) > height * width * 0.15:
        return None, ""
    if any(np.count_nonzero(context & side) < 15 for side in (yy < top - 3, yy >= bottom + 3)):
        return None, ""
    x = (xx - (x0 + x1) / 2) / (x1 - x0)
    y = (yy - (y0 + y1) / 2) / (y1 - y0)
    basis = np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=2)
    coefficients, _, _, _ = np.linalg.lstsq(basis[context], roi[context], rcond=None)
    fitted = basis @ coefficients
    error = float(np.percentile(np.max(np.abs(fitted[context] - roi[context]), axis=1), 90))
    if error > max_error:
        return None, round(error, 3)
    # Feather the three-pixel margin to avoid introducing a rectangular transition.
    distance = cv2.distanceTransform(target.astype(np.uint8), cv2.DIST_L2, 3)
    weight = np.clip(distance / 3.0, 0, 1)[:, :, None]
    proposed = rgb.copy()
    proposed[y0:y1, x0:x1] = np.rint(np.clip(fitted * weight + roi * (1 - weight), 0, 255)).astype(np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = (target & available).astype(np.uint8) * 255
    return (proposed, mask), round(error, 3)


def protect_original_pixels(original_rgb: np.ndarray, proposed_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if proposed_rgb.shape[:2] != original_rgb.shape[:2]:
        proposed_rgb = proposed_rgb[: original_rgb.shape[0], : original_rgb.shape[1]]
    if proposed_rgb.shape != original_rgb.shape:
        raise ValueError(f"Inpaint shape {proposed_rgb.shape} cannot match original {original_rgb.shape}")
    result = original_rgb.copy()
    result[mask > 0] = proposed_rgb[mask > 0]
    return result


def restore_mode(result_rgb: np.ndarray, original: Image.Image) -> Image.Image:
    if has_alpha(original):
        alpha = np.asarray(original.convert("RGBA").getchannel("A"), dtype=np.uint8)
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
    protected: np.ndarray | None = None,
) -> tuple[int, int, str, int, int, int]:
    save_png(image, destination, overwrite)
    with Image.open(destination) as checked:
        checked.load()
        width, height = checked.size
        fmt = checked.format or ""
        compare_mode = "RGBA" if has_alpha(original) else "RGB"
        checked_pixels = np.asarray(checked.convert(compare_mode), dtype=np.uint8)
    original_pixels = np.asarray(original.convert(compare_mode), dtype=np.uint8)
    changed = np.any(checked_pixels != original_pixels, axis=2)
    outside_changed = int(np.count_nonzero(changed & (mask == 0)))
    protected_changed = 0 if protected is None else int(np.count_nonzero(changed & (protected > 0)))
    alpha_changed = (
        int(np.count_nonzero(checked_pixels[:, :, 3] != original_pixels[:, :, 3]))
        if has_alpha(original) else 0
    )
    return width, height, fmt, outside_changed, protected_changed, alpha_changed


def save_contact_sheet(images: Sequence[tuple[str, Path]], destination: Path, columns: int = 2, *, overwrite=False) -> None:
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
    save_png(sheet, destination, overwrite)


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
    paths = {
        name: writable(root / name)
        for name in ("masks", "protected", "overlays", "results", "comparisons", "baselines")
    }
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
    record = Record(filename=path.name, sha256="")
    comparison_path: Path | None = None
    try:
        record.sha256 = sha256_file(path)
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
            args.preserve_top_fraction,
            args.target_side_margin,
        )
        record.detection_count = len(detections)
        record.target_detection_count = sum(item.selected for item in detections)
        record.outside_target_count = record.detection_count - record.target_detection_count
        protected = protected_pixels(
            original_rgb.shape[:2], detections, args.preserve_footer_fraction, args.preserve_top_fraction
        )
        diagnostics = MaskDiagnostics()
        mask = make_mask(
            original.width,
            original.height,
            detections,
            args.dilation,
            rgb=original_rgb,
            mask_mode=args.mask_mode,
            protected=protected,
            diagnostics=diagnostics,
        )
        record.mask_fallbacks = diagnostics.fallbacks
        record.protection_conflicts = diagnostics.protection_conflicts
        gradient = None
        gradient_seconds = 0.0
        if args.engine == "hybrid" and np.any(mask) and not diagnostics.protection_conflicts and not diagnostics.fallbacks:
            trial_started = time.perf_counter()
            gradient, record.gradient_error_p90 = fit_smooth_background(original_rgb, detections, protected)
            gradient_seconds = time.perf_counter() - trial_started
            if gradient is not None:
                _, mask = gradient
        record.mask_area_ratio = round(float(np.count_nonzero(mask)) / mask.size, 6)

        stem = path.stem
        mask_path = output_paths["masks"] / f"{stem}_mask.png"
        protected_path = output_paths["protected"] / f"{stem}_protected.png"
        overlay_path = output_paths["overlays"] / f"{stem}_overlay.png"
        result_path = output_paths["results"] / f"{stem}.png"
        comparison_path = output_paths["comparisons"] / f"{stem}_comparison.png"
        baseline_path = output_paths["baselines"] / f"{stem}_opencv.png"
        for destination in (mask_path, protected_path, overlay_path, result_path, comparison_path, baseline_path):
            check_destination(destination, args.overwrite)

        flags = []
        if not record.target_detection_count:
            flags.append("suspected_target_miss")
        if record.protection_conflicts:
            flags.append("protection_conflict")
        too_large = record.mask_area_ratio > args.max_mask_ratio
        if too_large or record.mask_fallbacks or (record.target_detection_count and not np.any(mask)):
            flags.append("mask_anomaly")
        if too_large:
            mask.fill(0)
            record.mask_area_ratio = 0.0
        save_png(Image.fromarray(mask, "L"), mask_path, args.overwrite)
        save_png(Image.fromarray(protected, "L"), protected_path, args.overwrite)
        overlay = overlay_image(
            original,
            detections,
            mask,
            args.target_bottom_fraction,
            args.preserve_footer_fraction,
        )
        overlay.paste((0, 220, 255), mask=Image.fromarray(protected // 6, "L"))
        save_png(overlay, overlay_path, args.overwrite)

        baseline_image: Image.Image | None = None
        if not np.any(mask):
            proposed = original_rgb
            record.model = "none"
            record.device = "none"
            if too_large:
                record.review_reason = "Mask exceeded the allowed area; no inpainting was applied"
        elif gradient is not None:
            proposed, _ = gradient
            record.inpaint_seconds = gradient_seconds
            record.model = "Local quadratic gradient"
            record.device = "CPU"
        else:
            run_baseline = args.engine in {"opencv", "ns"} or (args.engine == "both" and index < args.baseline_count)
            if run_baseline:
                baseline_started = time.perf_counter()
                method = cv2.INPAINT_NS if args.engine == "ns" else cv2.INPAINT_TELEA
                baseline_proposed = opencv_inpaint(original_rgb, mask, method)
                record.baseline_inpaint_seconds = time.perf_counter() - baseline_started
                baseline_rgb = protect_original_pixels(original_rgb, baseline_proposed, mask)
                baseline_image = restore_mode(baseline_rgb, original)
                save_png(baseline_image, baseline_path, args.overwrite)
                if args.engine in {"opencv", "ns"}:
                    proposed = baseline_proposed
                    record.inpaint_seconds = float(record.baseline_inpaint_seconds)
                    record.model = "OpenCV Navier-Stokes" if args.engine == "ns" else "OpenCV Telea"
                    record.device = "CPU"
            if args.engine in {"lama", "both", "hybrid"}:
                if lama is None:
                    raise RuntimeError("LaMa engine was not initialized")
                if lama.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                inpaint_started = time.perf_counter()
                proposed = lama(original_rgb, mask)
                if lama.device.type == "cuda":
                    torch.cuda.synchronize()
                    record.gpu_peak_memory_mb = round(torch.cuda.max_memory_allocated() / 1048576, 2)
                record.inpaint_seconds = time.perf_counter() - inpaint_started + gradient_seconds
                record.model = "LaMa big-lama TorchScript"
                record.device = str(lama.device)
        result_rgb = protect_original_pixels(original_rgb, proposed, mask)
        if np.any(mask) and not args.skip_residual_check:
            residuals, record.residual_check_seconds = detect_text(
                ocr, result_rgb, args.detection_scale, args.target_bottom_fraction,
                args.preserve_footer_fraction, args.preserve_top_fraction, args.target_side_margin,
            )
            record.residual_detection_count = sum(
                item.selected and bool(np.any(polygon_pixels(mask.shape, item) & mask)) for item in residuals
            )
            if record.residual_detection_count:
                flags.append("suspected_residual_text")
        record.review_flags = "|".join(flags)
        record.status = "needs_review" if flags else "completed_pending_visual"
        result_image = restore_mode(result_rgb, original)
        out_w, out_h, out_format, changed, protected_changed, alpha_changed = save_png_checked(
            result_image, result_path, original, mask, args.overwrite, protected
        )
        record.output_width, record.output_height, record.output_format = out_w, out_h, out_format
        record.size_check = (out_w, out_h) == original.size
        record.outside_mask_changed_pixels = changed
        record.protected_changed_pixels = protected_changed
        record.alpha_changed_pixels = alpha_changed
        if not record.size_check or out_format != "PNG" or changed or protected_changed or alpha_changed:
            record.status = "failed_validation"
            record.error = (
                f"size_ok={record.size_check}, format={out_format}, outside_changed={changed}, "
                f"protected_changed={protected_changed}, alpha_changed={alpha_changed}"
            )
        save_png(
            make_comparison(original, mask, result_image, baseline_image if args.engine == "both" else None),
            comparison_path, args.overwrite,
        )
    except Exception as exc:  # Continue processing later samples.
        record.status = "failed"
        record.error = f"{type(exc).__name__}: {exc}"
        print(traceback.format_exc(), file=sys.stderr)
    record.total_seconds = time.perf_counter() - started_total
    record.process_rss_mb = round(psutil.Process().memory_info().rss / 1048576, 2)
    return record, comparison_path if record.status not in {"failed", "failed_validation"} else None


def write_csv(records: Iterable[Record], path: Path, overwrite: bool = False) -> None:
    rows = [asdict(record) for record in records]
    with artifact(path, overwrite=overwrite, encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(Record(filename="", sha256="")).keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("samples"))
    parser.add_argument("--output", type=Path, default=Path("outputs/phase1a1/PP_ZH"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/phase1a1/PP_ZH"))
    parser.add_argument("--engine", choices=("lama", "opencv", "ns", "both", "hybrid"), default="lama")
    parser.add_argument("--model", type=Path, default=Path("models/big-lama.pt"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--detection-scale", type=float, default=2.0)
    parser.add_argument("--target-bottom-fraction", type=float, default=0.45)
    parser.add_argument("--target-side-margin", type=float, default=0.0)
    parser.add_argument("--preserve-top-fraction", type=float, default=0.0)
    parser.add_argument(
        "--preserve-footer-fraction",
        type=float,
        default=0.11,
        help="Preserve OCR candidates whose centroid lies in this bottom footer fraction",
    )
    parser.add_argument("--dilation", type=int, default=2)
    parser.add_argument(
        "--mask-mode",
        choices=("foreground", "light", "contrast", "polygon"),
        default="foreground",
        help="Use light-glyph extraction inside OCR polygons, or fill each polygon completely",
    )
    parser.add_argument("--max-mask-ratio", type=float, default=0.25)
    parser.add_argument("--baseline-count", type=int, default=6)
    parser.add_argument("--skip-residual-check", action="store_true", help="Diagnostic runs only")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace local experiment artifacts")
    return parser


def main() -> int:
    return run(build_parser().parse_args())


def run(args: argparse.Namespace, *, ocr=None, lama=None, selected_names=None) -> int:
    if not (1.0 <= args.detection_scale <= 4.0):
        raise ValueError("--detection-scale must be between 1 and 4")
    if not (0.1 <= args.target_bottom_fraction <= 1.0):
        raise ValueError("--target-bottom-fraction must be between 0.1 and 1")
    if not (0.0 <= args.preserve_footer_fraction < args.target_bottom_fraction):
        raise ValueError("--preserve-footer-fraction must be nonnegative and smaller than target region")
    if not (0 <= args.dilation <= 10):
        raise ValueError("--dilation must be between 0 and 10")
    if not (0 <= args.preserve_top_fraction < 1 - args.preserve_footer_fraction):
        raise ValueError("Invalid protected top fraction")
    if not (0 <= args.target_side_margin < 0.5 and 0 < args.max_mask_ratio < 1):
        raise ValueError("Invalid side margin or mask area cap")
    args.input, args.output, args.report_dir = validate_run_paths(args.input, args.output, args.report_dir)
    for path in (args.output, args.report_dir):
        if path in {WORKSPACE / "outputs", WORKSPACE / "reports"} or any(
            path.is_relative_to(WORKSPACE / "outputs" / name)
            for name in ("results", "masks", "overlays", "comparisons", "baselines")
        ):
            raise ValueError("Phase 1A baseline artifacts are reserved")
    inputs = list_inputs(args.input)
    if selected_names is not None:
        inputs = [path for path in inputs if path.name in selected_names]
        if {path.name for path in inputs} != set(selected_names):
            raise ValueError("A diagnostic sample is absent")
    if len({path.stem.casefold() for path in inputs}) != len(inputs):
        raise ValueError("Input filename stems collide; run each source group separately")
    contact = args.output / "comparisons/contact_sheet.png"
    results_csv = args.report_dir / "results.csv"
    summary_path = args.report_dir / "run_summary.json"
    for path in (contact, results_csv, summary_path):
        check_destination(path, args.overwrite)
    output_paths = prepare_output_directories(args.output)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    print(f"[init] {len(inputs)} input(s); OCR=RapidOCR ONNX Runtime; engine={args.engine}")
    ocr_started = time.perf_counter()
    ocr_load_seconds = None
    if ocr is None:
        ocr = RapidOCR()
        ocr_load_seconds = time.perf_counter() - ocr_started
    lama_load_seconds = None
    if args.engine in {"lama", "both", "hybrid"}:
        if not args.model.is_file():
            raise FileNotFoundError(f"LaMa model missing: {args.model}")
        if lama is None:
            lama = LamaRunner(args.model, args.device)
            lama_load_seconds = lama.load_seconds
        print(f"[init] LaMa device={lama.device}; load={lama_load_seconds}")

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
    write_csv(records, results_csv, args.overwrite)
    save_contact_sheet(comparisons, contact, overwrite=args.overwrite)
    successful_times = [item.total_seconds for item in records if item.status not in {"failed", "failed_validation"}]
    status_counts: dict[str, int] = {}
    for record in records:
        status_counts[record.status] = status_counts.get(record.status, 0) + 1
    summary = {
        "input_count": len(inputs),
        "status_counts": status_counts,
        "ocr_load_seconds": ocr_load_seconds,
        "lama_load_seconds": lama_load_seconds,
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
    with artifact(summary_path, overwrite=args.overwrite, encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"[done] results={results_csv}; batch={batch_seconds:.3f}s; statuses={status_counts}")
    return 1 if any(item.status in {"failed", "failed_validation"} for item in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
