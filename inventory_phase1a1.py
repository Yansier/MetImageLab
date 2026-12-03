"""Read local headers/pixels for inventory, with optional small layout previews."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from path_safety import SOURCE_ROOT, WORKSPACE, artifact, save_png

REPORTS = WORKSPACE / "reports/phase1a1"
OUTPUTS = WORKSPACE / "outputs/phase1a1"
IMAGE_SUFFIXES = {".webp", ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff", ".tif", ".avif"}


def inventory():
    groups, entries = {}, []
    names = defaultdict(list)
    for group in sorted(SOURCE_ROOT.iterdir()):
        if not group.is_dir():
            continue
        formats, sizes, modes = Counter(), Counter(), Counter()
        nonimage, transparent, errors, included, dirs = Counter(), 0, [], [], []
        for path in sorted(group.iterdir()):
            if not path.is_file():
                dirs.append(path.name)
                continue
            metadata = path.stat()
            entries.append((str(path.relative_to(SOURCE_ROOT)), metadata.st_size, metadata.st_mtime_ns))
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                nonimage[path.suffix.lower() or "(none)"] += 1
                continue
            names[path.name.casefold()].append(str(path.relative_to(SOURCE_ROOT)))
            try:
                with Image.open(path) as im:
                    im.load()
                    formats[im.format] += 1
                    sizes[f"{im.width}x{im.height}"] += 1
                    modes[im.mode] += 1
                    if "A" in im.getbands() or "transparency" in im.info:
                        transparent += im.convert("RGBA").getchannel("A").getextrema()[0] < 255
                included.append(path)
            except (OSError, ValueError) as exc:
                errors.append({"name": path.name, "error": str(exc)})
        groups[group.name] = {
            "image_count": len(included) + len(errors), "decoded": len(included),
            "formats": dict(formats), "sizes": dict(sizes), "modes": dict(modes),
            "transparent": transparent, "nonimage_count": sum(nonimage.values()),
            "nonimage_types": dict(nonimage), "decode_errors": errors, "nested_entries": dirs,
            "previews": included,
        }
    collisions = {name: paths for name, paths in names.items() if len(paths) > 1}
    return groups, entries, collisions


def source_metadata():
    entries = []
    for group in sorted(SOURCE_ROOT.iterdir()):
        if group.is_dir():
            for path in sorted(group.iterdir()):
                if path.is_file():
                    metadata = path.stat()
                    entries.append((str(path.relative_to(SOURCE_ROOT)), metadata.st_size, metadata.st_mtime_ns))
    return entries


def sheet(paths: list[Path], path: Path, columns: int = 4) -> None:
    width, height = 222, 320
    canvas = Image.new("RGB", (columns * width, ((len(paths) + columns - 1) // columns) * height), "#24272d")
    draw = ImageDraw.Draw(canvas)
    for index, source in enumerate(paths):
        x, y = (index % columns) * width, (index // columns) * height
        with Image.open(source) as image:
            panel = image.convert("RGBA")
            panel.thumbnail((width, height - 24), Image.Resampling.LANCZOS)
        canvas.paste(panel, (x + (width - panel.width) // 2, y + 22), panel)
        draw.text((x + 3, y + 4), source.name[:33], fill="white")
    save_png(canvas, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-metadata", action="store_true")
    parser.add_argument("--preview-count", type=int, default=12, choices=range(2, 21))
    args = parser.parse_args()
    if args.verify_metadata:
        with (REPORTS / "source_metadata.csv").open(encoding="utf-8", newline="") as handle:
            before = list(csv.reader(handle))[1:]
        entries = source_metadata()
        unchanged = before == [[str(field) for field in row] for row in entries]
        print(f"{len(entries)} source entries checked; metadata unchanged={unchanged}")
        return 0 if unchanged else 1
    groups, entries, collisions = inventory()
    for name, group in groups.items():
        paths = group.pop("previews")
        if name != "PP_ZH" and paths:
            count = min(args.preview_count, len(paths))
            indices = [round(i * (len(paths) - 1) / max(1, count - 1)) for i in range(count)]
            sheet([paths[i] for i in indices], OUTPUTS / name / "layout_preview.png")
            group["preview_files"] = [paths[i].name for i in indices]
    with artifact(REPORTS / "inventory.json", encoding="utf-8") as handle:
        json.dump({"groups": groups, "same_name": collisions}, handle, ensure_ascii=False, indent=2)
    with artifact(REPORTS / "source_metadata.csv", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("relative_path", "size_bytes", "mtime_ns"))
        writer.writerows(entries)
    for name, group in groups.items():
        print(name, group["image_count"], group["formats"], group["sizes"], group["transparent"], flush=True)
    print(f"{len(collisions)} duplicate names")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
