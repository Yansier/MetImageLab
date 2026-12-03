"""Read-only EN inventory and local layout previews."""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from inventory_phase1a1 import IMAGE_SUFFIXES, sheet
from path_safety import EN_SOURCE_ROOT, SOURCE_ROOT, WORKSPACE, artifact

REPORTS = WORKSPACE / "reports/phase1a3"
OUTPUTS = WORKSPACE / "outputs/phase1a3"
SEED = 2026120303


def source_metadata():
    return [
        [locale, str(p.relative_to(root)), meta.st_size, meta.st_mtime_ns]
        for locale, root in (("en", EN_SOURCE_ROOT), ("zh", SOURCE_ROOT))
        for group in sorted(root.iterdir()) if group.is_dir()
        for p in sorted(group.iterdir()) if p.is_file()
        for meta in [p.stat()]
    ]


def inventory():
    summaries = {}
    same_names = defaultdict(list)
    before = source_metadata()
    rng = random.Random(SEED)
    for folder in sorted(EN_SOURCE_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        group = folder.name
        counterpart = SOURCE_ROOT / ("PP_ZH" if group == "PRAGMATICPLAY" else group)
        zh_names = {p.name.casefold(): p for p in counterpart.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES} if counterpart.is_dir() else {}
        en_paths = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                          key=lambda p: p.name.casefold())
        formats, sizes, patterns = Counter(), Counter(), Counter()
        errors, transparent, matches, valid = [], [], [], []
        stems = defaultdict(list)
        for path in en_paths:
            same_names[path.name.casefold()].append(f"{group}/{path.name}")
            stems[path.stem.casefold()].append(path.name)
            prefix = re.match(r"[a-z]+", path.stem.casefold())
            patterns[prefix[0] if prefix else "(no letter prefix)"] += 1
            try:
                with Image.open(path) as image:
                    image.load()
                    formats[image.format] += 1
                    sizes[f"{image.width}x{image.height}"] += 1
                    if "A" in image.getbands() or "transparency" in image.info:
                        if image.convert("RGBA").getchannel("A").getextrema()[0] < 255:
                            transparent.append(path.name)
                    valid.append(path)
            except (OSError, ValueError) as exc:
                errors.append({"filename": path.name, "error": str(exc)})
            if path.name.casefold() in zh_names:
                matches.append(path.name)
        paired = {name.casefold() for name in matches}
        previews = sorted(rng.sample(valid, min(12, len(valid))))
        if group == "PG" and folder / "pg65.webp" in valid:
            previews = [p for p in previews if p.name != "pg65.webp"][:11] + [folder / "pg65.webp"]
        summaries[group] = {
            "image_count": len(en_paths), "formats": dict(formats), "sizes": dict(sizes),
            "prefix_counts": dict(patterns),
            "numeric_after_prefix_count": sum(bool(re.fullmatch(r"[a-z]+[0-9]+", p.stem, re.I)) for p in en_paths),
            "stem_conflicts": {name: paths for name, paths in stems.items() if len(paths) > 1},
            "transparent": transparent, "decode_errors": errors, "zh_directory": counterpart.name,
            "zh_image_count": len(zh_names), "same_filename_count": len(matches),
            "en_only": [p.name for p in en_paths if p.name.casefold() not in paired],
            "zh_only": [p.name for key, p in sorted(zh_names.items()) if key not in paired],
            "same_filename": matches, "preview_names": [p.name for p in previews],
        }
        for offset in range(0, len(previews), 6):
            sheet(previews[offset:offset + 6], OUTPUTS / "layout_previews" / f"{group}_{offset // 6 + 1}.png", 3)
        print(group, len(en_paths), dict(sizes), "ZH matches", len(matches), flush=True)
    with artifact(REPORTS / "inventory.json", encoding="utf-8") as handle:
        json.dump({"groups": summaries, "duplicate_names": {k: v for k, v in same_names.items() if len(v) > 1}},
                  handle, ensure_ascii=False, indent=2)
    with artifact(REPORTS / "source_metadata_before.json", encoding="utf-8") as handle:
        json.dump(before, handle, indent=2)


if __name__ == "__main__":
    inventory()
