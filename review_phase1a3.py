"""Assemble Phase 1A.3 review panels and a mapping with separate visual verdicts."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiment_phase1a1 import panel_grid
from experiment_phase1a2 import read_csv, write_json
from inventory_phase1a3 import OUTPUTS, REPORTS
from path_safety import EN_SOURCE_ROOT, SOURCE_ROOT, save_png
from phase1a3 import SAMPLES, write_mapping


def locale_comparison():
    pairs = [
        ("PG", "PG", "pg65.webp"),
        ("JDB", "JDB", "jdb14097.webp"),
        ("PRAGMATICPLAY", "PP_ZH", "ppvswaysdogs.webp"),
    ]
    checks = []
    for en_group, zh_group, name in pairs:
        en, zh = EN_SOURCE_ROOT / en_group / name, SOURCE_ROOT / zh_group / name
        with Image.open(en) as eng, Image.open(zh) as cn:
            sizes = [eng.size, cn.size]
            difference = (float(np.count_nonzero(np.any(np.asarray(eng.convert("RGBA")) !=
                          np.asarray(cn.convert("RGBA")), axis=2)) / (eng.width * eng.height))
                          if eng.size == cn.size else None)
        checks.append({"en": f"{en_group}/{name}", "zh": f"{zh_group}/{name}",
                       "size_en": sizes[0], "size_zh": sizes[1], "pixel_difference_ratio_rgba": difference})
        if sizes[0] == sizes[1]:
            panel_grid([("English", en), ("Chinese", zh)], OUTPUTS / "locale" / f"{Path(name).stem}.png", 2)
    variants = [
        ("PG_MAHJONG", "PG", "pg65.webp", "pg74.webp"),
        ("PP_888_GOLD", "PRAGMATICPLAY", "ppcs5triple8gold.webp", "ppvs5triple8gold.webp"),
        ("PP_GOLD_PARTY", "PRAGMATICPLAY", "ppvs25goldparty.webp", "ppvs25goldpartya.webp"),
    ]
    for label, group, first, second in variants:
        # Native-size display, even if the records use different resolutions.
        paths = [EN_SOURCE_ROOT / group / name for name in (first, second)]
        with Image.open(paths[0]) as image:
            left = image.convert("RGB")
        with Image.open(paths[1]) as image:
            right = image.convert("RGB")
        canvas = Image.new("RGB", (left.width + right.width, 24 + max(left.height, right.height)), "white")
        draw = ImageDraw.Draw(canvas)
        for x, image, name in [(0, left, first), (left.width, right, second)]:
            canvas.paste(image, (x, 24))
            draw.text((x+4, 4), name, fill="black")
        save_png(canvas, OUTPUTS / "locale" / f"{label}.png")
    write_json(REPORTS / "locale_comparison.json", checks)


def assemble_reviews():
    assessments = {
        (row["stage"], row["group"], row["filename"]): row
        for row in read_csv(REPORTS / "visual_review.csv")
    }
    rows = []
    for stage in ("diagnostic", "independent"):
        for row in read_csv(REPORTS / stage / "filename_mapping.csv"):
            group, filename = row["group"], row["original_filename"]
            assessment = assessments.pop((stage, group, filename))
            row.update(visual_expected_title=assessment["visible_title"], naming_assessment=assessment["naming"],
                       repair_assessment=assessment["repair"], visual_note=assessment["note"],
                       combined_candidate=str(assessment["naming"] == "correct" and assessment["repair"] == "candidate"))
            rows.append(row)
            if row["combined_candidate"] == "True" or not row["output_relative_path"]:
                continue
            stem = Path(filename).stem
            root = OUTPUTS / stage
            panel_grid([
                ("Original", SAMPLES / stage / group / filename),
                ("OCR and guard", root / "overlays" / group / f"{stem}_overlay.png"),
                ("Mask", root / "masks" / group / f"{stem}_mask.png"),
                ("Result", OUTPUTS / row["output_relative_path"]),
            ], OUTPUTS / "issue_reviews" / stage / group / f"{stem}_review.png", 4)
    if assessments:
        raise ValueError("Unexpected visual review rows")
    write_mapping(REPORTS / "filename_mapping.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"locales": locale_comparison, "assemble": assemble_reviews}
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()
