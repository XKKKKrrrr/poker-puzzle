"""批量运行原生求解器，并生成便于人工检查的重排联系图。"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def solve_one(mode: str, source: Path, output: Path) -> dict[str, Any]:
    if mode == "w":
        from puzzle_cv import solve_image

        result = solve_image(source, debug_image_path=output / f"{mode}_{source.stem}_debug.jpg")
    else:
        from poker_cv import solve_poker_image

        result = solve_poker_image(source, debug_image_path=output / f"{mode}_{source.stem}_debug.jpg")
    (output / f"{mode}_{source.stem}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    solution = result.get("solution") or {}
    return {
        "mode": mode,
        "name": source.name,
        "ok": result.get("ok", False),
        "overlap": solution.get("overlap_area_mm2"),
        "rectangularity": solution.get("rectangularity"),
        "gap": solution.get("gap_area_mm2"),
    }


def build_contact_sheet(mode: str, sources: list[Path], output: Path) -> None:
    tiles: list[tuple[str, Image.Image]] = []
    for source in sources:
        debug_path = output / f"{mode}_{source.stem}_debug.jpg"
        if debug_path.exists():
            with Image.open(debug_path) as debug:
                panel_width = round(debug.height * 206.6 / 293.0)
                panel_left = debug.width - panel_width * 2
                rearranged = debug.crop(
                    (panel_left, round(debug.height * 0.55), panel_left + panel_width, debug.height)
                ).convert("RGB")
                rearranged.thumbnail((360, 240), Image.Resampling.LANCZOS)
                tile = rearranged.copy()
        else:
            tile = Image.new("RGB", (360, 218), (245, 245, 245))
            ImageDraw.Draw(tile).text((12, 12), "SOLVE FAILED", fill=(180, 0, 0))
        tiles.append((source.stem.removeprefix("IMG_"), tile))
    columns = 4
    cell_width, cell_height = 370, 270
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (label, tile) in enumerate(tiles):
        x = (index % columns) * cell_width
        y = (index // columns) * cell_height
        sheet.paste(tile, (x + (cell_width - tile.width) // 2, y + 22))
        draw.text((x + 8, y + 5), label, fill="black")
    sheet.save(output / f"{mode}_rearranged_contact.jpg", quality=94)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=ROOT / "dataset",
        help="包含 w、p、sp 子目录的测试集根目录",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "current")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--contacts-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = {
        mode: sorted((args.dataset_root / mode).glob("*.jpg"))
        for mode in ("w", "p", "sp")
    }
    if not any(datasets.values()):
        parser.error(f"测试集中没有 JPG 图片：{args.dataset_root}")
    results = []
    if not args.contacts_only:
        futures = []
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
            for mode, sources in datasets.items():
                for source in sources:
                    futures.append(executor.submit(solve_one, mode, source, args.output))
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.contacts_only:
        summary_path = args.output / "summary.json"
        if summary_path.exists():
            results = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            for mode, sources in datasets.items():
                for source in sources:
                    result = json.loads((args.output / f"{mode}_{source.stem}.json").read_text(encoding="utf-8"))
                    solution = result.get("solution") or {}
                    results.append({
                        "mode": mode,
                        "name": source.name,
                        "ok": result.get("ok", False),
                        "overlap": solution.get("overlap_area_mm2"),
                        "rectangularity": solution.get("rectangularity"),
                        "gap": solution.get("gap_area_mm2"),
                    })
            results.sort(key=lambda item: (item["mode"], item["name"]))
            summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        results.sort(key=lambda item: (item["mode"], item["name"]))
        (args.output / "summary.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    for mode, sources in datasets.items():
        build_contact_sheet(mode, sources, args.output)
    return 0 if all(item["ok"] and (item["overlap"] or 0.0) <= 1e-4 for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
