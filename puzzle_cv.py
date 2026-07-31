"""白纸碎片原生求解器的 Python API 和命令行入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from native_loader import get_engine


DEFAULT_BOARD_WIDTH_MM = 206.6
DEFAULT_BOARD_HEIGHT_MM = 293.0


def solve_jpeg(
    image: bytes,
    *,
    mode: str = "white",
    solve: bool = True,
    strict_quality: bool = True,
    debug_image_path: str | Path | None = None,
    board_width_mm: float = DEFAULT_BOARD_WIDTH_MM,
    board_height_mm: float = DEFAULT_BOARD_HEIGHT_MM,
    time_limit_ms: int | None = None,
) -> dict[str, Any]:
    """求解已经编码的 JPG/PNG 字节，可通过 solve=False 只执行检测。"""
    options = {
        "mode": mode,
        "solve": solve,
        "strict_quality": strict_quality,
        "debug": debug_image_path is not None,
        "board_width_mm": board_width_mm,
        "board_height_mm": board_height_mm,
    }
    if time_limit_ms is not None:
        options["poker_time_limit_ms" if mode == "poker" else "white_time_limit_ms"] = time_limit_ms
    result, debug = get_engine().solve(image, options)
    if debug_image_path is not None and debug is not None:
        path = Path(debug_image_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(debug)
    return result


def solve_image(
    source_path: str | Path,
    *,
    solve: bool = True,
    strict_quality: bool = True,
    debug_image_path: str | Path | None = None,
    board_width_mm: float = DEFAULT_BOARD_WIDTH_MM,
    board_height_mm: float = DEFAULT_BOARD_HEIGHT_MM,
) -> dict[str, Any]:
    """从磁盘读取单张图片并执行白纸碎片检测或重排。"""
    return solve_jpeg(
        Path(source_path).read_bytes(),
        solve=solve,
        strict_quality=strict_quality,
        debug_image_path=debug_image_path,
        board_width_mm=board_width_mm,
        board_height_mm=board_height_mm,
    )


def _write_result(result: dict[str, Any], output: str | Path | None) -> None:
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")


def run_cli(mode: str, argv: Sequence[str] | None = None) -> int:
    """白纸和扑克入口共用的 detect/solve 命令行协议。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("solve", "detect"))
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument("--debug-image")
    parser.add_argument("--allow-low-quality", action="store_true")
    parser.add_argument("--board-width-mm", type=float, default=DEFAULT_BOARD_WIDTH_MM)
    parser.add_argument("--board-height-mm", type=float, default=DEFAULT_BOARD_HEIGHT_MM)
    args = parser.parse_args(argv)
    result = solve_jpeg(
        Path(args.input).read_bytes(),
        mode=mode,
        solve=args.command == "solve",
        strict_quality=not args.allow_low_quality,
        debug_image_path=args.debug_image,
        board_width_mm=args.board_width_mm,
        board_height_mm=args.board_height_mm,
    )
    _write_result(result, args.output)
    return 0 if result.get("ok") else 2


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli("white", argv)


if __name__ == "__main__":
    raise SystemExit(main())
