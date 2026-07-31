"""扑克碎片原生求解器的 Python API 和命令行入口。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from puzzle_cv import DEFAULT_BOARD_HEIGHT_MM, DEFAULT_BOARD_WIDTH_MM, run_cli, solve_jpeg


def solve_poker_image(
    source_path: str | Path,
    *,
    solve: bool = True,
    strict_quality: bool = True,
    debug_image_path: str | Path | None = None,
    board_width_mm: float = DEFAULT_BOARD_WIDTH_MM,
    board_height_mm: float = DEFAULT_BOARD_HEIGHT_MM,
) -> dict[str, Any]:
    """读取扑克碎片图片，并调用与白纸模式共用的原生 C ABI。"""
    return solve_jpeg(
        Path(source_path).read_bytes(),
        mode="poker",
        solve=solve,
        strict_quality=strict_quality,
        debug_image_path=debug_image_path,
        board_width_mm=board_width_mm,
        board_height_mm=board_height_mm,
    )


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli("poker", argv)


if __name__ == "__main__":
    raise SystemExit(main())
