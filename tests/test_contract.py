import os
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(os.environ.get("PUZZLE_TEST_DATASET", ROOT / "dataset"))


def effective_lines(path: Path) -> int:
    return sum(bool(line.strip()) and not line.lstrip().startswith("#") for line in path.read_text(encoding="utf-8").splitlines())


def test_python_core_line_budget() -> None:
    assert effective_lines(ROOT / "puzzle_cv.py") + effective_lines(ROOT / "poker_cv.py") <= 1900
    assert len((ROOT / "native_loader.py").read_text(encoding="utf-8").splitlines()) <= 150


def test_no_general_feature_detector_or_heavy_python_geometry() -> None:
    production = "\n".join(path.read_text(encoding="utf-8") for path in [ROOT / "puzzle_cv.py", ROOT / "poker_cv.py", *sorted((ROOT / "native").rglob("*.cpp"))]).lower()
    assert "sift" not in production
    assert "orb_create" not in production
    assert "scipy" not in production
    assert "shapely" not in production


def test_dataset_inventory() -> None:
    if not DATASET.exists():
        pytest.skip("未提供真实测试集")
    assert list((DATASET / "w").glob("*.jpg"))
    assert list((DATASET / "p").glob("*.jpg"))
    assert list((DATASET / "sp").glob("*.jpg"))
