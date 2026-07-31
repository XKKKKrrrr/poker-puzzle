import os
from pathlib import Path

import pytest

import poker_cv
import puzzle_cv


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(os.environ.get("PUZZLE_TEST_DATASET", ROOT / "dataset"))
WHITE = sorted((DATASET / "w").glob("*.jpg"))
POKER = sorted((DATASET / "p").glob("*.jpg"))
SPECIAL = sorted((DATASET / "sp").glob("*.jpg"))


@pytest.mark.parametrize("path", WHITE, ids=lambda path: path.stem)
def test_white_detection(path: Path) -> None:
    result = puzzle_cv.solve_image(path, solve=False)
    assert result["ok"] is True
    assert len(result["pieces"]) == 4
    assert sorted(piece["vertex_count"] for piece in result["pieces"]) == [3, 4, 4, 5]


@pytest.mark.parametrize("path", [*POKER, *SPECIAL], ids=lambda path: path.stem)
def test_poker_detection(path: Path) -> None:
    result = poker_cv.solve_poker_image(path, solve=False)
    assert result["ok"] is True
    assert 2 <= len(result["pieces"]) <= 4
    # 切缝可以终止于另一条切缝并形成真实凸顶点；检测器应保留这些事件，
    # 不能把轮廓强行简化成不准确的三至五边形。
    assert all(3 <= piece["vertex_count"] <= 8 for piece in result["pieces"])


def test_native_solve_writes_debug_image(tmp_path: Path) -> None:
    if not WHITE:
        pytest.skip("未提供白纸真实测试集")
    output = tmp_path / "debug.jpg"
    result = puzzle_cv.solve_image(WHITE[0], debug_image_path=output)
    assert result["ok"] is True
    assert result["solution"]["overlap_area_mm2"] <= 0.0001
    assert output.stat().st_size > 1000
