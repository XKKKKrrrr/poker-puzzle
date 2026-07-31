"""平台无关的 ctypes 桥接层：把 Python 调用转成原生拼图 C ABI。"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent


class NativeError(RuntimeError):
    """原生库加载或 C ABI 调用失败。"""

    pass


class _Buffer(ctypes.Structure):
    _fields_ = [("data", ctypes.POINTER(ctypes.c_ubyte)), ("size", ctypes.c_size_t)]


def _library_candidates() -> list[Path]:
    """按安装目录、构建目录和当前目录的顺序查找动态库。"""
    name = "puzzle_native.dll" if os.name == "nt" else "libpuzzle_native.so"
    return [
        ROOT / "staging" / name,
        ROOT / "build" / name,
        ROOT / "build" / "Release" / name,
        ROOT / name,
    ]


class NativeEngine:
    """管理动态库生命周期，并负责 JSON 与二进制缓冲区转换。"""

    def __init__(self, library_path: str | Path | None = None):
        candidates = [Path(library_path)] if library_path else _library_candidates()
        path = next((item for item in candidates if item.exists()), None)
        if path is None:
            searched = ", ".join(str(item) for item in candidates)
            raise NativeError(f"puzzle_native library not found; searched: {searched}")
        if os.name == "nt":
            os.add_dll_directory(str(path.parent))
            runtime = ROOT / "staging"
            if runtime.exists():
                os.add_dll_directory(str(runtime))
        self.library = ctypes.CDLL(str(path))
        self.library.puzzle_solve.argtypes = [
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.POINTER(_Buffer),
            ctypes.POINTER(_Buffer),
        ]
        self.library.puzzle_solve.restype = ctypes.c_int
        self.library.puzzle_free_buffer.argtypes = [ctypes.POINTER(_Buffer)]
        self.library.puzzle_native_version.restype = ctypes.c_char_p

    @property
    def version(self) -> str:
        return self.library.puzzle_native_version().decode("ascii")

    def solve(self, image: bytes, options: dict[str, Any]) -> tuple[dict[str, Any], bytes | None]:
        """调用一次原生求解；返回结果 JSON 和可选的 JPEG 调试图。"""
        if not image:
            raise NativeError("encoded image is empty")
        source = (ctypes.c_ubyte * len(image)).from_buffer_copy(image)
        result_buffer, debug_buffer = _Buffer(), _Buffer()
        encoded_options = json.dumps(options, ensure_ascii=True).encode("utf-8")
        status = self.library.puzzle_solve(
            source,
            len(image),
            encoded_options,
            ctypes.byref(result_buffer),
            ctypes.byref(debug_buffer),
        )
        try:
            if status != 0:
                raise NativeError(f"puzzle_native failed with ABI status {status}")
            result = json.loads(ctypes.string_at(result_buffer.data, result_buffer.size))
            debug = ctypes.string_at(debug_buffer.data, debug_buffer.size) if debug_buffer.size else None
            return result, debug
        finally:
            # 输出缓冲区由 C++ 分配，所有返回路径都必须交还给原生库释放。
            self.library.puzzle_free_buffer(ctypes.byref(result_buffer))
            self.library.puzzle_free_buffer(ctypes.byref(debug_buffer))


_ENGINE: NativeEngine | None = None


def get_engine() -> NativeEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = NativeEngine()
    return _ENGINE


if __name__ == "__main__":
    try:
        print(get_engine().version)
    except NativeError as error:
        print(error, file=sys.stderr)
        raise SystemExit(2)
