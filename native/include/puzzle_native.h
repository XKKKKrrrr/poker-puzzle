#ifndef PUZZLE_NATIVE_H
#define PUZZLE_NATIVE_H

// 对外稳定 C ABI。调用者不需要了解 C++ 类型或 OpenCV 数据结构。

#include <stddef.h>

#if defined(_WIN32)
#if defined(PUZZLE_NATIVE_BUILD)
#define PUZZLE_API __declspec(dllexport)
#else
#define PUZZLE_API __declspec(dllimport)
#endif
#else
#define PUZZLE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PuzzleBuffer {
    unsigned char* data;
    size_t size;
} PuzzleBuffer;

// image_data 是完整的 JPG/PNG 字节；options_json 控制模式、限时和调试输出。
// result_json 与 debug_jpeg 的内存由库分配，调用者必须使用 puzzle_free_buffer 释放。
PUZZLE_API int puzzle_solve(
    const unsigned char* image_data,
    size_t image_size,
    const char* options_json,
    PuzzleBuffer* result_json,
    PuzzleBuffer* debug_jpeg
);

PUZZLE_API void puzzle_free_buffer(PuzzleBuffer* buffer);
PUZZLE_API const char* puzzle_native_version(void);

#ifdef __cplusplus
}
#endif

#endif
