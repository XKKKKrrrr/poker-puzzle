#include "core.hpp"
#include "puzzle_native.h"

// C ABI 实现：校验输入、解析 JSON 选项、分派求解器并管理跨语言缓冲区。

#include <cstdlib>
#include <cstring>

namespace puzzle {

Options parse_options(const char* text) {
    Options options;
    const json input = text && *text ? json::parse(text) : json::object();
    options.mode = input.value("mode", options.mode);
    options.solve = input.value("solve", options.solve);
    options.strict_quality = input.value("strict_quality", options.strict_quality);
    options.debug = input.value("debug", options.debug);
    options.board_width_mm = input.value("board_width_mm", options.board_width_mm);
    options.board_height_mm = input.value("board_height_mm", options.board_height_mm);
    options.white_time_limit_ms = std::clamp(input.value("white_time_limit_ms", options.white_time_limit_ms), 200, 120000);
    options.poker_time_limit_ms = std::clamp(input.value("poker_time_limit_ms", options.poker_time_limit_ms), 500, 120000);
    options.debug_candidate_rank = std::max(0, input.value("debug_candidate_rank", options.debug_candidate_rank));
    if (options.mode != "white" && options.mode != "poker") throw VisionFailure("IMAGE_INVALID", "mode must be white or poker");
    return options;
}

}  // namespace puzzle

namespace {

bool copy_buffer(const unsigned char* source, size_t size, PuzzleBuffer* destination) {
    if (!destination) return false;
    destination->data = nullptr;
    destination->size = 0;
    if (!size) return true;
    auto* memory = static_cast<unsigned char*>(std::malloc(size));
    if (!memory) return false;
    std::memcpy(memory, source, size);
    destination->data = memory;
    destination->size = size;
    return true;
}

bool copy_text(const std::string& text, PuzzleBuffer* destination) {
    return copy_buffer(reinterpret_cast<const unsigned char*>(text.data()), text.size(), destination);
}

puzzle::json failure_json(const puzzle::VisionFailure& error, double elapsed_ms) {
    return {
        {"version", "2.0"},
        {"ok", false},
        {"source", "<encoded-image>"},
        {"elapsed_ms", elapsed_ms},
        {"error", {{"code", error.code}, {"message", error.what()}}},
        {"diagnostics", error.diagnostics},
    };
}

}  // namespace

extern "C" {

int puzzle_solve(const unsigned char* image_data, size_t image_size, const char* options_json, PuzzleBuffer* result_json, PuzzleBuffer* debug_jpeg) {
    if (result_json) *result_json = {};
    if (debug_jpeg) *debug_jpeg = {};
    if (!image_data || !image_size || !result_json || !debug_jpeg) return -1;
    const auto started = puzzle::Clock::now();
    try {
        const puzzle::Options options = puzzle::parse_options(options_json);
        const std::vector<unsigned char> encoded(image_data, image_data + image_size);
        const cv::Mat image = cv::imdecode(encoded, cv::IMREAD_COLOR);
        if (image.empty()) throw puzzle::VisionFailure("IMAGE_INVALID", "Unable to decode JPG or PNG bytes");
        puzzle::SolveOutput output = options.mode == "poker" ? puzzle::solve_poker(image, options) : puzzle::solve_white(image, options);
        const std::string text = output.result.dump(2);
        if (!copy_text(text, result_json)) return -2;
        if (!output.debug_image.empty()) {
            std::vector<unsigned char> debug;
            if (!cv::imencode(".jpg", output.debug_image, debug, {cv::IMWRITE_JPEG_QUALITY, 94})) {
                puzzle_free_buffer(result_json);
                return -3;
            }
            if (!copy_buffer(debug.data(), debug.size(), debug_jpeg)) {
                puzzle_free_buffer(result_json);
                return -2;
            }
        }
        return 0;
    } catch (const puzzle::VisionFailure& error) {
        const double elapsed = std::chrono::duration<double, std::milli>(puzzle::Clock::now() - started).count();
        return copy_text(failure_json(error, elapsed).dump(2), result_json) ? 0 : -2;
    } catch (const std::exception&) {
        return -4;
    }
}

void puzzle_free_buffer(PuzzleBuffer* buffer) {
    if (!buffer) return;
    std::free(buffer->data);
    buffer->data = nullptr;
    buffer->size = 0;
}

const char* puzzle_native_version(void) {
    return "0.1.0";
}

}  // extern "C"
