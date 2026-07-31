#include "puzzle_native.h"
#include "core.hpp"

// 原生烟雾测试：验证 C ABI、非法输入处理和长边 T 形拼接搜索。

#include <cassert>
#include <chrono>
#include <cstring>
#include <vector>

namespace puzzle {

double poker_edge_texture_error(const Piece&, size_t, const Piece&, size_t) {
    return 0.0;
}

std::vector<double> poker_edge_texture_offsets(const Piece&, size_t, const Piece&, size_t, int) {
    return {};
}

double poker_placed_edge_texture_error(
    const Piece&,
    size_t,
    const Placement&,
    const Piece&,
    size_t,
    const Placement&
) {
    return 0.30;
}

}  // namespace puzzle

namespace {

puzzle::Piece rectangle_piece(const char* id, double width, double height) {
    puzzle::Piece piece;
    piece.id = id;
    piece.vertices = {
        {-static_cast<float>(width / 2.0), -static_cast<float>(height / 2.0)},
        {static_cast<float>(width / 2.0), -static_cast<float>(height / 2.0)},
        {static_cast<float>(width / 2.0), static_cast<float>(height / 2.0)},
        {-static_cast<float>(width / 2.0), static_cast<float>(height / 2.0)},
    };
    piece.area = width * height;
    return piece;
}

void assert_long_edge_interval_coverage(double width, double height, bool poker) {
    const double half_height = height / 2.0;
    std::vector<puzzle::Piece> pieces = {
        rectangle_piece("long", width, half_height),
        rectangle_piece("short-a", width * 0.23, half_height),
        rectangle_piece("short-b", width * 0.31, half_height),
        rectangle_piece("short-c", width * 0.46, half_height),
    };
    const auto candidates = puzzle::generate_constraint_candidates(pieces, poker, puzzle::Clock::now() + std::chrono::seconds(8), 32);
    assert(!candidates.empty());
    bool found_complete_rectangle = false;
    for (const auto& candidate : candidates) {
        found_complete_rectangle |= candidate.overlap <= puzzle::kOverlapToleranceMm2
            && candidate.rectangularity >= 0.995
            && candidate.gap <= 2.0;
    }
    assert(found_complete_rectangle);
}

}  // namespace

int main() {
    assert(std::strlen(puzzle_native_version()) > 0);
    PuzzleBuffer result{}, debug{};
    assert(puzzle_solve(nullptr, 0, "{}", &result, &debug) < 0);
    puzzle_free_buffer(&result);
    puzzle_free_buffer(&debug);

    assert_long_edge_interval_coverage(87.0, 56.5, true);
    assert_long_edge_interval_coverage(90.0, 50.0, false);

    return 0;
}
