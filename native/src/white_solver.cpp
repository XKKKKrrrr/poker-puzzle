#include "core.hpp"

// 白纸模式求解流程：板面矫正、碎片检测、几何候选生成与严格验收。

#include <algorithm>
#include <iterator>

namespace puzzle {
namespace {

json point_json(cv::Point2f point, int digits = 3) {
    const double scale = std::pow(10.0, digits);
    return {std::round(point.x * scale) / scale, std::round(point.y * scale) / scale};
}

json polygon_json(const std::vector<cv::Point2f>& polygon) {
    json result = json::array();
    for (const auto& point : polygon) result.push_back(point_json(point));
    return result;
}

}  // namespace

json build_result(const Board& board, const std::vector<Piece>& pieces, const std::optional<Candidate>& solution, const Options& options, const json& diagnostics, double elapsed_ms) {
    json corners = json::array();
    for (const auto& point : board.corners_source) corners.push_back(point_json(point, 2));
    json homography = json::array();
    for (int row = 0; row < board.homography.rows; ++row) {
        json values = json::array();
        for (int column = 0; column < board.homography.cols; ++column) values.push_back(board.homography.at<double>(row, column));
        homography.push_back(std::move(values));
    }
    json result = {
        {"version", "2.0"},
        {"ok", true},
        {"source", "<encoded-image>"},
        {"elapsed_ms", elapsed_ms},
        {"detector", options.mode == "poker" ? "embedded_poker_cv" : "embedded_puzzle_cv"},
        {"board", {{"corners_px", corners}, {"homography", homography}, {"width_mm", board.width_mm}, {"height_mm", board.height_mm}, {"rotated_180", board.rotated_180}}},
        {"pieces", json::array()},
        {"diagnostics", diagnostics},
    };
    for (const auto& piece : pieces) {
        result["pieces"].push_back({
            {"id", piece.id},
            {"polygon_mm", polygon_json(piece.vertices)},
            {"centroid_mm", point_json(piece.centroid)},
            {"angle_rad", piece.angle},
            {"pickup_mm", point_json(piece.pickup)},
            {"vertex_count", piece.vertices.size()},
            {"area_mm2", piece.area},
            {"confidence", piece.confidence},
            {"contour_source", options.mode == "poker" ? "card" : "paper"},
        });
    }
    if (solution) {
        json placements = json::array();
        for (const auto& placement : solution->placements) {
            const Piece& piece = pieces[placement.piece_index];
            const cv::Point2f target_centroid = polygon_centroid(placement.vertices);
            placements.push_back({
                {"piece_id", piece.id},
                {"target_polygon_mm", polygon_json(placement.vertices)},
                {"target_centroid_mm", point_json(target_centroid)},
                {"target_angle_rad", placement.angle},
                {"rotation_rad", normalize_angle(placement.angle - piece.angle)},
                {"translation_mm", point_json(placement.translation)},
            });
        }
        json adjacent = json::array();
        for (auto [first, second] : solution->adjacency) adjacent.push_back({{"piece_ids", {pieces[first].id, pieces[second].id}}});
        result["solution"] = {
            {"solver_method", options.mode == "poker" ? "rigid_geometry_seam_texture_cpp" : "rigid_rectangle_constraints_cpp"},
            {"dimension_basis", options.mode == "poker" ? "card" : "paper"},
            {"target_width_mm", solution->width},
            {"target_height_mm", solution->height},
            {"target_center_mm", {0.0, -90.0}},
            {"placements", placements},
            {"rectangularity", solution->rectangularity},
            {"overlap_area_mm2", solution->overlap},
            {"max_corresponding_vertex_distance_mm", solution->max_vertex_gap},
            {"adjacent_pairs", adjacent},
            {"gap_area_mm2", solution->gap},
            {"shared_boundary_mm", solution->shared},
            {"geometry_score", solution->geometry_score},
            {"texture_score", solution->texture_score},
            {"seam_error", solution->seam_error},
            {"signature_error", solution->signature_error},
            {"contour_error", solution->contour_error},
            {"contour_support_mm", solution->contour_support},
            {"texture_information", solution->texture_information},
            {"symmetry_error", solution->symmetry_error},
            {"hole_ratio", solution->hole_ratio},
            {"total_score", solution->total_score},
        };
    }
    return result;
}

SolveOutput solve_white(const cv::Mat& image, const Options& options) {
    const auto started = Clock::now();
    json timings;
    auto stage = Clock::now();
    Board board = prepare_board(image, options);
    timings["board"] = std::chrono::duration<double, std::milli>(Clock::now() - stage).count();
    stage = Clock::now();
    std::vector<Piece> pieces = detect_pieces(board, false);
    timings["detection"] = std::chrono::duration<double, std::milli>(Clock::now() - stage).count();
    std::optional<Candidate> solution;
    if (options.solve) {
        stage = Clock::now();
        const auto deadline = started + std::chrono::milliseconds(options.white_time_limit_ms);
        const auto topology_deadline = deadline - std::chrono::milliseconds(500);
        std::vector<Candidate> candidates;
        json topology_failure;
        const auto constraint_deadline = std::min(topology_deadline, Clock::now() + std::chrono::milliseconds(std::max(400, options.white_time_limit_ms / 12)));
        candidates = generate_constraint_candidates(pieces, false, constraint_deadline, 24);
        if (candidates.empty() && Clock::now() < topology_deadline) {
            const auto dense_deadline = std::min(topology_deadline, Clock::now() + std::chrono::milliseconds(std::max(400, options.white_time_limit_ms / 12)));
            candidates = generate_constraint_candidates(pieces, false, dense_deadline, 24, true);
        }
        try {
            auto beam_candidates = generate_candidates(pieces, false, topology_deadline, 24, 2048);
            candidates.insert(candidates.end(), std::make_move_iterator(beam_candidates.begin()), std::make_move_iterator(beam_candidates.end()));
        } catch (const VisionFailure& failure) {
            if (failure.code != "NO_RECTANGLE_SOLUTION") throw;
            topology_failure = failure.diagnostics;
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) { return first.geometry_score < second.geometry_score; });
        if (candidates.size() > 24) candidates.resize(24);
        if (candidates.empty() && Clock::now() < deadline) candidates = generate_boundary_candidates(pieces, false, deadline, 24);
        if (candidates.empty()) throw VisionFailure("NO_RECTANGLE_SOLUTION", "No rigid rectangle candidate satisfied the geometry constraints", {{"timed_out", Clock::now() >= deadline}, {"topology_search", topology_failure}});
        timings["geometry"] = std::chrono::duration<double, std::milli>(Clock::now() - stage).count();
        solution = candidates.front();
    }
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    json diagnostics = {{"backend", "native-cpp"}, {"geometry_scale_px_per_mm", board.geometry_scale}, {"texture_scale_px_per_mm", board.texture_scale}, {"stage_timings_ms", timings}, {"high_resolution_retry", board.high_resolution_retry}, {"input_overlap_detected", board.input_overlap_detected}, {"recovered_occluded_pieces", board.recovered_occluded_pieces}, {"timed_out", elapsed > options.white_time_limit_ms}};
    if (solution) diagnostics["peak_candidate_count"] = solution->peak_candidates;
    SolveOutput output;
    output.result = build_result(board, pieces, solution, options, diagnostics, elapsed);
    if (options.debug) output.debug_image = draw_debug(board, pieces, solution, false);
    return output;
}

}  // namespace puzzle
