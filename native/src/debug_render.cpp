#include "core.hpp"

// 将板面矫正结果、碎片编号和最终重排绘制到同一张调试图中。

namespace puzzle {
namespace {

cv::Point2f mm_to_pixel(const Board& board, cv::Point2f point, double scale) {
    return {static_cast<float>((point.x + board.width_mm / 2.0) * scale), static_cast<float>((board.height_mm / 2.0 - point.y) * scale)};
}

cv::Mat render_solution(const Board& board, const std::vector<Piece>& pieces, const Candidate& solution, bool poker) {
    cv::Mat foreground;
    cv::resize(board.mask, foreground, board.texture.size(), 0, 0, cv::INTER_NEAREST);
    cv::Mat background_mask;
    cv::bitwise_not(foreground, background_mask);
    cv::Mat result(board.texture.size(), board.texture.type(), cv::mean(board.texture, background_mask));
    for (const auto& placement : solution.placements) {
        const Piece& piece = pieces[placement.piece_index];
        if (piece.vertices.size() < 3) continue;
        std::vector<cv::Point2f> source_points, target_points;
        for (int index = 0; index < 3; ++index) {
            source_points.push_back(mm_to_pixel(board, piece.vertices[index], board.texture_scale));
            target_points.push_back(mm_to_pixel(board, placement.vertices[index], board.texture_scale));
        }
        const cv::Mat affine = cv::getAffineTransform(source_points, target_points);
        cv::Mat source_mask = cv::Mat::zeros(board.texture.size(), CV_8U);
        std::vector<cv::Point> source_polygon;
        for (const auto& point : piece.vertices) {
            const auto pixel = mm_to_pixel(board, point, board.texture_scale);
            source_polygon.emplace_back(cvRound(pixel.x), cvRound(pixel.y));
        }
        cv::fillPoly(source_mask, std::vector<std::vector<cv::Point>>{source_polygon}, 255);
        cv::Mat warped, warped_mask;
        cv::warpAffine(board.texture, warped, affine, board.texture.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        cv::warpAffine(source_mask, warped_mask, affine, board.texture.size(), cv::INTER_NEAREST, cv::BORDER_CONSTANT);
        warped.copyTo(result, warped_mask);
        std::vector<cv::Point> target_polygon;
        for (const auto& point : placement.vertices) {
            const auto pixel = mm_to_pixel(board, point, board.texture_scale);
            target_polygon.emplace_back(cvRound(pixel.x), cvRound(pixel.y));
        }
        cv::polylines(result, std::vector<std::vector<cv::Point>>{target_polygon}, true, {20, 70, 240}, poker ? 1 : 2, cv::LINE_AA);
        if (!poker) {
            const auto center = mm_to_pixel(board, polygon_centroid(placement.vertices), board.texture_scale);
            cv::putText(result, piece.id, center, cv::FONT_HERSHEY_SIMPLEX, 0.48, {20, 20, 20}, 2, cv::LINE_AA);
        }
    }
    return result;
}

}  // namespace

cv::Mat draw_debug(const Board& board, const std::vector<Piece>& pieces, const std::optional<Candidate>& solution, bool poker) {
    cv::Mat source = board.source.clone();
    std::vector<cv::Point> corners;
    for (const auto& point : board.corners_source) corners.emplace_back(cvRound(point.x), cvRound(point.y));
    cv::polylines(source, std::vector<std::vector<cv::Point>>{corners}, true, {0, 255, 255}, 3, cv::LINE_AA);
    cv::Mat warped = solution ? render_solution(board, pieces, *solution, poker) : board.texture.clone();
    if (!solution) {
        for (const auto& piece : pieces) {
            std::vector<cv::Point> polygon;
            for (const auto& point : piece.vertices) {
                const auto pixel = mm_to_pixel(board, point, board.texture_scale);
                polygon.emplace_back(cvRound(pixel.x), cvRound(pixel.y));
            }
            cv::polylines(warped, std::vector<std::vector<cv::Point>>{polygon}, true, {0, 220, 0}, 2, cv::LINE_AA);
            for (size_t index = 0; index < polygon.size(); ++index) {
                cv::circle(warped, polygon[index], 4, {0, 0, 255}, cv::FILLED);
                cv::putText(warped, std::to_string(index + 1), polygon[index] + cv::Point(5, -5), cv::FONT_HERSHEY_SIMPLEX, 0.42, {0, 0, 255}, 1, cv::LINE_AA);
            }
        }
    }
    const std::string status = std::string(poker ? "POKER" : "WHITE") + "  geometry=" + std::to_string(board.geometry_scale) + "px/mm" + (board.high_resolution_retry ? "  RETRY" : "");
    cv::putText(warped, status, {8, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {20, 20, 20}, 2, cv::LINE_AA);
    cv::Mat mask;
    cv::resize(board.mask, mask, board.texture.size(), 0, 0, cv::INTER_NEAREST);
    cv::cvtColor(mask, mask, cv::COLOR_GRAY2BGR);
    const int target_height = board.texture.rows;
    const int source_width = std::max(1, source.cols * target_height / source.rows);
    cv::resize(source, source, {source_width, target_height}, 0, 0, cv::INTER_AREA);
    std::vector<cv::Mat> panels = {source, warped, mask};
    cv::Mat output;
    cv::hconcat(panels, output);
    return output;
}

}  // namespace puzzle
