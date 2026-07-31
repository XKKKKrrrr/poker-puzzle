#include "core.hpp"

// 单帧视觉前端：定位蓝色板面、透视矫正，并恢复白纸或扑克碎片轮廓。

#include <algorithm>
#include <array>
#include <numeric>

namespace puzzle {
namespace {

std::vector<cv::Point2f> order_quad(const std::vector<cv::Point2f>& input) {
    if (input.size() != 4) throw VisionFailure("BOARD_NOT_FOUND", "Board quadrilateral does not have four corners");
    std::vector<cv::Point2f> ordered(4);
    auto sum = [](const cv::Point2f& point) { return point.x + point.y; };
    auto diff = [](const cv::Point2f& point) { return point.y - point.x; };
    ordered[0] = *std::min_element(input.begin(), input.end(), [&](auto a, auto b) { return sum(a) < sum(b); });
    ordered[2] = *std::max_element(input.begin(), input.end(), [&](auto a, auto b) { return sum(a) < sum(b); });
    ordered[1] = *std::min_element(input.begin(), input.end(), [&](auto a, auto b) { return diff(a) < diff(b); });
    ordered[3] = *std::max_element(input.begin(), input.end(), [&](auto a, auto b) { return diff(a) < diff(b); });
    return ordered;
}

std::vector<cv::Point2f> detect_board_quad(const cv::Mat& source) {
    const double scale = std::min(1.0, 640.0 / std::max(source.cols, source.rows));
    cv::Mat small;
    cv::resize(source, small, {}, scale, scale, cv::INTER_AREA);
    cv::Mat hsv, channels[3], mask;
    cv::cvtColor(small, hsv, cv::COLOR_BGR2HSV);
    cv::split(hsv, channels);
    cv::Mat blue = (channels[0] >= 82) & (channels[0] <= 142) & (channels[1] >= 55) & (channels[2] >= 35);
    cv::morphologyEx(blue, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, {11, 11}), {-1, -1}, 2);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5}));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) throw VisionFailure("BOARD_NOT_FOUND", "No blue board region was detected");
    auto largest = std::max_element(contours.begin(), contours.end(), [](const auto& a, const auto& b) { return cv::contourArea(a) < cv::contourArea(b); });
    const double image_area = static_cast<double>(small.cols) * small.rows;
    if (cv::contourArea(*largest) / image_area < 0.12) throw VisionFailure("BOARD_NOT_FOUND", "Blue board region is too small");
    std::vector<cv::Point> hull;
    cv::convexHull(*largest, hull);
    std::vector<cv::Point> approximation;
    const double perimeter = cv::arcLength(hull, true);
    for (double factor : {0.012, 0.018, 0.025, 0.035, 0.05}) {
        cv::approxPolyDP(hull, approximation, factor * perimeter, true);
        if (approximation.size() == 4) break;
    }
    std::vector<cv::Point2f> quad;
    if (approximation.size() == 4 && cv::isContourConvex(approximation)) {
        for (const auto& point : approximation) quad.emplace_back(point.x / scale, point.y / scale);
    } else {
        cv::Point2f box[4];
        cv::minAreaRect(hull).points(box);
        for (auto point : box) quad.emplace_back(point.x / scale, point.y / scale);
    }
    auto ordered = order_quad(quad);
    const double first_axis = cv::norm(ordered[1] - ordered[0]) + cv::norm(ordered[2] - ordered[3]);
    const double second_axis = cv::norm(ordered[2] - ordered[1]) + cv::norm(ordered[3] - ordered[0]);
    if (first_axis > second_axis) std::rotate(ordered.begin(), ordered.begin() + 1, ordered.end());
    return ordered;
}

cv::Mat warp_board(const cv::Mat& source, const std::vector<cv::Point2f>& corners, double width_mm, double height_mm, double scale, cv::Mat* homography = nullptr) {
    const int width = std::max(1, static_cast<int>(std::lround(width_mm * scale)));
    const int height = std::max(1, static_cast<int>(std::lround(height_mm * scale)));
    std::vector<cv::Point2f> destination = {{0, 0}, {static_cast<float>(width - 1), 0}, {static_cast<float>(width - 1), static_cast<float>(height - 1)}, {0, static_cast<float>(height - 1)}};
    cv::Mat matrix = cv::getPerspectiveTransform(corners, destination);
    cv::Mat result;
    cv::warpPerspective(source, result, matrix, {width, height}, cv::INTER_LINEAR);
    if (homography) *homography = matrix;
    return result;
}

cv::Mat segment(const cv::Mat& board, bool poker, double pixels_per_mm) {
    cv::Mat hsv, lab;
    cv::cvtColor(board, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> hsv_channels;
    cv::split(hsv, hsv_channels);
    cv::Mat mask;
    if (poker) {
        cv::Mat blue = (hsv_channels[0] >= 82) & (hsv_channels[0] <= 142) & (hsv_channels[1] >= 55) & (hsv_channels[2] >= 35);
        cv::bitwise_not(blue, mask);
    } else {
        cv::cvtColor(board, lab, cv::COLOR_BGR2Lab);
        std::vector<cv::Mat> lab_channels;
        cv::split(lab, lab_channels);
        cv::Mat low_saturation = hsv_channels[1] < 110;
        cv::Mat bright = hsv_channels[2] > 105;
        cv::Mat neutral_a = cv::abs(lab_channels[1] - 128) < 28;
        cv::Mat neutral_b = cv::abs(lab_channels[2] - 128) < 28;
        mask = low_saturation & bright & neutral_a & neutral_b;
    }
    const int margin = std::max(2, static_cast<int>(std::lround(2.0 * pixels_per_mm)));
    mask.rowRange(0, margin).setTo(0);
    mask.rowRange(mask.rows - margin, mask.rows).setTo(0);
    mask.colRange(0, margin).setTo(0);
    mask.colRange(mask.cols - margin, mask.cols).setTo(0);
    cv::medianBlur(mask, mask, 3);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, {3, 3}));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, {3, 3}));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    cv::Mat filled = cv::Mat::zeros(mask.size(), CV_8U);
    const double minimum_area = (poker ? 120.0 : 80.0) * pixels_per_mm * pixels_per_mm;
    for (const auto& contour : contours) {
        if (cv::contourArea(contour) >= minimum_area) cv::drawContours(filled, std::vector<std::vector<cv::Point>>{contour}, -1, 255, cv::FILLED);
    }
    return filled;
}

std::optional<Piece> fit_piece(const std::vector<cv::Point>& contour, bool poker, double scale, double board_width, double board_height) {
    std::vector<cv::Point> fitting_contour = contour;
    if (poker) cv::convexHull(contour, fitting_contour);
    const double perimeter = cv::arcLength(fitting_contour, true);
    const double contour_area = std::abs(cv::contourArea(fitting_contour));
    const size_t max_vertices = poker ? 8 : 5;
    double best_score = 1e9;
    double best_error = 1.0;
    std::vector<cv::Point> best;
    for (int step = 0; step <= 80; ++step) {
        const double epsilon_mm = 0.35 + step * 0.04;
        std::vector<cv::Point> candidate;
        cv::approxPolyDP(fitting_contour, candidate, epsilon_mm * scale, true);
        if (candidate.size() < 3 || candidate.size() > max_vertices || !cv::isContourConvex(candidate)) continue;
        double minimum_edge = 1e9;
        for (size_t i = 0; i < candidate.size(); ++i) minimum_edge = std::min(minimum_edge, cv::norm(candidate[(i + 1) % candidate.size()] - candidate[i]) / scale);
        const double area_error = std::abs(std::abs(cv::contourArea(candidate)) - contour_area) / std::max(1.0, contour_area);
        if (minimum_edge < 7.5 || area_error > 0.16) continue;
        const double edge_penalty = std::max(0.0, (kMinEdgeMm - minimum_edge) / kMinEdgeMm);
        // 扑克切缝与外边相交时可能形成真实的小顶点；若能明显贴近实测轮廓，
        // 就保留这些事件，避免强行把碎片压缩成不准确的三至五边形。
        const double score = poker ? area_error * 20.0 + candidate.size() * 0.12 + edge_penalty * 0.08 : candidate.size() + area_error * 1.5 + edge_penalty * 0.08;
        if (score < best_score) {
            best_score = score;
            best_error = area_error;
            best = candidate;
        }
    }
    if (best.empty() && poker) {
        for (int step = 0; step <= 120; ++step) {
            std::vector<cv::Point> candidate;
            cv::approxPolyDP(fitting_contour, candidate, (0.35 + step * 0.04) * scale, true);
            if (candidate.size() < 3 || candidate.size() > max_vertices || !cv::isContourConvex(candidate)) continue;
            double minimum_edge = 1e9;
            for (size_t i = 0; i < candidate.size(); ++i) minimum_edge = std::min(minimum_edge, cv::norm(candidate[(i + 1) % candidate.size()] - candidate[i]) / scale);
            const double area_error = std::abs(std::abs(cv::contourArea(candidate)) - contour_area) / std::max(1.0, contour_area);
            if (minimum_edge < 3.0 || area_error > 0.18) continue;
            const double score = poker ? area_error * 20.0 + candidate.size() * 0.12 + std::max(0.0, (7.5 - minimum_edge) / 7.5) * 0.2 : candidate.size() + area_error * 1.5 + std::max(0.0, (7.5 - minimum_edge) / 7.5) * 0.2;
            if (score < best_score) {
                best_score = score;
                best_error = area_error + 0.08;
                best = candidate;
            }
        }
    }
    if (best.empty()) return std::nullopt;
    Piece piece;
    piece.contour_px = best;
    std::vector<cv::Point> detailed;
    cv::approxPolyDP(fitting_contour, detailed, 0.12 * scale, true);
    if (detailed.size() > 96) {
        std::vector<cv::Point> sampled;
        sampled.reserve(96);
        for (size_t index = 0; index < 96; ++index) sampled.push_back(detailed[index * detailed.size() / 96]);
        detailed = std::move(sampled);
    }
    for (const auto& point : best) piece.vertices.emplace_back(point.x / scale - board_width / 2.0, board_height / 2.0 - point.y / scale);
    for (const auto& point : detailed) piece.detail_vertices.emplace_back(point.x / scale - board_width / 2.0, board_height / 2.0 - point.y / scale);
    if (polygon_area(piece.vertices) < 0) {
        std::reverse(piece.vertices.begin(), piece.vertices.end());
        std::reverse(piece.contour_px.begin(), piece.contour_px.end());
        std::reverse(piece.detail_vertices.begin(), piece.detail_vertices.end());
    }
    piece.area = std::abs(polygon_area(piece.vertices));
    piece.centroid = polygon_centroid(piece.vertices);
    piece.pickup = piece.centroid;
    double longest = 0.0;
    for (const auto& edge : polygon_edges(piece.vertices)) {
        const cv::Point2f vector = edge.second - edge.first;
        if (cv::norm(vector) > longest) {
            longest = cv::norm(vector);
            piece.angle = std::atan2(vector.y, vector.x);
        }
    }
    if (piece.angle < -CV_PI / 2 || piece.angle >= CV_PI / 2) piece.angle = normalize_angle(piece.angle + CV_PI);
    piece.confidence = std::clamp(1.0 - best_error * 4.0, 0.0, 1.0);
    return piece;
}

// 两个轻微重叠的凸碎片合并后通常会出现两个凹交点。只有图像边缘也支持该切线时
// 才执行分割，防止把普通轮廓噪声造成的浅凹陷误判成两块碎片。
std::vector<std::vector<cv::Point>> split_occluded_contour(
    const std::vector<cv::Point>& contour,
    const cv::Mat& image,
    double scale
) {
    if (contour.size() < 12 || cv::contourArea(contour) < 400.0 * scale * scale) return {};
    std::vector<int> hull;
    cv::convexHull(contour, hull, false, false);
    if (hull.size() < 4) return {};
    std::vector<cv::Point> hull_points;
    cv::convexHull(contour, hull_points);
    const double solidity = cv::contourArea(contour) / std::max(1.0, cv::contourArea(hull_points));
    if (solidity > 0.90) return {};
    std::vector<cv::Vec4i> defects;
    cv::convexityDefects(contour, hull, defects);
    std::vector<cv::Point> concave;
    for (const auto& defect : defects) {
        const double depth_mm = defect[3] / (256.0 * scale);
        if (depth_mm >= 1.5) concave.push_back(contour[defect[2]]);
    }
    if (concave.size() < 2 || concave.size() > 8) return {};

    cv::Mat gray, gradient_x, gradient_y, gradient;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    cv::Sobel(gray, gradient_x, CV_32F, 1, 0, 3);
    cv::Sobel(gray, gradient_y, CV_32F, 0, 1, 3);
    cv::magnitude(gradient_x, gradient_y, gradient);
    cv::Mat component = cv::Mat::zeros(image.size(), CV_8U);
    cv::drawContours(component, std::vector<std::vector<cv::Point>>{contour}, -1, 255, cv::FILLED);

    double best_score = -1.0;
    std::vector<std::vector<cv::Point>> best;
    for (size_t first = 0; first < concave.size(); ++first) {
        for (size_t second = first + 1; second < concave.size(); ++second) {
            const double length_mm = cv::norm(concave[first] - concave[second]) / scale;
            if (length_mm < 8.0 || length_mm > 100.0) continue;
            cv::LineIterator samples(gradient, concave[first], concave[second], 8);
            double edge_sum = 0.0;
            for (int index = 0; index < samples.count; ++index, ++samples) edge_sum += gradient.at<float>(samples.pos());
            const double edge_support = edge_sum / std::max(1, samples.count);
            if (edge_support < 18.0) continue;

            cv::Mat cut = component.clone();
            const int thickness = std::max(2, static_cast<int>(std::lround(1.0 * scale)));
            cv::line(cut, concave[first], concave[second], 0, thickness, cv::LINE_8);
            std::vector<std::vector<cv::Point>> parts;
            cv::findContours(cut, parts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
            parts.erase(std::remove_if(parts.begin(), parts.end(), [&](const auto& part) {
                return cv::contourArea(part) < 120.0 * scale * scale;
            }), parts.end());
            if (parts.size() != 2) continue;
            const double smaller = std::min(cv::contourArea(parts[0]), cv::contourArea(parts[1]));
            const double balance = smaller / std::max(1.0, cv::contourArea(contour));
            const double score = edge_support + balance * 80.0;
            if (score > best_score) {
                best_score = score;
                best = std::move(parts);
            }
        }
    }
    return best;
}

std::vector<Piece> detect_at_scale(Board& board, bool poker, double scale) {
    cv::Mat image = scale == board.geometry_scale ? board.geometry : board.texture;
    cv::Mat mask = segment(image, poker, scale);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    std::vector<Piece> pieces;
    std::vector<std::optional<Piece>> direct;
    int direct_count = 0;
    for (const auto& contour : contours) {
        direct.push_back(fit_piece(contour, poker, scale, board.width_mm, board.height_mm));
        if (direct.back()) ++direct_count;
    }
    for (size_t contour_index = 0; contour_index < contours.size(); ++contour_index) {
        const auto& contour = contours[contour_index];
        const auto split = direct_count < kMaxPieces ? split_occluded_contour(contour, image, scale) : std::vector<std::vector<cv::Point>>{};
        if (!split.empty()) {
            std::vector<Piece> recovered;
            for (const auto& part : split) {
                auto piece = fit_piece(part, poker, scale, board.width_mm, board.height_mm);
                if (piece) recovered.push_back(std::move(*piece));
            }
            const int replacement = direct[contour_index] ? 1 : 0;
            if (recovered.size() == split.size() && direct_count - replacement + static_cast<int>(recovered.size()) <= kMaxPieces) {
                board.input_overlap_detected = true;
                board.recovered_occluded_pieces += static_cast<int>(recovered.size());
                pieces.insert(pieces.end(), std::make_move_iterator(recovered.begin()), std::make_move_iterator(recovered.end()));
                direct_count += static_cast<int>(recovered.size()) - replacement;
                continue;
            }
        }
        if (direct[contour_index]) pieces.push_back(std::move(*direct[contour_index]));
    }
    if (pieces.size() < kMinPieces || pieces.size() > kMaxPieces) {
        throw VisionFailure("PIECE_COUNT_INVALID", "Expected 2-4 complete fragments", {{"detected_count", pieces.size()}, {"scale", scale}});
    }
    std::sort(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) { return a.centroid.y == b.centroid.y ? a.centroid.x < b.centroid.x : a.centroid.y > b.centroid.y; });
    for (size_t i = 0; i < pieces.size(); ++i) pieces[i].id = "piece-" + std::to_string(i + 1);
    board.mask = mask;
    return pieces;
}

}  // namespace

Board prepare_board(const cv::Mat& source, const Options& options) {
    if (source.empty() || source.cols < 320 || source.rows < 240) throw VisionFailure("IMAGE_INVALID", "Input image is empty or too small");
    if (options.board_width_mm < 180 || options.board_width_mm > 220 || options.board_height_mm < 270 || options.board_height_mm > 310) throw VisionFailure("IMAGE_INVALID", "Board dimensions are outside the supported range");
    if (options.strict_quality) {
        cv::Mat gray;
        cv::cvtColor(source, gray, cv::COLOR_BGR2GRAY);
        cv::Mat laplacian;
        cv::Laplacian(gray, laplacian, CV_64F);
        cv::Scalar mean, deviation;
        cv::meanStdDev(laplacian, mean, deviation);
        if (deviation[0] * deviation[0] < 18.0) throw VisionFailure("IMAGE_BLURRED", "Input image is too blurred");
    }
    Board board;
    board.source = source;
    board.width_mm = options.board_width_mm;
    board.height_mm = options.board_height_mm;
    board.corners_source = detect_board_quad(source);
    board.geometry = warp_board(source, board.corners_source, board.width_mm, board.height_mm, board.geometry_scale, &board.homography);
    board.texture = warp_board(source, board.corners_source, board.width_mm, board.height_mm, board.texture_scale);
    return board;
}

std::vector<Piece> detect_pieces(Board& board, bool poker) {
    board.input_overlap_detected = false;
    board.recovered_occluded_pieces = 0;
    try {
        auto pieces = detect_at_scale(board, poker, board.geometry_scale);
        const bool low_confidence = std::any_of(pieces.begin(), pieces.end(), [](const Piece& piece) { return piece.confidence < 0.82; });
        if (!low_confidence) return pieces;
    } catch (const VisionFailure&) {
        // 最终错误由下面强制执行的高分辨率重试决定。
    }
    board.high_resolution_retry = true;
    board.input_overlap_detected = false;
    board.recovered_occluded_pieces = 0;
    auto pieces = detect_at_scale(board, poker, board.texture_scale);
    board.geometry = board.texture;
    board.geometry_scale = board.texture_scale;
    return pieces;
}

}  // namespace puzzle
