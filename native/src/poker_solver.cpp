#include "core.hpp"

// 扑克模式在刚体几何候选上比较拼缝纹理和完整牌面纹理，不识别牌值或花色。

#include <algorithm>

namespace puzzle {
namespace {

constexpr int kSignatureSamples = 24;
constexpr int kSignatureDepths = 4;

cv::Point2f mm_to_texture(const Board& board, cv::Point2f point) {
    return {static_cast<float>((point.x + board.width_mm / 2.0) * board.texture_scale), static_cast<float>((board.height_mm / 2.0 - point.y) * board.texture_scale)};
}

cv::Point2f target_to_canvas(const Candidate& candidate, cv::Point2f point, double scale, int padding) {
    return {static_cast<float>((point.x + candidate.width / 2.0) * scale + padding), static_cast<float>((candidate.height / 2.0 - (point.y + 90.0)) * scale + padding)};
}

cv::Point2f inverse_placement(const Placement& placement, cv::Point2f target) {
    const cv::Point2f shifted = target - placement.translation;
    const double cosine = std::cos(placement.angle);
    const double sine = std::sin(placement.angle);
    return {static_cast<float>(shifted.x * cosine + shifted.y * sine), static_cast<float>(-shifted.x * sine + shifted.y * cosine)};
}

bool sample_lab(const cv::Mat& lab, const Board& board, cv::Point2f point_mm, cv::Vec3f& value) {
    const cv::Point2f pixel = mm_to_texture(board, point_mm);
    if (pixel.x < 0.0f || pixel.y < 0.0f || pixel.x >= lab.cols - 1 || pixel.y >= lab.rows - 1) return false;
    const int x = static_cast<int>(pixel.x);
    const int y = static_cast<int>(pixel.y);
    const float fx = pixel.x - x;
    const float fy = pixel.y - y;
    const cv::Vec3b a = lab.at<cv::Vec3b>(y, x);
    const cv::Vec3b b = lab.at<cv::Vec3b>(y, x + 1);
    const cv::Vec3b c = lab.at<cv::Vec3b>(y + 1, x);
    const cv::Vec3b d = lab.at<cv::Vec3b>(y + 1, x + 1);
    value = cv::Vec3f(a) * ((1.0f - fx) * (1.0f - fy)) + cv::Vec3f(b) * (fx * (1.0f - fy)) + cv::Vec3f(c) * ((1.0f - fx) * fy) + cv::Vec3f(d) * (fx * fy);
    return true;
}

double point_segment_distance(cv::Point2f point, cv::Point2f first, cv::Point2f second) {
    const cv::Point2f vector = second - first;
    const double denominator = vector.dot(vector);
    const double ratio = denominator > 1e-9 ? std::clamp((point - first).dot(vector) / denominator, 0.0, 1.0) : 0.0;
    return cv::norm(point - (first + vector * ratio));
}

std::pair<double, double> detailed_contour_error(const std::vector<Piece>& pieces, const Candidate& candidate) {
    std::vector<std::vector<cv::Point2f>> contours(candidate.placements.size());
    for (size_t index = 0; index < candidate.placements.size(); ++index) {
        const auto& placement = candidate.placements[index];
        contours[index] = transform_polygon(pieces[placement.piece_index].detail_vertices, placement.angle, placement.translation);
    }
    double error_sum = 0.0;
    double support = 0.0;
    for (size_t first_index = 0; first_index < contours.size(); ++first_index) {
        for (size_t second_index = first_index + 1; second_index < contours.size(); ++second_index) {
            const auto& first = contours[first_index];
            const auto& second = contours[second_index];
            if (first.size() < 3 || second.size() < 3) continue;
            for (const auto& edge : polygon_edges(first)) {
                const cv::Point2f vector = edge.second - edge.first;
                const double length = cv::norm(vector);
                const int samples = std::max(1, static_cast<int>(std::ceil(length / 1.5)));
                for (int sample = 0; sample < samples; ++sample) {
                    const cv::Point2f point = edge.first + vector * static_cast<float>((sample + 0.5) / samples);
                    double distance = 1e9;
                    for (const auto& other : polygon_edges(second)) distance = std::min(distance, point_segment_distance(point, other.first, other.second));
                    if (distance > 2.5) continue;
                    const double weight = length / samples;
                    error_sum += distance * weight;
                    support += weight;
                }
            }
        }
    }
    return {support > 1e-6 ? error_sum / support : 2.5, support};
}

std::pair<double, double> placed_seam_error(const Board& board, const cv::Mat& lab, const Candidate& candidate) {
    double error_sum = 0.0;
    double weight_sum = 0.0;
    double information_sum = 0.0;
    double sample_count = 0.0;
    for (size_t first_index = 0; first_index < candidate.placements.size(); ++first_index) {
        const auto& first = candidate.placements[first_index];
        for (size_t second_index = first_index + 1; second_index < candidate.placements.size(); ++second_index) {
            const auto& second = candidate.placements[second_index];
            const auto first_edges = polygon_edges(first.vertices);
            const auto second_edges = polygon_edges(second.vertices);
            for (const auto& first_edge : first_edges) for (const auto& second_edge : second_edges) {
                const cv::Point2f first_vector = first_edge.second - first_edge.first;
                const cv::Point2f second_vector = second_edge.second - second_edge.first;
                const double first_length = cv::norm(first_vector);
                const double second_length = cv::norm(second_vector);
                if (first_length < 5.0 || second_length < 5.0) continue;
                const cv::Point2f tangent = first_vector * (1.0 / first_length);
                const cv::Point2f second_unit = second_vector * (1.0 / second_length);
                if (tangent.dot(second_unit) > -0.96) continue;
                const cv::Point2f first_inward(-tangent.y, tangent.x);
                const cv::Point2f second_inward(-second_unit.y, second_unit.x);
                const double line_distance = std::max(std::abs((second_edge.first - first_edge.first).dot(first_inward)), std::abs((second_edge.second - first_edge.first).dot(first_inward)));
                if (line_distance > 2.5) continue;
                const double projection_a = (second_edge.first - first_edge.first).dot(tangent);
                const double projection_b = (second_edge.second - first_edge.first).dot(tangent);
                const double lower = std::max(0.0, std::min(projection_a, projection_b));
                const double upper = std::min(first_length, std::max(projection_a, projection_b));
                if (upper - lower < 5.0) continue;

                double best_error = 1e9;
                double best_weight = 0.0;
                double best_information = 0.0;
                double best_samples = 0.0;
                for (double offset : {-2.0, -1.0, 0.0, 1.0, 2.0}) {
                    double local_error = 0.0;
                    double local_weight = 0.0;
                    double local_information = 0.0;
                    double local_samples = 0.0;
                    for (double along = lower + 0.5; along < upper - 0.25; along += 1.0) {
                        const cv::Point2f seam = first_edge.first + tangent * along;
                        for (double depth : {0.75, 1.75, 3.5, 6.0}) {
                            cv::Vec3f first_value, second_value;
                            const cv::Point2f first_source = inverse_placement(first, seam + first_inward * depth);
                            const cv::Point2f second_source = inverse_placement(second, seam + tangent * offset + second_inward * depth);
                            if (!sample_lab(lab, board, first_source, first_value) || !sample_lab(lab, board, second_source, second_value)) continue;
                            const double first_chroma = cv::norm(cv::Vec2f(first_value[1] - 128.0f, first_value[2] - 128.0f));
                            const double second_chroma = cv::norm(cv::Vec2f(second_value[1] - 128.0f, second_value[2] - 128.0f));
                            const double information = std::clamp(std::max({(215.0 - first_value[0]) / 95.0, (215.0 - second_value[0]) / 95.0, first_chroma / 55.0, second_chroma / 55.0}), 0.0, 1.0);
                            const double weight = 0.12 + information * 2.5;
                            local_error += cv::norm(first_value - second_value) / 255.0 * weight;
                            local_weight += weight;
                            local_information += information;
                            local_samples += 1.0;
                        }
                    }
                    const double normalized = local_error / std::max(1e-6, local_weight);
                    // 正确刚体拼缝不应依靠沿边滑动来对齐。允许亚毫米轮廓误差，
                    // 但对更大的相位修正加罚，避免错误花纹通过平移后取得低分。
                    const double aligned_error = normalized + std::abs(offset) * 0.015;
                    if (local_samples >= 8.0 && aligned_error < best_error) {
                        best_error = aligned_error;
                        best_weight = local_weight;
                        best_information = local_information;
                        best_samples = local_samples;
                    }
                }
                if (best_error < 1e8) {
                    error_sum += best_error * best_weight;
                    weight_sum += best_weight;
                    information_sum += best_information;
                    sample_count += best_samples;
                }
            }
        }
    }
    return {weight_sum > 0.0 ? error_sum / weight_sum : 2.0, sample_count > 0.0 ? information_sum / sample_count : 0.0};
}

double score_candidate_texture(const Board& board, const std::vector<Piece>& pieces, Candidate& candidate) {
    const double scale = board.texture_scale;
    const int padding = 6;
    const int width = std::max(16, static_cast<int>(std::ceil(candidate.width * scale)) + padding * 2);
    const int height = std::max(16, static_cast<int>(std::ceil(candidate.height * scale)) + padding * 2);
    cv::Mat composite = cv::Mat::zeros(height, width, CV_8UC3);
    cv::Mat labels = cv::Mat::zeros(height, width, CV_8U);
    for (size_t placement_index = 0; placement_index < candidate.placements.size(); ++placement_index) {
        const auto& placement = candidate.placements[placement_index];
        const Piece& piece = pieces[placement.piece_index];
        if (piece.vertices.size() < 3 || placement.vertices.size() < 3) continue;
        std::vector<cv::Point2f> source_points, target_points;
        for (int i = 0; i < 3; ++i) {
            source_points.push_back(mm_to_texture(board, piece.vertices[i]));
            target_points.push_back(target_to_canvas(candidate, placement.vertices[i], scale, padding));
        }
        const cv::Mat affine = cv::getAffineTransform(source_points, target_points);
        cv::Mat source_mask = cv::Mat::zeros(board.texture.size(), CV_8U);
        std::vector<cv::Point> polygon;
        for (const auto& point : piece.vertices) {
            const auto pixel = mm_to_texture(board, point);
            polygon.emplace_back(cvRound(pixel.x), cvRound(pixel.y));
        }
        cv::fillPoly(source_mask, std::vector<std::vector<cv::Point>>{polygon}, 255);
        cv::Mat warped, warped_mask;
        cv::warpAffine(board.texture, warped, affine, {width, height}, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        cv::warpAffine(source_mask, warped_mask, affine, {width, height}, cv::INTER_NEAREST, cv::BORDER_CONSTANT);
        warped.copyTo(composite, warped_mask);
        labels.setTo(static_cast<int>(placement_index + 1), warped_mask);
    }
    cv::Mat composite_lab, board_lab;
    cv::cvtColor(composite, composite_lab, cv::COLOR_BGR2Lab);
    cv::cvtColor(board.texture, board_lab, cv::COLOR_BGR2Lab);
    double seam_error = 0.0;
    int seam_samples = 0;
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            const unsigned char label = labels.at<unsigned char>(y, x);
            if (!label) continue;
            for (const cv::Point offset : {cv::Point(1, 0), cv::Point(0, 1)}) {
                const unsigned char other = labels.at<unsigned char>(y + offset.y, x + offset.x);
                if (!other || other == label) continue;
                const cv::Vec3b first = composite_lab.at<cv::Vec3b>(y, x);
                const cv::Vec3b second = composite_lab.at<cv::Vec3b>(y + offset.y, x + offset.x);
                seam_error += cv::norm(first, second, cv::NORM_L2) / 255.0;
                ++seam_samples;
            }
        }
    }
    seam_error = seam_samples ? seam_error / seam_samples : 2.0;
    const auto [signature_error, texture_information] = placed_seam_error(board, board_lab, candidate);
    const auto [contour_error, contour_support] = detailed_contour_error(pieces, candidate);
    cv::Mat rotated, rotated_labels;
    cv::rotate(composite, rotated, cv::ROTATE_180);
    cv::rotate(labels, rotated_labels, cv::ROTATE_180);
    cv::Mat comparison_mask = (labels > 0) & (rotated_labels > 0);
    cv::Mat difference;
    cv::absdiff(composite, rotated, difference);
    const cv::Scalar symmetry_channels = cv::mean(difference, comparison_mask);
    const double symmetry_error = (symmetry_channels[0] + symmetry_channels[1] + symmetry_channels[2]) / (3.0 * 255.0);
    const double expected_area = candidate.width * candidate.height * scale * scale;
    const double filled = cv::countNonZero(labels);
    const double hole_ratio = std::max(0.0, 1.0 - filled / std::max(1.0, expected_area));
    candidate.seam_error = seam_error;
    candidate.signature_error = signature_error;
    candidate.contour_error = contour_error;
    candidate.contour_support = contour_support;
    candidate.texture_information = texture_information;
    candidate.symmetry_error = symmetry_error;
    candidate.hole_ratio = hole_ratio;
    candidate.texture_score = signature_error * 8.0 + seam_error * 0.4 + symmetry_error * 2.0 + hole_ratio;
    // 标准牌面具有明显的 180 度外观约束。局部白色拼缝信息很弱，因此还要用
    // 完整牌面检查排除偶然获得低色差的错误布局。
    candidate.total_score = candidate.geometry_score / 100.0 + signature_error * (10.0 + texture_information * 24.0) + seam_error * 0.5 + symmetry_error * 180.0 + hole_ratio * 8.0 + contour_error * 8.0 - std::min(180.0, contour_support) * 0.012;
    return candidate.texture_score;
}

}  // namespace

void prepare_poker_signatures(const Board& board, std::vector<Piece>& pieces) {
    cv::Mat lab;
    cv::cvtColor(board.texture, lab, cv::COLOR_BGR2Lab);
    for (auto& piece : pieces) {
        piece.edge_signatures.clear();
        for (const auto& edge : polygon_edges(piece.vertices)) {
            const cv::Point2f vector = edge.second - edge.first;
            const double length = cv::norm(vector);
            const cv::Point2f tangent = vector * (1.0 / std::max(1e-6, length));
            const cv::Point2f inward(-tangent.y, tangent.x);
            std::vector<cv::Vec3f> signature;
            for (int sample = 0; sample < kSignatureSamples; ++sample) {
                const double along = (sample + 0.5) / kSignatureSamples * length;
                for (double depth : {0.5, 1.5, 3.0, 6.0}) {
                    const cv::Point2f pixel = mm_to_texture(board, edge.first + tangent * along + inward * depth);
                    const int x = std::clamp(cvRound(pixel.x), 0, lab.cols - 1);
                    const int y = std::clamp(cvRound(pixel.y), 0, lab.rows - 1);
                    const cv::Vec3b value = lab.at<cv::Vec3b>(y, x);
                    signature.emplace_back(value[0], value[1], value[2]);
                }
            }
            piece.edge_signatures.push_back(std::move(signature));
        }
    }
}

double poker_edge_texture_error(const Piece& first, size_t first_edge, const Piece& second, size_t second_edge) {
    if (first_edge >= first.edge_signatures.size() || second_edge >= second.edge_signatures.size()) return 0.0;
    const auto& first_signature = first.edge_signatures[first_edge];
    const auto& second_signature = second.edge_signatures[second_edge];
    if (first_signature.size() != kSignatureSamples * kSignatureDepths || second_signature.size() != first_signature.size()) return 0.0;
    const double first_length = cv::norm(first.vertices[(first_edge + 1) % first.vertices.size()] - first.vertices[first_edge]);
    const double second_length = cv::norm(second.vertices[(second_edge + 1) % second.vertices.size()] - second.vertices[second_edge]);
    if (std::max(first_length, second_length) / std::max(1.0, std::min(first_length, second_length)) > 1.25) return 0.0;
    std::array<double, kSignatureDepths> weighted_errors{};
    std::array<double, kSignatureDepths> information_weights{};
    std::array<double, kSignatureDepths> plain_errors{};
    double normal_gradient_error = 0.0;
    for (int sample = 0; sample < kSignatureSamples; ++sample) {
        for (int depth = 0; depth < kSignatureDepths; ++depth) {
            const cv::Vec3f first_value = first_signature[sample * kSignatureDepths + depth];
            const cv::Vec3f second_value = second_signature[(kSignatureSamples - 1 - sample) * kSignatureDepths + depth];
            const bool informative = first_value[0] < 215 || second_value[0] < 215 || std::abs(first_value[1] - 128) + std::abs(first_value[2] - 128) > 18 || std::abs(second_value[1] - 128) + std::abs(second_value[2] - 128) > 18;
            const double weight = informative ? 3.0 : 0.35;
            const double difference = cv::norm(first_value - second_value) / 255.0;
            weighted_errors[depth] += difference * weight;
            information_weights[depth] += weight;
            plain_errors[depth] += difference;
        }
        const cv::Vec3f first_gradient = first_signature[sample * kSignatureDepths + 1] - first_signature[sample * kSignatureDepths];
        const int reversed = (kSignatureSamples - 1 - sample) * kSignatureDepths;
        const cv::Vec3f second_gradient = second_signature[reversed + 1] - second_signature[reversed];
        normal_gradient_error += cv::norm(first_gradient + second_gradient) / 255.0;
    }
    for (int depth = 0; depth < kSignatureDepths; ++depth) {
        weighted_errors[depth] /= std::max(1.0, information_weights[depth]);
        plain_errors[depth] /= kSignatureSamples;
    }
    normal_gradient_error /= kSignatureSamples;

    // 由合成扑克牌真值蒸馏出的上下文老虎机策略。奖励只来自真实共享边，
    // 十维特征中不包含牌值、花色、文件名或 OCR 信息。
    return weighted_errors[0] * 0.021763503087798543
        + weighted_errors[3] * 0.042676866758094893
        + plain_errors[0] * 0.4651382159788397
        + plain_errors[3] * 0.0016160051339982324
        + normal_gradient_error * 0.46880540904126866;
}

std::vector<double> poker_edge_texture_offsets(
    const Piece& source,
    size_t source_edge,
    const Piece& target,
    size_t target_edge,
    int max_offsets
) {
    if (source_edge >= source.edge_signatures.size() || target_edge >= target.edge_signatures.size()
        || source_edge >= source.vertices.size() || target_edge >= target.vertices.size() || max_offsets <= 0) {
        return {};
    }
    const auto& source_signature = source.edge_signatures[source_edge];
    const auto& target_signature = target.edge_signatures[target_edge];
    if (source_signature.size() != kSignatureSamples * kSignatureDepths || target_signature.size() != source_signature.size()) return {};
    const double source_length = cv::norm(source.vertices[(source_edge + 1) % source.vertices.size()] - source.vertices[source_edge]);
    const double target_length = cv::norm(target.vertices[(target_edge + 1) % target.vertices.size()] - target.vertices[target_edge]);
    if (std::min(source_length, target_length) < 7.5) return {};

    auto signature_value = [](const std::vector<cv::Vec3f>& signature, double fraction, int depth) {
        const double position = std::clamp(fraction, 0.0, 1.0) * kSignatureSamples - 0.5;
        const int lower_index = std::clamp(static_cast<int>(std::floor(position)), 0, kSignatureSamples - 1);
        const int upper_index = std::min(kSignatureSamples - 1, lower_index + 1);
        const float blend = static_cast<float>(std::clamp(position - lower_index, 0.0, 1.0));
        return signature[lower_index * kSignatureDepths + depth] * (1.0f - blend)
            + signature[upper_index * kSignatureDepths + depth] * blend;
    };

    struct Phase {
        double shift;
        double score;
        double information;
    };
    std::vector<Phase> phases;
    const double minimum_overlap = std::max(6.0, std::min(source_length, target_length) * 0.30);
    for (double shift = minimum_overlap; shift <= source_length + target_length - minimum_overlap + 1e-6; shift += 1.5) {
        const double lower = std::max(0.0, shift - source_length);
        const double upper = std::min(target_length, shift);
        const double overlap = upper - lower;
        if (overlap < minimum_overlap) continue;
        const int along_samples = std::max(4, static_cast<int>(std::ceil(overlap / 1.5)));
        double error_sum = 0.0;
        double information_sum = 0.0;
        double weight_sum = 0.0;
        for (int sample = 0; sample < along_samples; ++sample) {
            const double target_along = lower + (sample + 0.5) / along_samples * overlap;
            const double source_fraction = (shift - target_along) / source_length;
            const double target_fraction = target_along / target_length;
            for (int depth = 0; depth < kSignatureDepths; ++depth) {
                const cv::Vec3f source_value = signature_value(source_signature, source_fraction, depth);
                const cv::Vec3f target_value = signature_value(target_signature, target_fraction, depth);
                const double source_chroma = cv::norm(cv::Vec2f(source_value[1] - 128.0f, source_value[2] - 128.0f));
                const double target_chroma = cv::norm(cv::Vec2f(target_value[1] - 128.0f, target_value[2] - 128.0f));
                const double information = std::clamp(std::max({
                    (215.0 - source_value[0]) / 95.0,
                    (215.0 - target_value[0]) / 95.0,
                    source_chroma / 55.0,
                    target_chroma / 55.0,
                }), 0.0, 1.0);
                const double weight = 0.2 + information;
                error_sum += cv::norm(source_value - target_value) / 255.0 * weight;
                information_sum += information;
                weight_sum += weight;
            }
        }
        const double information = information_sum / std::max(1.0, static_cast<double>(along_samples * kSignatureDepths));
        const double raw_error = error_sum / std::max(1.0, weight_sum);
        const double confidence = std::clamp(information * std::min(1.0, overlap / 10.0), 0.0, 1.0);
        phases.push_back({shift, 0.30 + confidence * (raw_error - 0.30), information});
    }
    std::sort(phases.begin(), phases.end(), [](const Phase& first, const Phase& second) { return first.score < second.score; });
    std::vector<double> offsets;
    for (const auto& phase : phases) {
        if (phase.information < 0.06) continue;
        if (std::any_of(offsets.begin(), offsets.end(), [&](double existing) { return std::abs(existing - phase.shift) < 3.0; })) continue;
        offsets.push_back(phase.shift);
        if (static_cast<int>(offsets.size()) == max_offsets) break;
    }
    return offsets;
}

double poker_placed_edge_texture_error(
    const Piece& first,
    size_t first_edge,
    const Placement& first_placement,
    const Piece& second,
    size_t second_edge,
    const Placement& second_placement
) {
    constexpr double kNeutralError = 0.30;
    if (first_edge >= first.edge_signatures.size() || second_edge >= second.edge_signatures.size()
        || first_edge >= first_placement.vertices.size() || second_edge >= second_placement.vertices.size()) {
        return kNeutralError;
    }
    const auto& first_signature = first.edge_signatures[first_edge];
    const auto& second_signature = second.edge_signatures[second_edge];
    if (first_signature.size() != kSignatureSamples * kSignatureDepths || second_signature.size() != first_signature.size()) {
        return kNeutralError;
    }

    const cv::Point2f first_a = first_placement.vertices[first_edge];
    const cv::Point2f first_b = first_placement.vertices[(first_edge + 1) % first_placement.vertices.size()];
    const cv::Point2f second_a = second_placement.vertices[second_edge];
    const cv::Point2f second_b = second_placement.vertices[(second_edge + 1) % second_placement.vertices.size()];
    const cv::Point2f first_vector = first_b - first_a;
    const cv::Point2f second_vector = second_b - second_a;
    const double first_length = cv::norm(first_vector);
    const double second_length = cv::norm(second_vector);
    if (std::min(first_length, second_length) < 4.0) return kNeutralError;
    const cv::Point2f first_unit = first_vector * (1.0 / first_length);
    const cv::Point2f second_unit = second_vector * (1.0 / second_length);
    if (first_unit.dot(second_unit) > -std::cos(10.0 * CV_PI / 180.0)) return kNeutralError;
    const cv::Point2f first_normal(-first_unit.y, first_unit.x);
    if (std::max(std::abs((second_a - first_a).dot(first_normal)), std::abs((second_b - first_a).dot(first_normal))) > 2.5) {
        return kNeutralError;
    }
    const double projection_a = (second_a - first_a).dot(first_unit);
    const double projection_b = (second_b - first_a).dot(first_unit);
    const double lower = std::max(0.0, std::min(projection_a, projection_b));
    const double upper = std::min(first_length, std::max(projection_a, projection_b));
    const double overlap = upper - lower;
    if (overlap < 4.0) return kNeutralError;

    auto signature_value = [](const std::vector<cv::Vec3f>& signature, double fraction, int depth) {
        const double position = std::clamp(fraction, 0.0, 1.0) * kSignatureSamples - 0.5;
        const int lower_index = std::clamp(static_cast<int>(std::floor(position)), 0, kSignatureSamples - 1);
        const int upper_index = std::min(kSignatureSamples - 1, lower_index + 1);
        const float blend = static_cast<float>(std::clamp(position - lower_index, 0.0, 1.0));
        return signature[lower_index * kSignatureDepths + depth] * (1.0f - blend)
            + signature[upper_index * kSignatureDepths + depth] * blend;
    };

    double error_sum = 0.0;
    double information_sum = 0.0;
    double sample_count = 0.0;
    const int along_samples = std::max(3, static_cast<int>(std::ceil(overlap / 1.5)));
    for (int sample = 0; sample < along_samples; ++sample) {
        const double along = lower + (sample + 0.5) / along_samples * overlap;
        const cv::Point2f world = first_a + first_unit * along;
        const double first_fraction = along / first_length;
        const double second_fraction = std::clamp((world - second_a).dot(second_unit) / second_length, 0.0, 1.0);
        for (int depth = 0; depth < kSignatureDepths; ++depth) {
            const cv::Vec3f first_value = signature_value(first_signature, first_fraction, depth);
            const cv::Vec3f second_value = signature_value(second_signature, second_fraction, depth);
            const double first_chroma = cv::norm(cv::Vec2f(first_value[1] - 128.0f, first_value[2] - 128.0f));
            const double second_chroma = cv::norm(cv::Vec2f(second_value[1] - 128.0f, second_value[2] - 128.0f));
            const double information = std::clamp(std::max({
                (215.0 - first_value[0]) / 95.0,
                (215.0 - second_value[0]) / 95.0,
                first_chroma / 55.0,
                second_chroma / 55.0,
            }), 0.0, 1.0);
            error_sum += cv::norm(first_value - second_value) / 255.0 * (0.2 + information);
            information_sum += information;
            sample_count += 1.0;
        }
    }
    const double mean_information = information_sum / std::max(1.0, sample_count);
    const double mean_error = error_sum / std::max(1.0, sample_count * (0.2 + mean_information));
    const double confidence = std::clamp(mean_information * std::min(1.0, overlap / 10.0), 0.0, 1.0);
    return kNeutralError + confidence * (mean_error - kNeutralError);
}

void score_poker_textures(const Board& board, const std::vector<Piece>& pieces, std::vector<Candidate>& candidates) {
    for (auto& candidate : candidates) score_candidate_texture(board, pieces, candidate);
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) { return first.total_score < second.total_score; });

    // 180 度视觉检查有时会偏向紧凑但并非矩形的布局；只有存在明显更接近矩形的
    // 合法候选时，才校正这种评分失衡。
    const double best_rectangularity = std::max_element(candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) {
        return first.rectangularity < second.rectangularity;
    })->rectangularity;
    if (best_rectangularity >= candidates.front().rectangularity + 0.015) {
        for (auto& candidate : candidates) candidate.total_score += candidate.geometry_score * 0.09;
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) { return first.total_score < second.total_score; });
    }
}

SolveOutput solve_poker(const cv::Mat& image, const Options& options) {
    const auto started = Clock::now();
    json timings;
    auto stage = Clock::now();
    Board board = prepare_board(image, options);
    timings["board"] = std::chrono::duration<double, std::milli>(Clock::now() - stage).count();
    stage = Clock::now();
    std::vector<Piece> pieces = detect_pieces(board, true);
    prepare_poker_signatures(board, pieces);
    timings["detection"] = std::chrono::duration<double, std::milli>(Clock::now() - stage).count();
    std::optional<Candidate> solution;
    bool texture_search_fallback = false;
    int corner_candidate_count = 0;
    int pattern_candidate_count = 0;
    double pattern_best_rectangularity = 0.0;
    int frame_candidate_count = 0;
    int boundary_candidate_count = 0;
    int scored_candidate_count = 0;
    json candidate_rankings = json::array();
    if (options.solve) {
        stage = Clock::now();
        // 最终纹理和细轮廓评分放在几何搜索之后，并预留固定时间以遵守公开限时。
        const auto deadline = started + std::chrono::milliseconds(std::max(500, options.poker_time_limit_ms - 4000));
        // 此阶段只判断是否存在外框布局；若无框布局耗尽预算，拓扑搜索将无法到达完整状态。
        const auto frame_deadline = std::min(deadline, Clock::now() + std::chrono::milliseconds(std::max(1400, options.poker_time_limit_ms / 4)));
        const auto corner_deadline = std::min(frame_deadline, Clock::now() + std::chrono::milliseconds(700));
        std::vector<Candidate> candidates = generate_corner_candidates(pieces, true, corner_deadline, 256);
        corner_candidate_count = static_cast<int>(candidates.size());
        auto frame_candidates = generate_constraint_candidates(pieces, true, frame_deadline, 256, false, true);
        candidates.insert(candidates.end(), std::make_move_iterator(frame_candidates.begin()), std::make_move_iterator(frame_candidates.end()));
        const bool frame_search_empty = candidates.empty();
        frame_candidate_count = static_cast<int>(frame_candidates.size());

        double minimum_area = pieces.empty() ? 0.0 : pieces.front().area;
        double maximum_area = minimum_area;
        for (const auto& piece : pieces) {
            minimum_area = std::min(minimum_area, piece.area);
            maximum_area = std::max(maximum_area, piece.area);
        }
        const bool needs_dense_events = frame_search_empty && minimum_area > 1.0 && maximum_area / minimum_area > 2.0;
        try {
            // 为穷举拓扑分支保留最后时间片，避免束搜索耗尽预算后 DFS 只能看到少量布局。
            const auto topology_start = deadline - std::chrono::milliseconds(std::max(2200, options.poker_time_limit_ms / 4));
            const auto beam_deadline = frame_search_empty
                ? std::min(topology_start, Clock::now() + std::chrono::milliseconds(std::max(1800, options.poker_time_limit_ms * 35 / 100)))
                : topology_start;
            const int beam_width = frame_search_empty ? 512 : 1024;
            auto beam_candidates = generate_candidates(pieces, true, beam_deadline, 256, beam_width, false);
            candidates.insert(candidates.end(), std::make_move_iterator(beam_candidates.begin()), std::make_move_iterator(beam_candidates.end()));
        } catch (const VisionFailure& failure) {
            if (failure.code != "NO_RECTANGLE_SOLUTION") throw;
            texture_search_fallback = true;
        }
        if (Clock::now() < deadline) {
            const auto pattern_deadline = std::min(deadline, Clock::now() + std::chrono::milliseconds(3500));
            auto pattern_candidates = generate_pattern_topology_candidates(pieces, pattern_deadline, 128, 120000);
            pattern_candidate_count = static_cast<int>(pattern_candidates.size());
            for (const auto& candidate : pattern_candidates) {
                pattern_best_rectangularity = std::max(pattern_best_rectangularity, candidate.rectangularity);
            }
            candidates.insert(candidates.end(), std::make_move_iterator(pattern_candidates.begin()), std::make_move_iterator(pattern_candidates.end()));
        }
        if (Clock::now() < deadline) {
            auto topology_candidates = generate_topology_candidates(pieces, true, deadline, 128, 240000, true);
            candidates.insert(candidates.end(), std::make_move_iterator(topology_candidates.begin()), std::make_move_iterator(topology_candidates.end()));
        }
        // T 形拼缝需要把源边中点对齐到已有有限边事件。该宽搜索仅作回退，
        // 若提前运行，会挤占普通束搜索形成完整无框布局的时间。
        if (candidates.empty() && needs_dense_events && Clock::now() < deadline) {
            auto dense_candidates = generate_constraint_candidates(pieces, true, deadline, 256, true, true);
            frame_candidate_count += static_cast<int>(dense_candidates.size());
            candidates.insert(candidates.end(), std::make_move_iterator(dense_candidates.begin()), std::make_move_iterator(dense_candidates.end()));
        }
        if (candidates.empty() && Clock::now() < deadline) {
            const auto boundary_deadline = std::min(deadline, Clock::now() + std::chrono::milliseconds(std::max(500, options.poker_time_limit_ms / 10)));
            auto boundary_candidates = generate_boundary_candidates(pieces, true, boundary_deadline, 512);
            boundary_candidate_count = static_cast<int>(boundary_candidates.size());
            candidates.insert(candidates.end(), std::make_move_iterator(boundary_candidates.begin()), std::make_move_iterator(boundary_candidates.end()));
        }
        if (candidates.empty()) {
            throw VisionFailure("NO_RECTANGLE_SOLUTION", "No rigid rectangle candidate satisfied the geometry constraints", {{"timed_out", Clock::now() >= deadline}});
        }
        timings["geometry"] = std::chrono::duration<double, std::milli>(Clock::now() - stage).count();
        stage = Clock::now();
        score_poker_textures(board, pieces, candidates);
        scored_candidate_count = static_cast<int>(candidates.size());
        for (size_t index = 0; index < std::min<size_t>(8, candidates.size()); ++index) {
            const auto& candidate = candidates[index];
            candidate_rankings.push_back({
                {"rank", index + 1},
                {"total_score", candidate.total_score},
                {"geometry_score", candidate.geometry_score},
                {"rectangularity", candidate.rectangularity},
                {"gap_area_mm2", candidate.gap},
                {"shared_boundary_mm", candidate.shared},
                {"signature_error", candidate.signature_error},
                {"contour_error", candidate.contour_error},
                {"contour_support_mm", candidate.contour_support},
                {"seam_error", candidate.seam_error},
                {"symmetry_error", candidate.symmetry_error},
                {"hole_ratio", candidate.hole_ratio},
                {"width_mm", candidate.width},
                {"height_mm", candidate.height},
            });
        }
        timings["texture"] = std::chrono::duration<double, std::milli>(Clock::now() - stage).count();
        solution = candidates[std::min<size_t>(options.debug_candidate_rank, candidates.size() - 1)];
    }
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    json diagnostics = {{"backend", "native-cpp"}, {"geometry_scale_px_per_mm", board.geometry_scale}, {"texture_scale_px_per_mm", board.texture_scale}, {"stage_timings_ms", timings}, {"high_resolution_retry", board.high_resolution_retry}, {"input_overlap_detected", board.input_overlap_detected}, {"recovered_occluded_pieces", board.recovered_occluded_pieces}, {"corner_candidate_count", corner_candidate_count}, {"pattern_candidate_count", pattern_candidate_count}, {"pattern_best_rectangularity", pattern_best_rectangularity}, {"frame_candidate_count", frame_candidate_count}, {"boundary_candidate_count", boundary_candidate_count}, {"scored_candidate_count", scored_candidate_count}, {"texture_search_fallback", texture_search_fallback}, {"timed_out", elapsed > options.poker_time_limit_ms}};
    diagnostics["candidate_rankings"] = std::move(candidate_rankings);
    if (solution) diagnostics["peak_candidate_count"] = solution->peak_candidates;
    SolveOutput output;
    output.result = build_result(board, pieces, solution, options, diagnostics, elapsed);
    if (options.debug) output.debug_image = draw_debug(board, pieces, solution, true);
    return output;
}

}  // namespace puzzle
