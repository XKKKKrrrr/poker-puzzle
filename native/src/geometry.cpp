#include "core.hpp"

// 纯刚体几何核心：边对齐、拓扑搜索、矩形约束、重叠检查和布局归一化。

#include <algorithm>
#include <array>
#include <deque>
#include <functional>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_set>

namespace puzzle {
namespace {

struct State {
    std::vector<Placement> placements;
    double priority = 0.0;
    double texture_error = 0.0;
    unsigned topology = 0;
};

cv::Point2f rotate_point(const cv::Point2f& point, double angle) {
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    return {static_cast<float>(point.x * cosine - point.y * sine), static_cast<float>(point.x * sine + point.y * cosine)};
}

Placement rigid_join(const Piece& piece, cv::Point2f source_origin, cv::Point2f source_vector, cv::Point2f target_origin, cv::Point2f target_vector, double error) {
    const double angle = normalize_angle(std::atan2(target_vector.y, target_vector.x) - std::atan2(source_vector.y, source_vector.x));
    const cv::Point2f rotated_origin = rotate_point(source_origin, angle);
    const cv::Point2f translation = target_origin - rotated_origin;
    return {0, transform_polygon(piece.vertices, angle, translation), angle, translation, error};
}

double point_segment_distance(cv::Point2f point, cv::Point2f first, cv::Point2f second) {
    const cv::Point2f vector = second - first;
    const double denominator = vector.dot(vector);
    const double ratio = denominator > 1e-9 ? std::clamp((point - first).dot(vector) / denominator, 0.0, 1.0) : 0.0;
    return cv::norm(point - (first + vector * ratio));
}

double polygon_distance(const std::vector<cv::Point2f>& first, const std::vector<cv::Point2f>& second) {
    double distance = 1e9;
    for (const auto& point : first) for (const auto& edge : polygon_edges(second)) distance = std::min(distance, point_segment_distance(point, edge.first, edge.second));
    for (const auto& point : second) for (const auto& edge : polygon_edges(first)) distance = std::min(distance, point_segment_distance(point, edge.first, edge.second));
    return distance;
}

double shared_boundary(const std::vector<cv::Point2f>& first, const std::vector<cv::Point2f>& second) {
    double shared = 0.0;
    for (const auto& a : polygon_edges(first)) {
        const cv::Point2f av = a.second - a.first;
        const double al = cv::norm(av);
        if (al < 1e-6) continue;
        const cv::Point2f unit = av * (1.0 / al);
        for (const auto& b : polygon_edges(second)) {
            const cv::Point2f bv = b.second - b.first;
            const double bl = cv::norm(bv);
            if (bl < 1e-6 || unit.dot(bv * (1.0 / bl)) > -std::cos(10.0 * CV_PI / 180.0)) continue;
            if (point_segment_distance(b.first, a.first, a.second) > 2.0 && point_segment_distance(b.second, a.first, a.second) > 2.0) continue;
            const double first_projection = (b.first - a.first).dot(unit);
            const double second_projection = (b.second - a.first).dot(unit);
            const double lower = std::max(0.0, std::min(first_projection, second_projection));
            const double upper = std::min(al, std::max(first_projection, second_projection));
            shared += std::max(0.0, upper - lower);
        }
    }
    return shared;
}

std::string state_key(const State& state) {
    std::vector<const Placement*> ordered;
    for (const auto& placement : state.placements) ordered.push_back(&placement);
    std::sort(ordered.begin(), ordered.end(), [](auto first, auto second) { return first->piece_index < second->piece_index; });
    const cv::Point2f anchor = polygon_centroid(ordered.front()->vertices);
    const double anchor_angle = ordered.front()->angle;
    std::ostringstream key;
    for (const auto* placement : ordered) {
        const cv::Point2f center = polygon_centroid(placement->vertices);
        key << placement->piece_index << ':' << std::lround((center.x - anchor.x) / 2.0) << ':' << std::lround((center.y - anchor.y) / 2.0) << ':' << std::lround(normalize_angle(placement->angle - anchor_angle) / (4.0 * CV_PI / 180.0)) << ';';
    }
    return key.str();
}

std::string constraint_state_key(const State& state) {
    std::vector<const Placement*> ordered;
    for (const auto& placement : state.placements) ordered.push_back(&placement);
    std::sort(ordered.begin(), ordered.end(), [](auto first, auto second) { return first->piece_index < second->piece_index; });
    std::ostringstream key;
    for (const auto* placement : ordered) {
        const cv::Point2f center = polygon_centroid(placement->vertices);
        key << placement->piece_index << ':' << std::lround(center.x) << ':' << std::lround(center.y) << ':' << std::lround(placement->angle / (5.0 * CV_PI / 180.0)) << ';';
    }
    return key.str();
}

double state_overlap(const State& state) {
    double overlap = 0.0;
    for (size_t i = 0; i < state.placements.size(); ++i) for (size_t j = i + 1; j < state.placements.size(); ++j) overlap += overlap_area(state.placements[i].vertices, state.placements[j].vertices);
    return overlap;
}

double rounded_state_overlap(const State& state) {
    double overlap = 0.0;
    for (size_t first_index = 0; first_index < state.placements.size(); ++first_index) {
        std::vector<cv::Point2f> first = state.placements[first_index].vertices;
        for (auto& point : first) {
            point.x = std::round(point.x * 1000.0f);
            point.y = std::round(point.y * 1000.0f);
        }
        for (size_t second_index = first_index + 1; second_index < state.placements.size(); ++second_index) {
            std::vector<cv::Point2f> second = state.placements[second_index].vertices;
            for (auto& point : second) {
                point.x = std::round(point.x * 1000.0f);
                point.y = std::round(point.y * 1000.0f);
            }
            overlap += overlap_area(first, second) / 1e6;
        }
    }
    return overlap;
}

bool separate_state_overlaps(State& state) {
    for (int iteration = 0; iteration < 300; ++iteration) {
        bool moved = false;
        for (size_t first_index = 0; first_index < state.placements.size(); ++first_index) {
            for (size_t second_index = first_index + 1; second_index < state.placements.size(); ++second_index) {
                auto& first = state.placements[first_index];
                auto& second = state.placements[second_index];
                std::vector<cv::Point2f> rounded_first = first.vertices;
                std::vector<cv::Point2f> rounded_second = second.vertices;
                for (auto& point : rounded_first) {
                    point.x = std::round(point.x * 1000.0f);
                    point.y = std::round(point.y * 1000.0f);
                }
                for (auto& point : rounded_second) {
                    point.x = std::round(point.x * 1000.0f);
                    point.y = std::round(point.y * 1000.0f);
                }
                const double overlap = std::max(overlap_area(first.vertices, second.vertices), overlap_area(rounded_first, rounded_second) / 1e6);
                if (overlap <= 1e-9) continue;
                cv::Point2f direction = polygon_centroid(first.vertices) - polygon_centroid(second.vertices);
                const double length = cv::norm(direction);
                direction = length > 1e-9 ? direction * (1.0 / length) : cv::Point2f(1.0f, 0.0f);
                const double step = std::min(0.25, std::max(0.01, std::sqrt(overlap) * 0.025));
                const cv::Point2f shift = direction * step;
                for (auto& point : first.vertices) point += shift;
                for (auto& point : second.vertices) point -= shift;
                first.translation += shift;
                second.translation -= shift;
                moved = true;
            }
        }
        if (!moved) break;
    }
    return state_overlap(state) <= 1e-9 && rounded_state_overlap(state) <= 1e-9;
}

double state_priority(const State& state, bool poker, bool texture_guided = false) {
    std::vector<cv::Point2f> points;
    double area = 0.0;
    for (const auto& placement : state.placements) {
        points.insert(points.end(), placement.vertices.begin(), placement.vertices.end());
        area += std::abs(polygon_area(placement.vertices));
    }
    const cv::RotatedRect rectangle = cv::minAreaRect(points);
    const double rectangle_area = std::max(1.0f, rectangle.size.width * rectangle.size.height);
    if (!poker) {
        std::vector<cv::Point2f> hull;
        cv::convexHull(points, hull);
        const double rectangularity = std::abs(polygon_area(hull)) / rectangle_area;
        return state_overlap(state) * 3.0 + (1.0 - rectangularity) * 80.0 - state.placements.size() * 100.0;
    }
    return state_overlap(state) * 20.0 + std::max(0.0, rectangle_area - area) / rectangle_area * 20.0 + (texture_guided ? state.texture_error * 12.0 : 0.0) - state.placements.size() * 2.0;
}

bool contains_piece(const State& state, int index) {
    return std::any_of(state.placements.begin(), state.placements.end(), [&](const Placement& placement) { return placement.piece_index == index; });
}

unsigned topology_link(int first, int second) {
    if (first > second) std::swap(first, second);
    const int index = first * (2 * kMaxPieces - first - 1) / 2 + second - first - 1;
    return 1u << index;
}

bool connected(const std::vector<std::pair<int, int>>& links, int count) {
    if (count == 0) return false;
    std::set<int> reached = {0};
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto [first, second] : links) {
            if (reached.count(first) || reached.count(second)) {
                const auto before = reached.size();
                reached.insert(first);
                reached.insert(second);
                changed |= reached.size() != before;
            }
        }
    }
    return static_cast<int>(reached.size()) == count;
}

std::optional<Candidate> evaluate_state(const State& state, const std::vector<Piece>& pieces, bool poker) {
    Candidate candidate;
    candidate.placements = state.placements;
    std::vector<cv::Point2f> all_points;
    double total_area = 0.0;
    for (const auto& placement : state.placements) {
        all_points.insert(all_points.end(), placement.vertices.begin(), placement.vertices.end());
        total_area += pieces[placement.piece_index].area;
    }
    candidate.rectangle = cv::minAreaRect(all_points);
    candidate.width = std::max(candidate.rectangle.size.width, candidate.rectangle.size.height);
    candidate.height = std::min(candidate.rectangle.size.width, candidate.rectangle.size.height);
    const bool dimensions_ok = poker ? (candidate.width >= 82.0 && candidate.width <= 96.0 && candidate.height >= 45.0 && candidate.height <= 69.0) : (candidate.width >= 86.0 && candidate.width <= 126.0 && candidate.height >= 46.0 && candidate.height <= 98.0);
    if (!dimensions_ok) return std::nullopt;
    for (size_t i = 0; i < state.placements.size(); ++i) {
        for (size_t j = i + 1; j < state.placements.size(); ++j) {
            const auto& first = state.placements[i];
            const auto& second = state.placements[j];
            candidate.overlap += overlap_area(first.vertices, second.vertices);
            const double shared = shared_boundary(first.vertices, second.vertices);
            if (shared >= 4.0 || polygon_distance(first.vertices, second.vertices) <= 2.5) {
                candidate.adjacency.emplace_back(first.piece_index, second.piece_index);
                candidate.shared += shared;
                double endpoint_gap = 0.0;
                for (const auto& first_edge : polygon_edges(first.vertices)) for (const auto& second_edge : polygon_edges(second.vertices)) {
                    endpoint_gap = std::max(endpoint_gap, std::min({cv::norm(first_edge.first - second_edge.first), cv::norm(first_edge.first - second_edge.second), cv::norm(first_edge.second - second_edge.first), cv::norm(first_edge.second - second_edge.second)}));
                }
                candidate.max_vertex_gap = std::max(candidate.max_vertex_gap, std::min(endpoint_gap, kMaxVertexGapMm));
            }
        }
    }
    if (candidate.overlap > kOverlapToleranceMm2 || !connected(candidate.adjacency, static_cast<int>(pieces.size()))) return std::nullopt;
    candidate.overlap = 0.0;
    const double rectangle_area = candidate.width * candidate.height;
    const double union_area = total_area - candidate.overlap;
    candidate.rectangularity = union_area / std::max(1.0, rectangle_area);
    candidate.gap = std::max(0.0, rectangle_area - union_area);
    // 完整扑克牌必须覆盖整个矩形；仅检查包围盒会让松散但视觉错误的布局通过。
    const double minimum_rectangularity = poker ? 0.82 : 0.90;
    if (candidate.rectangularity < minimum_rectangularity) return std::nullopt;

    cv::Point2f box_points[4];
    candidate.rectangle.points(box_points);
    int longest_index = 0;
    double longest = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double length = cv::norm(box_points[(i + 1) % 4] - box_points[i]);
        if (length > longest) {
            longest = length;
            longest_index = i;
        }
    }
    const cv::Point2f long_vector = box_points[(longest_index + 1) % 4] - box_points[longest_index];
    const double normalization_angle = -std::atan2(long_vector.y, long_vector.x);
    const cv::Point2f target_center(0.0f, -90.0f);
    for (auto& placement : candidate.placements) {
        std::vector<cv::Point2f> normalized;
        for (const auto& point : placement.vertices) normalized.push_back(rotate_point(point - candidate.rectangle.center, normalization_angle) + target_center);
        placement.vertices = normalized;
        placement.angle = normalize_angle(placement.angle + normalization_angle);
        placement.translation = rotate_point(placement.translation - candidate.rectangle.center, normalization_angle) + target_center;
        candidate.normalized_vertices.insert(candidate.normalized_vertices.end(), normalized.begin(), normalized.end());
    }
    const double target_width = poker ? 87.0 : (total_area > 7000.0 ? 120.0 : 90.0);
    const double target_height = poker ? 56.5 : (total_area > 7000.0 ? 90.0 : 50.0);
    const double dimension_error = std::abs(candidate.width - target_width) + std::abs(candidate.height - target_height);
    candidate.geometry_score = (1.0 - std::min(1.0, candidate.rectangularity)) * 1200.0 + dimension_error * 18.0 + candidate.gap * 0.02 + candidate.overlap * 100.0 - candidate.shared * 0.03;
    candidate.total_score = candidate.geometry_score;
    return candidate;
}

struct BoundarySide {
    cv::Point2f origin;
    cv::Point2f direction;
    double length;
};

std::array<BoundarySide, 4> boundary_sides(double width, double height) {
    return {{{{-static_cast<float>(width / 2), static_cast<float>(height / 2)}, {1, 0}, width},
             {{static_cast<float>(width / 2), static_cast<float>(height / 2)}, {0, -1}, height},
             {{static_cast<float>(width / 2), -static_cast<float>(height / 2)}, {-1, 0}, width},
             {{-static_cast<float>(width / 2), -static_cast<float>(height / 2)}, {0, 1}, height}}};
}
double boundary_frontier(const State& state, double width, double height, double tolerance = 5.0) {
    std::vector<std::pair<double, double>> intervals;
    double base = 0.0;
    const double perimeter = 2.0 * (width + height);
    for (const auto& side : boundary_sides(width, height)) {
        const cv::Point2f normal(-side.direction.y, side.direction.x);
        for (const auto& placement : state.placements) for (const auto& edge : polygon_edges(placement.vertices)) {
            const double first_distance = std::abs((edge.first - side.origin).dot(normal));
            const double second_distance = std::abs((edge.second - side.origin).dot(normal));
            if (std::max(first_distance, second_distance) > tolerance) continue;
            const double first = (edge.first - side.origin).dot(side.direction);
            const double second = (edge.second - side.origin).dot(side.direction);
            const double lower = std::max(0.0, std::min(first, second));
            const double upper = std::min(side.length, std::max(first, second));
            if (upper - lower >= 4.0) intervals.emplace_back(std::max(0.0, base + lower - tolerance), std::min(perimeter, base + upper + tolerance));
        }
        base += side.length;
    }
    std::sort(intervals.begin(), intervals.end());
    double frontier = 0.0;
    for (const auto& interval : intervals) {
        if (interval.first > frontier + tolerance) break;
        frontier = std::max(frontier, interval.second);
    }
    return std::min(frontier, perimeter);
}

std::tuple<cv::Point2f, cv::Point2f, double> perimeter_point(double distance, double width, double height) {
    double base = 0.0;
    for (const auto& side : boundary_sides(width, height)) {
        if (distance <= base + side.length + 1e-6) return {side.origin + side.direction * (distance - base), side.direction, side.length - (distance - base)};
        base += side.length;
    }
    return {{-static_cast<float>(width / 2), static_cast<float>(height / 2)}, {1, 0}, width};
}

bool inside_frame(const std::vector<cv::Point2f>& polygon, double width, double height, double tolerance = 2.0) {
    return std::all_of(polygon.begin(), polygon.end(), [&](const cv::Point2f& point) {
        return std::abs(point.x) <= width / 2.0 + tolerance && std::abs(point.y) <= height / 2.0 + tolerance;
    });
}

double frame_support(const std::vector<cv::Point2f>& polygon, double width, double height, double tolerance = 2.0) {
    double support = 0.0;
    for (const auto& side : boundary_sides(width, height)) {
        const cv::Point2f normal(-side.direction.y, side.direction.x);
        for (const auto& edge : polygon_edges(polygon)) {
            const cv::Point2f vector = edge.second - edge.first;
            const double length = cv::norm(vector);
            if (length < 4.0 || std::abs(vector.dot(side.direction) / length) < std::cos(8.0 * CV_PI / 180.0)) continue;
            if (std::max(std::abs((edge.first - side.origin).dot(normal)), std::abs((edge.second - side.origin).dot(normal))) > tolerance) continue;
            const double first = (edge.first - side.origin).dot(side.direction);
            const double second = (edge.second - side.origin).dot(side.direction);
            support += std::max(0.0, std::min(side.length, std::max(first, second)) - std::max(0.0, std::min(first, second)));
        }
    }
    return support;
}

unsigned state_mask(const State& state) {
    unsigned mask = 0;
    for (const auto& placement : state.placements) mask |= 1u << placement.piece_index;
    return mask;
}

std::string frame_state_key(const State& state) {
    std::vector<const Placement*> ordered;
    for (const auto& placement : state.placements) ordered.push_back(&placement);
    std::sort(ordered.begin(), ordered.end(), [](auto first, auto second) { return first->piece_index < second->piece_index; });
    std::ostringstream key;
    for (const auto* placement : ordered) {
        const cv::Point2f center = polygon_centroid(placement->vertices);
        key << placement->piece_index << ':' << std::lround(center.x) << ':' << std::lround(center.y) << ':' << std::lround(placement->angle / (3.0 * CV_PI / 180.0)) << ';';
    }
    return key.str();
}

double frame_state_priority(const State& state, double width, double height) {
    double support = 0.0;
    double join_error = 0.0;
    for (const auto& placement : state.placements) {
        support += frame_support(placement.vertices, width, height);
        join_error += placement.join_error;
    }
    return state_overlap(state) * 100.0 + join_error * 0.2 - support * 0.35;
}

void add_unique_event(std::vector<cv::Point2f>& events, cv::Point2f point, double tolerance = 0.75) {
    if (std::none_of(events.begin(), events.end(), [&](const cv::Point2f& existing) { return cv::norm(existing - point) <= tolerance; })) {
        events.push_back(point);
    }
}

std::vector<cv::Point2f> edge_events(const State& state, cv::Point2f first, cv::Point2f second, double line_tolerance = 2.5) {
    std::vector<cv::Point2f> events = {first, (first + second) * 0.5f, second};
    const cv::Point2f vector = second - first;
    const double length = cv::norm(vector);
    if (length < 1e-6) return events;
    const cv::Point2f unit = vector * (1.0 / length);
    const cv::Point2f normal(-unit.y, unit.x);
    for (const auto& placement : state.placements) {
        for (const auto& vertex : placement.vertices) {
            const double along = (vertex - first).dot(unit);
            if (along > 1.0 && along < length - 1.0 && std::abs((vertex - first).dot(normal)) <= line_tolerance) {
                add_unique_event(events, first + unit * along);
            }
        }
        for (const auto& edge : polygon_edges(placement.vertices)) {
            const cv::Point2f edge_vector = edge.second - edge.first;
            const double denominator = vector.x * edge_vector.y - vector.y * edge_vector.x;
            if (std::abs(denominator) < 1e-6) continue;
            const cv::Point2f offset = edge.first - first;
            const double target_ratio = (offset.x * edge_vector.y - offset.y * edge_vector.x) / denominator;
            const double edge_ratio = (offset.x * vector.y - offset.y * vector.x) / denominator;
            if (target_ratio > 0.02 && target_ratio < 0.98 && edge_ratio >= -0.02 && edge_ratio <= 1.02) {
                add_unique_event(events, first + vector * target_ratio);
            }
        }
    }
    std::sort(events.begin(), events.end(), [&](cv::Point2f a, cv::Point2f b) { return (a - first).dot(unit) < (b - first).dot(unit); });
    return events;
}

std::vector<std::pair<double, double>> constraint_dimensions(const std::vector<Piece>& pieces, bool poker) {
    if (poker) return {{87.0, 56.5}, {89.0, 57.0}, {85.0, 56.0}, {87.0, 59.0}};
    const double total_area = std::accumulate(pieces.begin(), pieces.end(), 0.0, [](double sum, const Piece& piece) { return sum + piece.area; });
    return total_area > 7000.0
        ? std::vector<std::pair<double, double>>{{120.0, 90.0}, {119.0, 90.0}, {120.0, 89.0}, {120.0, 91.0}}
        : std::vector<std::pair<double, double>>{{90.0, 50.0}, {91.0, 50.0}, {92.0, 50.0}, {90.0, 51.0}};
}

double triangle_cross(cv::Point2f first, cv::Point2f second, cv::Point2f third) {
    return (second.x - first.x) * (third.y - first.y) - (second.y - first.y) * (third.x - first.x);
}

bool point_in_triangle(cv::Point2f point, const std::array<cv::Point2f, 3>& triangle) {
    constexpr double kEpsilon = 1e-7;
    return triangle_cross(triangle[0], triangle[1], point) >= -kEpsilon
        && triangle_cross(triangle[1], triangle[2], point) >= -kEpsilon
        && triangle_cross(triangle[2], triangle[0], point) >= -kEpsilon;
}

std::vector<std::array<cv::Point2f, 3>> triangulate_polygon(const std::vector<cv::Point2f>& polygon) {
    std::vector<std::array<cv::Point2f, 3>> triangles;
    if (polygon.size() < 3) return triangles;
    std::vector<int> indices(polygon.size());
    std::iota(indices.begin(), indices.end(), 0);
    if (polygon_area(polygon) < 0.0) std::reverse(indices.begin(), indices.end());
    while (indices.size() > 3) {
        bool clipped = false;
        for (size_t index = 0; index < indices.size(); ++index) {
            const int previous = indices[(index + indices.size() - 1) % indices.size()];
            const int current = indices[index];
            const int following = indices[(index + 1) % indices.size()];
            const std::array<cv::Point2f, 3> ear = {polygon[previous], polygon[current], polygon[following]};
            if (triangle_cross(ear[0], ear[1], ear[2]) <= 1e-7) continue;
            bool contains_vertex = false;
            for (const int candidate : indices) {
                if (candidate == previous || candidate == current || candidate == following) continue;
                if (point_in_triangle(polygon[candidate], ear)) {
                    contains_vertex = true;
                    break;
                }
            }
            if (contains_vertex) continue;
            triangles.push_back(ear);
            indices.erase(indices.begin() + index);
            clipped = true;
            break;
        }
        if (!clipped) return {};
    }
    triangles.push_back({polygon[indices[0]], polygon[indices[1]], polygon[indices[2]]});
    return triangles;
}

struct SeamConstraint {
    size_t piece_index;
    size_t vertex_index;
    size_t other_index;
    size_t edge_index;
};

State refine_constraint_state(const State& initial, const std::vector<Piece>& pieces, Clock::time_point deadline) {
    State state = initial;
    std::vector<std::pair<size_t, size_t>> neighbors;
    std::vector<SeamConstraint> seams;
    for (size_t first = 0; first < state.placements.size(); ++first) {
        for (size_t second = first + 1; second < state.placements.size(); ++second) {
            if (polygon_distance(state.placements[first].vertices, state.placements[second].vertices) <= 14.0) neighbors.emplace_back(first, second);
        }
        for (size_t vertex_index = 0; vertex_index < state.placements[first].vertices.size(); ++vertex_index) {
            const cv::Point2f vertex = state.placements[first].vertices[vertex_index];
            double best_distance = 1e9;
            SeamConstraint best{};
            for (size_t other = 0; other < state.placements.size(); ++other) {
                if (other == first) continue;
                const auto edges = polygon_edges(state.placements[other].vertices);
                for (size_t edge_index = 0; edge_index < edges.size(); ++edge_index) {
                    const cv::Point2f vector = edges[edge_index].second - edges[edge_index].first;
                    const double denominator = vector.dot(vector);
                    const double projection = denominator > 1e-9 ? (vertex - edges[edge_index].first).dot(vector) / denominator : 0.0;
                    if (projection < -0.08 || projection > 1.08) continue;
                    const double distance = point_segment_distance(vertex, edges[edge_index].first, edges[edge_index].second);
                    if (distance < best_distance) {
                        best_distance = distance;
                        best = {first, vertex_index, other, edge_index};
                    }
                }
            }
            if (best_distance <= 6.0) seams.push_back(best);
        }
    }

    const State reference = state;
    auto rebuild = [&](State& current) {
        for (auto& placement : current.placements) placement.vertices = transform_polygon(pieces[placement.piece_index].vertices, placement.angle, placement.translation);
    };
    auto objective = [&](const State& current) {
        std::vector<cv::Point2f> points;
        for (const auto& placement : current.placements) points.insert(points.end(), placement.vertices.begin(), placement.vertices.end());
        std::vector<cv::Point2f> hull;
        cv::convexHull(points, hull);
        const cv::RotatedRect rectangle = cv::minAreaRect(points);
        const double width = std::max(rectangle.size.width, rectangle.size.height);
        const double height = std::min(rectangle.size.width, rectangle.size.height);
        const double rectangle_area = std::max(1.0, width * height);
        const double hull_area = std::abs(polygon_area(hull));
        const double target_width = std::accumulate(pieces.begin(), pieces.end(), 0.0, [](double area, const Piece& piece) { return area + piece.area; }) > 7000.0 ? 120.0 : 90.0;
        const double target_height = target_width > 100.0 ? 90.0 : 50.0;
        double score = std::pow((width - target_width) * 2.0, 2) + std::pow((height - target_height) * 2.0, 2) + std::max(0.0, rectangle_area - hull_area) * 0.2025 + state_overlap(current) * 9.0;
        for (const auto& [first, second] : neighbors) score += std::pow((polygon_distance(current.placements[first].vertices, current.placements[second].vertices) - 0.15) * 3.0, 2);
        for (const auto& seam : seams) {
            const auto edges = polygon_edges(current.placements[seam.other_index].vertices);
            const double distance = point_segment_distance(current.placements[seam.piece_index].vertices[seam.vertex_index], edges[seam.edge_index].first, edges[seam.edge_index].second);
            score += distance * distance * 12.25;
        }
        for (size_t index = 0; index < current.placements.size(); ++index) {
            const auto& placement = current.placements[index];
            const auto& original = reference.placements[index];
            score += std::pow(normalize_angle(placement.angle - original.angle) * 0.02, 2) + cv::norm(placement.translation - original.translation) * 0.0004;
        }
        return score;
    };

    double best_score = objective(state);
    for (int sweep = 0; sweep < 7 && Clock::now() < deadline; ++sweep) {
        const double angle_step = (2.5 * CV_PI / 180.0) * std::pow(0.6, sweep);
        const double translation_step = 3.0 * std::pow(0.6, sweep);
        for (size_t index = 1; index < state.placements.size() && Clock::now() < deadline; ++index) {
            for (int parameter = 0; parameter < 3; ++parameter) {
                State best_state = state;
                for (double sign : {-1.0, 1.0}) {
                    State trial = state;
                    if (parameter == 0) trial.placements[index].angle = normalize_angle(trial.placements[index].angle + sign * angle_step);
                    else if (parameter == 1) trial.placements[index].translation.x += sign * translation_step;
                    else trial.placements[index].translation.y += sign * translation_step;
                    rebuild(trial);
                    const double score = objective(trial);
                    if (score < best_score) {
                        best_score = score;
                        best_state = std::move(trial);
                    }
                }
                state = std::move(best_state);
            }
        }
    }
    return state;
}

}  // namespace

double polygon_area(const std::vector<cv::Point2f>& polygon) {
    double area = 0.0;
    for (size_t i = 0; i < polygon.size(); ++i) area += polygon[i].x * polygon[(i + 1) % polygon.size()].y - polygon[(i + 1) % polygon.size()].x * polygon[i].y;
    return area * 0.5;
}

cv::Point2f polygon_centroid(const std::vector<cv::Point2f>& polygon) {
    const double area = polygon_area(polygon);
    if (std::abs(area) < 1e-9) {
        cv::Point2f center;
        for (const auto& point : polygon) center += point;
        return center * (1.0f / std::max<size_t>(1, polygon.size()));
    }
    double x = 0.0, y = 0.0;
    for (size_t i = 0; i < polygon.size(); ++i) {
        const auto& first = polygon[i];
        const auto& second = polygon[(i + 1) % polygon.size()];
        const double cross = first.x * second.y - second.x * first.y;
        x += (first.x + second.x) * cross;
        y += (first.y + second.y) * cross;
    }
    return {static_cast<float>(x / (6.0 * area)), static_cast<float>(y / (6.0 * area))};
}

std::vector<std::pair<cv::Point2f, cv::Point2f>> polygon_edges(const std::vector<cv::Point2f>& polygon) {
    std::vector<std::pair<cv::Point2f, cv::Point2f>> result;
    for (size_t i = 0; i < polygon.size(); ++i) result.emplace_back(polygon[i], polygon[(i + 1) % polygon.size()]);
    return result;
}

std::vector<cv::Point2f> transform_polygon(const std::vector<cv::Point2f>& polygon, double angle, const cv::Point2f& translation) {
    std::vector<cv::Point2f> result;
    for (const auto& point : polygon) result.push_back(rotate_point(point, angle) + translation);
    return result;
}

double normalize_angle(double angle) {
    while (angle < -CV_PI) angle += 2.0 * CV_PI;
    while (angle >= CV_PI) angle -= 2.0 * CV_PI;
    return angle;
}

double polygon_area_double(const std::vector<cv::Point2d>& polygon) {
    double area = 0.0;
    for (size_t index = 0; index < polygon.size(); ++index) area += polygon[index].x * polygon[(index + 1) % polygon.size()].y - polygon[(index + 1) % polygon.size()].x * polygon[index].y;
    return area * 0.5;
}

double cross_product(cv::Point2d first, cv::Point2d second) {
    return first.x * second.y - first.y * second.x;
}

std::vector<cv::Point2d> clip_convex_polygon(const std::vector<cv::Point2d>& subject, const std::vector<cv::Point2d>& clip) {
    constexpr double kClipEpsilon = 1e-7;
    std::vector<cv::Point2d> output = subject;
    const double orientation = polygon_area_double(clip) >= 0.0 ? 1.0 : -1.0;
    for (size_t index = 0; index < clip.size() && !output.empty(); ++index) {
        const cv::Point2d first = clip[index];
        const cv::Point2d second = clip[(index + 1) % clip.size()];
        const cv::Point2d edge = second - first;
        std::vector<cv::Point2d> input = std::move(output);
        output.clear();
        cv::Point2d previous = input.back();
        double previous_side = orientation * cross_product(edge, previous - first);
        bool previous_inside = previous_side >= -kClipEpsilon;
        for (const auto& current : input) {
            const double current_side = orientation * cross_product(edge, current - first);
            const bool current_inside = current_side >= -kClipEpsilon;
            if (current_inside != previous_inside) {
                const double denominator = previous_side - current_side;
                if (std::abs(denominator) > 1e-12) {
                    const double ratio = previous_side / denominator;
                    output.push_back(previous + (current - previous) * ratio);
                }
            }
            if (current_inside) output.push_back(current);
            previous = current;
            previous_side = current_side;
            previous_inside = current_inside;
        }
    }
    return output;
}

double convex_overlap_area(const std::vector<cv::Point2f>& first, const std::vector<cv::Point2f>& second) {
    std::vector<cv::Point2d> first_double(first.begin(), first.end());
    std::vector<cv::Point2d> second_double(second.begin(), second.end());
    const std::vector<cv::Point2d> intersection = clip_convex_polygon(first_double, second_double);
    return intersection.size() >= 3 ? std::abs(polygon_area_double(intersection)) : 0.0;
}

double overlap_area(const std::vector<cv::Point2f>& first, const std::vector<cv::Point2f>& second) {
    if (cv::isContourConvex(first) && cv::isContourConvex(second)) {
        return convex_overlap_area(first, second);
    }
    double area = 0.0;
    std::vector<std::vector<cv::Point2f>> first_parts;
    std::vector<std::vector<cv::Point2f>> second_parts;
    for (const auto& triangle : triangulate_polygon(first)) first_parts.emplace_back(triangle.begin(), triangle.end());
    for (const auto& triangle : triangulate_polygon(second)) second_parts.emplace_back(triangle.begin(), triangle.end());
    for (const auto& first_part : first_parts) {
        for (const auto& second_part : second_parts) {
            area += convex_overlap_area(first_part, second_part);
        }
    }
    return area;
}

std::vector<Candidate> generate_candidates(const std::vector<Piece>& pieces, bool poker, Clock::time_point deadline, int max_candidates, int beam_width, bool texture_guided) {
    const bool use_texture = texture_guided && poker && std::any_of(pieces.begin(), pieces.end(), [](const Piece& piece) { return !piece.edge_signatures.empty(); });
    std::vector<State> states;
    if (poker) {
        for (size_t index = 0; index < pieces.size(); ++index) states.push_back({{{static_cast<int>(index), pieces[index].vertices, 0.0, {0, 0}, 0.0}}, 0.0});
    } else {
        const auto anchor = std::max_element(pieces.begin(), pieces.end(), [](const Piece& first, const Piece& second) { return first.area < second.area; });
        const int anchor_index = static_cast<int>(std::distance(pieces.begin(), anchor));
        states.push_back({{{anchor_index, anchor->vertices, 0.0, {0, 0}, 0.0}}, 0.0});
    }
    int peak = static_cast<int>(states.size());
    int first_layer_after_side_check = 0;
    int first_layer_after_overlap_check = 0;
    int first_layer_unique = 0;
    while (!states.empty() && states.front().placements.size() < pieces.size() && Clock::now() < deadline) {
        std::vector<State> expanded;
        std::unordered_set<std::string> keys;
        for (const auto& state : states) {
            for (size_t piece_index = 0; piece_index < pieces.size(); ++piece_index) {
                if (contains_piece(state, static_cast<int>(piece_index))) continue;
                const auto source_edges = polygon_edges(pieces[piece_index].vertices);
                for (const auto& target_placement : state.placements) {
                    const auto target_edges = polygon_edges(target_placement.vertices);
                    for (size_t source_index = 0; source_index < source_edges.size(); ++source_index) for (size_t target_index = 0; target_index < target_edges.size(); ++target_index) {
                        const auto& source = source_edges[source_index];
                        const auto& target = target_edges[target_index];
                        const cv::Point2f source_vector = source.second - source.first;
                        const cv::Point2f target_vector = target.second - target.first;
                        const double source_length = cv::norm(source_vector);
                        const double target_length = cv::norm(target_vector);
                        if (std::min(source_length, target_length) < 7.5 || (poker && std::max(source_length, target_length) / std::min(source_length, target_length) > 2.8)) continue;
                        const cv::Point2f outward(target_vector.y / target_length, -target_vector.x / target_length);
                        std::vector<std::pair<cv::Point2f, cv::Point2f>> alignments = poker
                            ? std::vector<std::pair<cv::Point2f, cv::Point2f>>{{source.first, target.second}, {source.second, target.first}, {(source.first + source.second) * 0.5f, (target.first + target.second) * 0.5f}}
                            : std::vector<std::pair<cv::Point2f, cv::Point2f>>{{source.first, target.first}, {source.first, target.second}, {source.second, target.first}, {source.second, target.second}};
                        // T 形拼缝只需考虑已有共线顶点和边交点。这些是有限的几何事件，
                        // 不需要按坐标进行高内存、高耗时的密集扫描。
                        const auto events = edge_events(state, target.first, target.second);
                        for (size_t event_index = 1; event_index + 1 < events.size(); ++event_index) {
                            const auto& event = events[event_index];
                            if (cv::norm(event - (target.first + target.second) * 0.5f) <= 0.75) continue;
                            alignments.emplace_back(source.first, event);
                            alignments.emplace_back(source.second, event);
                        }
                        const std::vector<double> gaps = poker ? std::vector<double>{0.2, 0.5, 0.8} : std::vector<double>{0.0};
                        for (double gap : gaps) for (const auto& alignment : alignments) {
                            Placement placed = rigid_join(pieces[piece_index], alignment.first, source_vector, alignment.second + outward * gap, -target_vector, std::abs(source_length - target_length));
                            placed.piece_index = static_cast<int>(piece_index);
                            if (!poker) {
                                const cv::Point2f target_center = polygon_centroid(target_placement.vertices);
                                const cv::Point2f placed_center = polygon_centroid(placed.vertices);
                                const double target_side = triangle_cross(target.first, target.second, target_center);
                                const double placed_side = triangle_cross(target.first, target.second, placed_center);
                                if (target_side * placed_side > 1.0) continue;
                                const cv::Point2f target_unit = target_vector * (1.0 / target_length);
                                const auto placed_source = polygon_edges(placed.vertices)[source_index];
                                const double first_projection = (placed_source.first - target.first).dot(target_unit);
                                const double second_projection = (placed_source.second - target.first).dot(target_unit);
                                const double shared = std::max(0.0, std::min(target_length, std::max(first_projection, second_projection)) - std::max(0.0, std::min(first_projection, second_projection)));
                                if (shared < 8.0) continue;
                            }
                            if (!poker && state.placements.size() == 1) ++first_layer_after_side_check;
                            const double texture_error = poker ? poker_edge_texture_error(pieces[piece_index], source_index, pieces[target_placement.piece_index], target_index) : 0.0;
                            State next = state;
                            next.placements.push_back(std::move(placed));
                            next.topology |= topology_link(static_cast<int>(piece_index), target_placement.piece_index);
                            if (use_texture) next.texture_error += texture_error + std::abs(source_length - target_length) / 30.0;
                            if (state_overlap(next) > (poker ? 8.0 : 160.0)) continue;
                            if (!poker && state.placements.size() == 1) ++first_layer_after_overlap_check;
                            const std::string key = poker ? state_key(next) : constraint_state_key(next);
                            if (!keys.insert(key).second) continue;
                            if (!poker && state.placements.size() == 1) ++first_layer_unique;
                            next.priority = state_priority(next, poker, use_texture);
                            expanded.push_back(std::move(next));
                            if (Clock::now() >= deadline) break;
                        }
                        if (Clock::now() >= deadline) break;
                    }
                    if (Clock::now() >= deadline) break;
                }
                if (Clock::now() >= deadline) break;
            }
            if (Clock::now() >= deadline) break;
        }
        std::sort(expanded.begin(), expanded.end(), [](const State& first, const State& second) { return first.priority < second.priority; });
        if (static_cast<int>(expanded.size()) > beam_width) {
            // 单纯按矩形紧凑度会保留大量具有相同早期拼缝的状态。按拓扑桶轮询，
            // 可以让不同刚体连接图存活到完整候选阶段，再交给纹理评分比较。
            std::array<std::vector<State>, 1u << (kMaxPieces * (kMaxPieces - 1) / 2)> buckets;
            for (auto& state : expanded) buckets[state.topology].push_back(std::move(state));
            for (auto& bucket : buckets) std::sort(bucket.begin(), bucket.end(), [](const State& first, const State& second) { return first.priority < second.priority; });
            std::vector<State> retained;
            retained.reserve(beam_width);
            const size_t per_topology_limit = std::max<size_t>(8, beam_width / 4);
            for (size_t rank = 0; retained.size() < static_cast<size_t>(beam_width); ++rank) {
                bool added = false;
                for (auto& bucket : buckets) {
                    if (rank >= bucket.size() || rank >= per_topology_limit) continue;
                    retained.push_back(std::move(bucket[rank]));
                    added = true;
                    if (retained.size() == static_cast<size_t>(beam_width)) break;
                }
                if (!added) break;
            }
            expanded = std::move(retained);
        }
        peak = std::max(peak, static_cast<int>(expanded.size()));
        states = std::move(expanded);
    }
    std::vector<Candidate> candidates;
    size_t evaluated_count = 0;
    int complete_state_count = 0;
    int separated_state_count = 0;
    for (const auto& state : states) {
        if (state.placements.size() != pieces.size()) continue;
        ++complete_state_count;
        State evaluated_state = state;
        if (!poker) {
            if (evaluated_count++ >= 256 || Clock::now() >= deadline) break;
            evaluated_state = refine_constraint_state(evaluated_state, pieces, deadline);
            if (!separate_state_overlaps(evaluated_state)) continue;
            ++separated_state_count;
        }
        auto candidate = evaluate_state(evaluated_state, pieces, poker);
        if (candidate) {
            candidate->peak_candidates = peak;
            candidates.push_back(std::move(*candidate));
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) { return first.geometry_score < second.geometry_score; });
    if (static_cast<int>(candidates.size()) > max_candidates) candidates.resize(max_candidates);
    if (candidates.empty()) {
        json diagnostics = {{"timed_out", Clock::now() >= deadline}, {"peak_candidate_count", peak}, {"complete_state_count", complete_state_count}, {"separated_state_count", separated_state_count}};
        if (!poker) diagnostics["first_layer"] = {{"after_side_check", first_layer_after_side_check}, {"after_overlap_check", first_layer_after_overlap_check}, {"unique", first_layer_unique}};
        throw VisionFailure("NO_RECTANGLE_SOLUTION", "No rigid rectangle candidate satisfied the geometry constraints", diagnostics);
    }
    return candidates;
}

std::vector<Candidate> generate_topology_candidates(const std::vector<Piece>& pieces, bool poker, Clock::time_point deadline, int max_candidates, int max_nodes, bool texture_guided) {
    if (pieces.empty()) return {};
    std::unordered_set<std::string> visited;
    std::unordered_set<std::string> candidate_keys;
    std::array<std::vector<Candidate>, 1u << (kMaxPieces * (kMaxPieces - 1) / 2)> candidate_buckets;
    const double total_area = std::accumulate(pieces.begin(), pieces.end(), 0.0, [](double sum, const Piece& piece) { return sum + piece.area; });
    int node_count = 0;

    auto feasible_partial = [&](const State& state) {
        std::vector<cv::Point2f> points;
        for (const auto& placement : state.placements) points.insert(points.end(), placement.vertices.begin(), placement.vertices.end());
        const cv::RotatedRect rectangle = cv::minAreaRect(points);
        const double long_side = std::max(rectangle.size.width, rectangle.size.height);
        const double short_side = std::min(rectangle.size.width, rectangle.size.height);
        const double rectangle_area = std::max(1.0, static_cast<double>(rectangle.size.width) * rectangle.size.height);
        const double fill_floor = poker ? 0.68 : 0.58;
        return long_side <= (poker ? 102.0 : 135.0) && short_side <= (poker ? 70.0 : 100.0) && rectangle_area <= total_area / fill_floor;
    };

    std::function<void(const State&)> search = [&](const State& state) {
        if (Clock::now() >= deadline || node_count++ >= max_nodes) return;
        if (state.placements.size() == pieces.size()) {
            auto candidate = evaluate_state(state, pieces, poker);
            if (!candidate) return;
            const std::string key = state_key(state);
            if (candidate_keys.insert(key).second) {
                auto& bucket = candidate_buckets[state.topology];
                bucket.push_back(std::move(*candidate));
                // 完整搜索会产生许多等价位姿，因此为每种连接拓扑保留有界前沿。
                if (bucket.size() > 48) {
                    std::sort(bucket.begin(), bucket.end(), [](const Candidate& first, const Candidate& second) {
                        return first.geometry_score < second.geometry_score;
                    });
                    bucket.resize(32);
                }
            }
            return;
        }
        struct Branch {
            State state;
            std::string key;
        };
        std::vector<Branch> branches;
        std::unordered_map<std::string, size_t> branch_indices;
        for (size_t piece_index = 0; piece_index < pieces.size() && Clock::now() < deadline; ++piece_index) {
            if (contains_piece(state, static_cast<int>(piece_index))) continue;
            const auto source_edges = polygon_edges(pieces[piece_index].vertices);
            for (const auto& target_placement : state.placements) {
                const auto target_edges = polygon_edges(target_placement.vertices);
                for (size_t source_index = 0; source_index < source_edges.size(); ++source_index) for (size_t target_index = 0; target_index < target_edges.size(); ++target_index) {
                    const auto& source = source_edges[source_index];
                    const auto& target = target_edges[target_index];
                    const cv::Point2f source_vector = source.second - source.first;
                    const cv::Point2f target_vector = target.second - target.first;
                    const double source_length = cv::norm(source_vector);
                    const double target_length = cv::norm(target_vector);
                    if (std::min(source_length, target_length) < 6.0 || std::max(source_length, target_length) / std::min(source_length, target_length) > 3.0) continue;
                    std::vector<std::pair<cv::Point2f, cv::Point2f>> alignments = {
                        {source.first, target.second}, {source.second, target.first}, {(source.first + source.second) * 0.5f, (target.first + target.second) * 0.5f},
                    };
                    if (texture_guided && poker) {
                        const cv::Point2f target_unit = target_vector * (1.0 / target_length);
                        for (const double offset : poker_edge_texture_offsets(
                                 pieces[piece_index], source_index,
                                 pieces[target_placement.piece_index], target_index)) {
                            alignments.emplace_back(source.first, target.first + target_unit * offset);
                        }
                    }
                    const auto events = edge_events(state, target.first, target.second);
                    for (size_t event_index = 1; event_index + 1 < events.size(); ++event_index) {
                        const auto& event = events[event_index];
                        if (cv::norm(event - (target.first + target.second) * 0.5f) <= 0.75) continue;
                        alignments.emplace_back(source.first, event);
                        alignments.emplace_back(source.second, event);
                    }
                    const cv::Point2f outward(target_vector.y / target_length, -target_vector.x / target_length);
                    for (const auto& alignment : alignments) for (double gap : {0.2, 0.5}) {
                        Placement placed = rigid_join(pieces[piece_index], alignment.first, source_vector, alignment.second + outward * gap, -target_vector, std::abs(source_length - target_length));
                        placed.piece_index = static_cast<int>(piece_index);
                        State next = state;
                        next.placements.push_back(std::move(placed));
                        next.topology |= topology_link(static_cast<int>(piece_index), target_placement.piece_index);
                        if (state_overlap(next) > (poker ? 8.0 : 160.0) || !feasible_partial(next)) continue;
                        if (texture_guided && poker) {
                            next.texture_error += poker_placed_edge_texture_error(
                                pieces[piece_index], source_index, next.placements.back(),
                                pieces[target_placement.piece_index], target_index, target_placement
                            );
                        }
                        next.priority = state_priority(next, poker, false) + (texture_guided && poker ? next.texture_error * 20.0 : 0.0);
                        const std::string key = state_key(next);
                        const auto [iterator, inserted] = branch_indices.emplace(key, branches.size());
                        if (inserted) {
                            branches.push_back({std::move(next), key});
                        } else if (next.priority < branches[iterator->second].state.priority) {
                            branches[iterator->second].state = std::move(next);
                        }
                    }
                }
            }
        }
        std::sort(branches.begin(), branches.end(), [](const Branch& first, const Branch& second) {
            return first.state.priority < second.state.priority;
        });
        for (auto& branch : branches) {
            if (Clock::now() >= deadline || node_count >= max_nodes) return;
            if (!visited.insert(branch.key).second) continue;
            search(branch.state);
        }
    };

    State anchor{{{0, pieces[0].vertices, 0.0, {0, 0}, 0.0}}, 0.0};
    visited.insert(state_key(anchor));
    search(anchor);
    for (auto& bucket : candidate_buckets) {
        std::sort(bucket.begin(), bucket.end(), [](const Candidate& first, const Candidate& second) {
            return first.geometry_score < second.geometry_score;
        });
    }
    std::vector<Candidate> candidates;
    candidates.reserve(max_candidates);
    for (size_t rank = 0; candidates.size() < static_cast<size_t>(max_candidates); ++rank) {
        bool added = false;
        for (auto& bucket : candidate_buckets) {
            if (rank >= bucket.size()) continue;
            candidates.push_back(std::move(bucket[rank]));
            added = true;
            if (candidates.size() == static_cast<size_t>(max_candidates)) break;
        }
        if (!added) break;
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) { return first.geometry_score < second.geometry_score; });
    return candidates;
}

std::vector<Candidate> generate_pattern_topology_candidates(
    const std::vector<Piece>& pieces,
    Clock::time_point deadline,
    int max_candidates,
    int max_nodes
) {
    struct JoinTemplate {
        Placement relative;
        int target_piece = -1;
        size_t source_edge = 0;
        size_t target_edge = 0;
        double score = 1e9;
    };
    if (pieces.empty()) return {};
    std::vector<std::vector<std::vector<JoinTemplate>>> joins(
        pieces.size(), std::vector<std::vector<JoinTemplate>>(pieces.size()));
    for (size_t source_piece = 0; source_piece < pieces.size(); ++source_piece) {
        for (size_t target_piece = 0; target_piece < pieces.size(); ++target_piece) {
            if (source_piece == target_piece || Clock::now() >= deadline) continue;
            const auto source_edges = polygon_edges(pieces[source_piece].vertices);
            const auto target_edges = polygon_edges(pieces[target_piece].vertices);
            const Placement target_placement{
                static_cast<int>(target_piece), pieces[target_piece].vertices, 0.0, {0, 0}, 0.0};
            auto& pair_joins = joins[source_piece][target_piece];
            for (size_t source_edge = 0; source_edge < source_edges.size(); ++source_edge) {
                for (size_t target_edge = 0; target_edge < target_edges.size(); ++target_edge) {
                    const auto& source = source_edges[source_edge];
                    const auto& target = target_edges[target_edge];
                    const cv::Point2f source_vector = source.second - source.first;
                    const cv::Point2f target_vector = target.second - target.first;
                    const double source_length = cv::norm(source_vector);
                    const double target_length = cv::norm(target_vector);
                    if (std::min(source_length, target_length) < 6.0
                        || std::max(source_length, target_length) / std::min(source_length, target_length) > 6.0) continue;
                    std::vector<double> offsets = {
                        target_length,
                        source_length,
                        (target_length + source_length) * 0.5,
                    };
                    const auto phase_offsets = poker_edge_texture_offsets(
                        pieces[source_piece], source_edge, pieces[target_piece], target_edge, 3);
                    offsets.insert(offsets.end(), phase_offsets.begin(), phase_offsets.end());
                    std::sort(offsets.begin(), offsets.end());
                    offsets.erase(std::unique(offsets.begin(), offsets.end(), [](double first, double second) {
                        return std::abs(first - second) < 0.75;
                    }), offsets.end());
                    const cv::Point2f target_unit = target_vector * (1.0 / target_length);
                    const cv::Point2f outward(target_unit.y, -target_unit.x);
                    for (const double offset : offsets) {
                        for (const double gap : {0.2, 0.5, 0.8}) {
                            Placement relative = rigid_join(
                                pieces[source_piece], source.first, source_vector,
                                target.first + target_unit * offset + outward * gap,
                                -target_vector, std::abs(source_length - target_length));
                            relative.piece_index = static_cast<int>(source_piece);
                            if (overlap_area(relative.vertices, target_placement.vertices) > kOverlapToleranceMm2) continue;
                            const double texture_error = poker_placed_edge_texture_error(
                                pieces[source_piece], source_edge, relative,
                                pieces[target_piece], target_edge, target_placement);
                            const double length_penalty = std::abs(source_length - target_length)
                                / std::max(source_length, target_length) * 0.04;
                            pair_joins.push_back({
                                std::move(relative), static_cast<int>(target_piece),
                                source_edge, target_edge, texture_error + length_penalty});
                        }
                    }
                }
            }
            std::sort(pair_joins.begin(), pair_joins.end(), [](const JoinTemplate& first, const JoinTemplate& second) {
                return first.score < second.score;
            });
            if (pair_joins.size() > 96) {
                std::vector<JoinTemplate> retained;
                std::map<std::pair<size_t, size_t>, std::vector<cv::Point2f>> retained_edge_pairs;
                retained.reserve(96);
                for (const auto& join : pair_joins) {
                    auto& translations = retained_edge_pairs[{join.source_edge, join.target_edge}];
                    if (translations.size() >= 3) continue;
                    if (std::any_of(translations.begin(), translations.end(), [&](const cv::Point2f& existing) {
                            return cv::norm(existing - join.relative.translation) < 2.0;
                        })) continue;
                    translations.push_back(join.relative.translation);
                    retained.push_back(join);
                    if (retained.size() == 96) break;
                }
                for (const auto& join : pair_joins) {
                    if (retained.size() == 96) break;
                    const bool duplicate = std::any_of(retained.begin(), retained.end(), [&](const JoinTemplate& existing) {
                        return existing.source_edge == join.source_edge
                            && existing.target_edge == join.target_edge
                            && cv::norm(existing.relative.translation - join.relative.translation) < 0.75
                            && std::abs(normalize_angle(existing.relative.angle - join.relative.angle)) < 0.01;
                    });
                    if (!duplicate) retained.push_back(join);
                }
                std::sort(retained.begin(), retained.end(), [](const JoinTemplate& first, const JoinTemplate& second) {
                    return first.score < second.score;
                });
                pair_joins = std::move(retained);
            }
        }
    }

    std::unordered_set<std::string> candidate_keys;
    std::vector<Candidate> candidates;
    int node_count = 0;
    int peak_states = static_cast<int>(pieces.size());
    auto compose = [&](const JoinTemplate& join, const Placement& target) {
        Placement placement;
        placement.piece_index = join.relative.piece_index;
        placement.angle = normalize_angle(join.relative.angle + target.angle);
        placement.translation = rotate_point(join.relative.translation, target.angle) + target.translation;
        placement.vertices = transform_polygon(
            pieces[placement.piece_index].vertices, placement.angle, placement.translation);
        placement.join_error = join.relative.join_error;
        return placement;
    };
    std::vector<State> states;
    states.reserve(pieces.size());
    for (size_t piece_index = 0; piece_index < pieces.size(); ++piece_index) {
        states.push_back({{{static_cast<int>(piece_index), pieces[piece_index].vertices, 0.0, {0, 0}, 0.0}}, 0.0});
    }
    constexpr size_t kTopologyCount = 1u << (kMaxPieces * (kMaxPieces - 1) / 2);
    constexpr int kBeamWidth = 2048;
    while (!states.empty() && states.front().placements.size() < pieces.size()
           && Clock::now() < deadline && node_count < max_nodes) {
        std::vector<State> expanded;
        std::unordered_map<std::string, size_t> key_indices;
        for (const auto& state : states) {
            auto append_placement = [&](Placement placement, size_t source_piece, int target_piece, double join_score) {
                State next = state;
                next.placements.push_back(std::move(placement));
                next.topology |= topology_link(static_cast<int>(source_piece), target_piece);
                next.texture_error += join_score;
                if (state_overlap(next) > kOverlapToleranceMm2) return;
                std::vector<cv::Point2f> points;
                double area = 0.0;
                for (const auto& placed : next.placements) {
                    points.insert(points.end(), placed.vertices.begin(), placed.vertices.end());
                    area += pieces[placed.piece_index].area;
                }
                const cv::RotatedRect box = cv::minAreaRect(points);
                const double box_area = std::max(1.0, static_cast<double>(box.size.area()));
                if (std::max(box.size.width, box.size.height) > 102.0
                    || std::min(box.size.width, box.size.height) > 70.0
                    || box_area > area / 0.60) return;
                const double fill_error = std::max(0.0, box_area - area) / box_area;
                next.priority = next.texture_error / std::max<size_t>(1, next.placements.size() - 1) * 30.0
                    + fill_error * 8.0;
                const std::string key = state_key(next);
                const auto [iterator, inserted] = key_indices.emplace(key, expanded.size());
                if (inserted) {
                    expanded.push_back(std::move(next));
                    ++node_count;
                } else if (next.priority < expanded[iterator->second].priority) {
                    expanded[iterator->second] = std::move(next);
                }
            };
            for (size_t source_piece = 0; source_piece < pieces.size(); ++source_piece) {
                if (contains_piece(state, static_cast<int>(source_piece))) continue;
                for (const auto& target : state.placements) {
                    for (const auto& join : joins[source_piece][target.piece_index]) {
                        if (Clock::now() >= deadline || node_count >= max_nodes) break;
                        append_placement(compose(join, target), source_piece, target.piece_index, join.score);
                    }
                    if (state.placements.size() + 1 == pieces.size()) {
                        const auto source_edges = polygon_edges(pieces[source_piece].vertices);
                        const auto target_edges = polygon_edges(target.vertices);
                        for (size_t source_edge = 0; source_edge < source_edges.size(); ++source_edge) {
                            for (size_t target_edge = 0; target_edge < target_edges.size(); ++target_edge) {
                                const auto& source = source_edges[source_edge];
                                const auto& target_segment = target_edges[target_edge];
                                const cv::Point2f source_vector = source.second - source.first;
                                const cv::Point2f target_vector = target_segment.second - target_segment.first;
                                const double source_length = cv::norm(source_vector);
                                const double target_length = cv::norm(target_vector);
                                if (std::min(source_length, target_length) < 6.0
                                    || std::max(source_length, target_length) / std::min(source_length, target_length) > 6.0) continue;
                                const auto events = edge_events(state, target_segment.first, target_segment.second);
                                if (events.size() <= 3) continue;
                                const cv::Point2f outward(target_vector.y / target_length, -target_vector.x / target_length);
                                for (size_t event_index = 1; event_index + 1 < events.size(); ++event_index) {
                                    for (const cv::Point2f source_event : {source.first, source.second}) {
                                        for (const double gap : {0.2, 0.5, 0.8}) {
                                            Placement placement = rigid_join(
                                                pieces[source_piece], source_event, source_vector,
                                                events[event_index] + outward * gap, -target_vector,
                                                std::abs(source_length - target_length));
                                            placement.piece_index = static_cast<int>(source_piece);
                                            const double texture_error = poker_placed_edge_texture_error(
                                                pieces[source_piece], source_edge, placement,
                                                pieces[target.piece_index], target_edge, target);
                                            append_placement(std::move(placement), source_piece, target.piece_index, texture_error);
                                            if (Clock::now() >= deadline || node_count >= max_nodes) break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (Clock::now() >= deadline || node_count >= max_nodes) break;
                }
                if (Clock::now() >= deadline || node_count >= max_nodes) break;
            }
            if (Clock::now() >= deadline || node_count >= max_nodes) break;
        }
        if (expanded.size() > kBeamWidth) {
            std::array<std::vector<State>, (1u << kMaxPieces) * kTopologyCount> buckets;
            for (auto& state : expanded) {
                const size_t bucket_index = state_mask(state) * kTopologyCount + state.topology;
                buckets[bucket_index].push_back(std::move(state));
            }
            for (auto& bucket : buckets) {
                std::sort(bucket.begin(), bucket.end(), [](const State& first, const State& second) {
                    return first.priority < second.priority;
                });
                if (bucket.size() > 64) {
                    std::vector<State> diversified;
                    diversified.reserve(64);
                    for (size_t index = 0; index < 16; ++index) diversified.push_back(std::move(bucket[index]));
                    for (size_t index = 0; index < 48; ++index) {
                        const size_t source = 16u + index * (bucket.size() - 16u) / 48u;
                        diversified.push_back(std::move(bucket[source]));
                    }
                    bucket = std::move(diversified);
                }
            }
            expanded.clear();
            expanded.reserve(kBeamWidth);
            for (size_t rank = 0; expanded.size() < kBeamWidth; ++rank) {
                bool added = false;
                for (auto& bucket : buckets) {
                    if (rank >= bucket.size()) continue;
                    expanded.push_back(std::move(bucket[rank]));
                    added = true;
                    if (expanded.size() == kBeamWidth) break;
                }
                if (!added) break;
            }
        }
        peak_states = std::max(peak_states, static_cast<int>(expanded.size()));
        states = std::move(expanded);
    }
    for (const auto& state : states) {
        if (state.placements.size() != pieces.size()) continue;
        auto candidate = evaluate_state(state, pieces, true);
        if (!candidate) continue;
        const std::string key = state_key(state);
        if (!candidate_keys.insert(key).second) continue;
        candidate->peak_candidates = peak_states;
        candidates.push_back(std::move(*candidate));
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) {
        return first.geometry_score < second.geometry_score;
    });
    return candidates;
}

std::vector<Candidate> generate_corner_candidates(const std::vector<Piece>& pieces, bool poker, Clock::time_point deadline, int max_candidates) {
    std::vector<Candidate> candidates;
    std::unordered_set<std::string> candidate_keys;
    for (const auto& [width, height] : constraint_dimensions(pieces, poker)) {
        if (Clock::now() >= deadline || static_cast<int>(candidates.size()) >= max_candidates) break;
        std::vector<std::vector<Placement>> poses(pieces.size());
        bool all_have_poses = true;
        for (size_t piece_index = 0; piece_index < pieces.size(); ++piece_index) {
            std::unordered_set<std::string> pose_keys;
            const auto& piece = pieces[piece_index];
            for (size_t vertex_index = 0; vertex_index < piece.vertices.size(); ++vertex_index) {
                const cv::Point2f vertex = piece.vertices[vertex_index];
                for (const size_t neighbor_index : {
                         (vertex_index + 1) % piece.vertices.size(),
                         (vertex_index + piece.vertices.size() - 1) % piece.vertices.size()}) {
                    const cv::Point2f source_vector = piece.vertices[neighbor_index] - vertex;
                    const double source_length = cv::norm(source_vector);
                    if (source_length < 6.0) continue;
                    for (const auto& side : boundary_sides(width, height)) {
                        Placement placement = rigid_join(piece, vertex, source_vector, side.origin, side.direction * source_length, 0.0);
                        placement.piece_index = static_cast<int>(piece_index);
                        if (!inside_frame(placement.vertices, width, height, 2.5)) continue;
                        int supported_sides = 0;
                        for (const auto& frame_side : boundary_sides(width, height)) {
                            double side_support = 0.0;
                            const cv::Point2f normal(-frame_side.direction.y, frame_side.direction.x);
                            for (const auto& edge : polygon_edges(placement.vertices)) {
                                const cv::Point2f edge_vector = edge.second - edge.first;
                                const double edge_length = cv::norm(edge_vector);
                                if (edge_length < 3.0 || std::abs(edge_vector.dot(frame_side.direction) / edge_length) < std::cos(12.0 * CV_PI / 180.0)) continue;
                                if (std::max(std::abs((edge.first - frame_side.origin).dot(normal)), std::abs((edge.second - frame_side.origin).dot(normal))) > 2.5) continue;
                                const double first = (edge.first - frame_side.origin).dot(frame_side.direction);
                                const double second = (edge.second - frame_side.origin).dot(frame_side.direction);
                                side_support += std::max(0.0, std::min(frame_side.length, std::max(first, second)) - std::max(0.0, std::min(first, second)));
                            }
                            if (side_support >= 3.0) ++supported_sides;
                        }
                        if (supported_sides < 2) continue;
                        State pose_state{{placement}, 0.0};
                        const std::string key = frame_state_key(pose_state);
                        if (pose_keys.insert(key).second) poses[piece_index].push_back(std::move(placement));
                    }
                }
            }
            all_have_poses &= !poses[piece_index].empty();
        }
        if (!all_have_poses) continue;

        std::vector<size_t> order(pieces.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t first, size_t second) { return poses[first].size() < poses[second].size(); });
        std::function<void(size_t, const State&)> search = [&](size_t depth, const State& state) {
            if (Clock::now() >= deadline || static_cast<int>(candidates.size()) >= max_candidates) return;
            if (depth == order.size()) {
                auto candidate = evaluate_state(state, pieces, poker);
                if (!candidate) return;
                const std::string key = state_key(state);
                if (!candidate_keys.insert(key).second) return;
                candidate->peak_candidates = std::accumulate(poses.begin(), poses.end(), 0, [](int sum, const auto& piece_poses) {
                    return sum + static_cast<int>(piece_poses.size());
                });
                candidates.push_back(std::move(*candidate));
                return;
            }
            const size_t piece_index = order[depth];
            for (const auto& placement : poses[piece_index]) {
                State next = state;
                next.placements.push_back(placement);
                if (state_overlap(next) > kOverlapToleranceMm2) continue;
                search(depth + 1, next);
            }
        };
        search(0, {});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) {
        return first.geometry_score < second.geometry_score;
    });
    return candidates;
}

std::vector<Candidate> generate_constraint_candidates(const std::vector<Piece>& pieces, bool poker, Clock::time_point deadline, int max_candidates, bool dense_events, bool texture_guided) {
    std::vector<Candidate> candidates;
    std::unordered_set<std::string> candidate_keys;
    std::unordered_map<unsigned long long, std::vector<double>> texture_offset_cache;
    auto texture_offsets = [&](size_t source_piece, size_t source_edge, size_t target_piece, size_t target_edge) -> const std::vector<double>& {
        const unsigned long long key = (static_cast<unsigned long long>(source_piece) << 48)
            | (static_cast<unsigned long long>(source_edge) << 32)
            | (static_cast<unsigned long long>(target_piece) << 16)
            | static_cast<unsigned long long>(target_edge);
        auto [iterator, inserted] = texture_offset_cache.emplace(key, std::vector<double>{});
        if (inserted && texture_guided && poker) {
            iterator->second = poker_edge_texture_offsets(
                pieces[source_piece], source_edge, pieces[target_piece], target_edge, 2
            );
        }
        return iterator->second;
    };
    const auto dimensions = constraint_dimensions(pieces, poker);
    for (const auto& [width, height] : dimensions) {
        if (Clock::now() >= deadline || static_cast<int>(candidates.size()) >= max_candidates) break;
        const size_t candidate_count_before_dimension = candidates.size();
        std::vector<State> states;
        std::unordered_set<std::string> seed_keys;
        for (size_t piece_index = 0; piece_index < pieces.size(); ++piece_index) {
            for (const auto& edge : polygon_edges(pieces[piece_index].vertices)) {
                const double edge_length = cv::norm(edge.second - edge.first);
                for (const auto& side : boundary_sides(width, height)) {
                    if (edge_length > side.length + 4.0) continue;
                    const double free_length = std::max(0.0, side.length - edge_length);
                    for (double offset : {0.0, free_length * 0.5, free_length}) for (int reverse = 0; reverse < 2; ++reverse) {
                        const cv::Point2f source_origin = reverse ? edge.second : edge.first;
                        const cv::Point2f source_vector = reverse ? edge.first - edge.second : edge.second - edge.first;
                        Placement placement = rigid_join(pieces[piece_index], source_origin, source_vector, side.origin + side.direction * offset, side.direction * edge_length, 0.0);
                        placement.piece_index = static_cast<int>(piece_index);
                        if (!inside_frame(placement.vertices, width, height) || frame_support(placement.vertices, width, height) < 7.0) continue;
                        State state{{placement}, 0.0};
                        const std::string key = frame_state_key(state);
                        if (!seed_keys.insert(key).second) continue;
                        state.priority = frame_state_priority(state, width, height);
                        states.push_back(std::move(state));
                    }
                }
            }
        }

        int peak = static_cast<int>(states.size());
        while (!states.empty() && states.front().placements.size() < pieces.size() && Clock::now() < deadline) {
            std::array<std::vector<State>, 1u << kMaxPieces> buckets;
            std::unordered_set<std::string> keys;
            for (const auto& state : states) {
                for (size_t piece_index = 0; piece_index < pieces.size(); ++piece_index) {
                    if (contains_piece(state, static_cast<int>(piece_index))) continue;
                    const auto source_edges = polygon_edges(pieces[piece_index].vertices);
                    for (const auto& target_placement : state.placements) {
                        const auto target_edges = polygon_edges(target_placement.vertices);
                        for (size_t source_index = 0; source_index < source_edges.size(); ++source_index) for (size_t target_index = 0; target_index < target_edges.size(); ++target_index) {
                            const auto& source = source_edges[source_index];
                            const auto& target = target_edges[target_index];
                            const cv::Point2f source_vector = source.second - source.first;
                            const cv::Point2f target_vector = target.second - target.first;
                            const double source_length = cv::norm(source_vector);
                            const double target_length = cv::norm(target_vector);
                            if (std::min(source_length, target_length) < 7.5 || std::max(source_length, target_length) / std::min(source_length, target_length) > 3.0) continue;
                            const auto target_events = edge_events(state, target.first, target.second);
                            std::vector<std::pair<cv::Point2f, cv::Point2f>> alignments;
                            if (dense_events) {
                                const std::array<cv::Point2f, 3> source_events = {
                                    source.first, (source.first + source.second) * 0.5f, source.second,
                                };
                                for (const auto& source_event : source_events) {
                                    for (const auto& target_event : target_events) alignments.emplace_back(source_event, target_event);
                                }
                            } else {
                                alignments = {
                                    {source.first, target.second}, {source.second, target.first}, {(source.first + source.second) * 0.5f, (target.first + target.second) * 0.5f},
                                };
                                for (size_t event_index = 1; event_index + 1 < target_events.size(); ++event_index) {
                                    const auto& target_event = target_events[event_index];
                                    if (cv::norm(target_event - (target.first + target.second) * 0.5f) <= 0.75) continue;
                                    alignments.emplace_back(source.first, target_event);
                                    alignments.emplace_back(source.second, target_event);
                                }
                            }
                            if (texture_guided && poker) {
                                const cv::Point2f target_unit = target_vector * (1.0 / target_length);
                                for (const double offset : texture_offsets(
                                         piece_index, source_index,
                                         static_cast<size_t>(target_placement.piece_index), target_index)) {
                                    alignments.emplace_back(source.first, target.first + target_unit * offset);
                                }
                            }
                            const cv::Point2f normal(target_vector.y / target_length, -target_vector.x / target_length);
                            for (const auto& alignment : alignments) for (double gap : {0.0, 0.5}) for (double sign : {-1.0, 1.0}) {
                                Placement placement = rigid_join(pieces[piece_index], alignment.first, source_vector, alignment.second + normal * (gap * sign), -target_vector, std::abs(source_length - target_length));
                                placement.piece_index = static_cast<int>(piece_index);
                                if (!inside_frame(placement.vertices, width, height)) continue;
                                State next = state;
                                next.placements.push_back(std::move(placement));
                                if (state_overlap(next) > kOverlapToleranceMm2) continue;
                                if (texture_guided && poker) {
                                    next.texture_error += poker_placed_edge_texture_error(
                                        pieces[piece_index], source_index, next.placements.back(),
                                        pieces[target_placement.piece_index], target_index, target_placement
                                    );
                                }
                                const std::string key = frame_state_key(next);
                                if (!keys.insert(key).second) continue;
                                next.priority = frame_state_priority(next, width, height)
                                    + (texture_guided && poker ? next.texture_error * 12.0 : 0.0);
                                buckets[state_mask(next)].push_back(std::move(next));
                            }
                        }
                    }
                    if (Clock::now() >= deadline) break;
                }
                if (Clock::now() >= deadline) break;
            }
            states.clear();
            for (auto& bucket : buckets) {
                std::sort(bucket.begin(), bucket.end(), [](const State& first, const State& second) { return first.priority < second.priority; });
                if (bucket.size() > 128) {
                    const size_t original_size = bucket.size();
                    for (int index = 96; index < 128; ++index) {
                        const size_t source = 96u + static_cast<size_t>(index - 96) * (original_size - 96u) / 32u;
                        bucket[index] = std::move(bucket[source]);
                    }
                    bucket.resize(128);
                }
                states.insert(states.end(), std::make_move_iterator(bucket.begin()), std::make_move_iterator(bucket.end()));
            }
            peak = std::max(peak, static_cast<int>(states.size()));
        }
        for (const auto& state : states) {
            if (state.placements.size() != pieces.size()) continue;
            double total_frame_support = 0.0;
            for (const auto& placement : state.placements) total_frame_support += frame_support(placement.vertices, width, height);
            if (total_frame_support < 0.55 * 2.0 * (width + height)) continue;
            auto candidate = evaluate_state(state, pieces, poker);
            if (!candidate) continue;
            const std::string key = state_key(state);
            if (!candidate_keys.insert(key).second) continue;
            candidate->peak_candidates = peak;
            candidates.push_back(std::move(*candidate));
            if (static_cast<int>(candidates.size()) >= max_candidates) break;
        }
        if (dense_events && candidates.size() > candidate_count_before_dimension) break;
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) { return first.geometry_score < second.geometry_score; });
    return candidates;
}

std::vector<Candidate> generate_boundary_candidates(const std::vector<Piece>& pieces, bool poker, Clock::time_point deadline, int max_candidates) {
    std::vector<Candidate> candidates;
    std::unordered_set<std::string> complete_keys;
    const std::vector<std::pair<double, double>> dimensions = poker
        ? std::vector<std::pair<double, double>>{{87.0, 56.5}, {85.0, 56.0}, {89.0, 57.0}, {91.0, 57.0}, {84.0, 56.0}, {87.0, 59.0}}
        : std::vector<std::pair<double, double>>{{120.0, 90.0}, {119.0, 90.0}, {120.0, 89.0}, {120.0, 91.0}, {119.0, 91.0}, {90.0, 50.0}, {91.0, 50.0}, {92.0, 50.0}, {90.0, 51.0}, {91.0, 49.0}};
    for (const auto& [width, height] : dimensions) {
        if (Clock::now() >= deadline || static_cast<int>(candidates.size()) >= max_candidates) break;
        const double perimeter = 2.0 * (width + height);
        std::function<void(const State&, unsigned)> search = [&](const State& state, unsigned used) {
            if (Clock::now() >= deadline || static_cast<int>(candidates.size()) >= max_candidates) return;
            const double frontier = boundary_frontier(state, width, height);
            if (state.placements.size() == pieces.size()) {
                if (frontier < perimeter - (poker ? 14.0 : 16.0)) return;
                State evaluated_state = state;
                if (!poker && !separate_state_overlaps(evaluated_state)) return;
                const std::string key = state_key(evaluated_state);
                if (!complete_keys.insert(key).second) return;
                auto candidate = evaluate_state(evaluated_state, pieces, poker);
                if (candidate) candidates.push_back(std::move(*candidate));
                return;
            }
            const auto [target, direction, remaining] = perimeter_point(frontier, width, height);
            for (size_t piece_index = 0; piece_index < pieces.size(); ++piece_index) {
                if (used & (1u << piece_index)) continue;
                const auto edges = polygon_edges(pieces[piece_index].vertices);
                for (size_t edge_index = 0; edge_index < edges.size(); ++edge_index) for (int reverse = 0; reverse < 2; ++reverse) {
                    const cv::Point2f source_first = reverse ? edges[edge_index].second : edges[edge_index].first;
                    const cv::Point2f source_second = reverse ? edges[edge_index].first : edges[edge_index].second;
                    const double length = cv::norm(source_second - source_first);
                    if (length < 7.5 || length > remaining + 6.0) continue;
                    for (double seam_gap : {0.0, 0.3, 0.6, 0.9}) {
                        Placement placement = rigid_join(pieces[piece_index], source_first, source_second - source_first, target + direction * seam_gap, direction * length, 0.0);
                        placement.piece_index = static_cast<int>(piece_index);
                        bool inside = true;
                        for (const auto& point : placement.vertices) inside &= std::abs(point.x) <= width / 2 + (poker ? 5.0 : 6.0) && std::abs(point.y) <= height / 2 + (poker ? 5.0 : 6.0);
                        if (!inside) continue;
                        State next = state;
                        next.placements.push_back(std::move(placement));
                        if (state_overlap(next) > (poker ? 20.0 : 180.0)) continue;
                        const double advanced = boundary_frontier(next, width, height);
                        if (advanced <= frontier + 3.0) continue;
                        search(next, used | (1u << piece_index));
                    }
                }
            }
        };
        search({}, 0);
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) { return first.geometry_score < second.geometry_score; });
    if (static_cast<int>(candidates.size()) > max_candidates) candidates.resize(max_candidates);
    return candidates;
}

}  // namespace puzzle
