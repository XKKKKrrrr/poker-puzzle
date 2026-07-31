#pragma once

// 检测、几何搜索和求解器共享的数据结构及函数声明。

#include <chrono>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace puzzle {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr int kMinPieces = 2;
constexpr int kMaxPieces = 4;
constexpr double kMinEdgeMm = 20.0;
constexpr double kMaxVertexGapMm = 20.0;
constexpr double kOverlapToleranceMm2 = 1e-4;

struct Options {
    // 实拍板面标定尺寸为 206.6 x 293.0 mm；标准 A4 可由调用方覆盖。
    std::string mode = "white";
    bool solve = true;
    bool strict_quality = true;
    bool debug = false;
    double board_width_mm = 206.6;
    double board_height_mm = 293.0;
    int white_time_limit_ms = 10000;
    int poker_time_limit_ms = 20000;
    int debug_candidate_rank = 0;
};

struct Board {
    // geometry 保留低内存几何图，texture 仅为扑克纹理评分提供较高采样精度。
    cv::Mat source;
    cv::Mat geometry;
    cv::Mat texture;
    cv::Mat mask;
    std::vector<cv::Point2f> corners_source;
    cv::Mat homography;
    double width_mm = 206.6;
    double height_mm = 293.0;
    double geometry_scale = 1.0;
    double texture_scale = 2.0;
    bool rotated_180 = false;
    bool high_resolution_retry = false;
    bool input_overlap_detected = false;
    int recovered_occluded_pieces = 0;
};

struct Piece {
    std::string id;
    std::vector<cv::Point2f> vertices;
    std::vector<cv::Point> contour_px;
    std::vector<cv::Point2f> detail_vertices;
    cv::Point2f centroid;
    cv::Point2f pickup;
    double area = 0.0;
    double angle = 0.0;
    double confidence = 0.0;
    std::vector<std::vector<cv::Vec3f>> edge_signatures;
};

struct Placement {
    int piece_index = -1;
    std::vector<cv::Point2f> vertices;
    double angle = 0.0;
    cv::Point2f translation;
    double join_error = 0.0;
};

struct Candidate {
    // 候选布局同时保存几何合法性和纹理连续性指标，最终统一排序。
    std::vector<Placement> placements;
    std::vector<cv::Point2f> normalized_vertices;
    std::vector<std::pair<int, int>> adjacency;
    cv::RotatedRect rectangle;
    double width = 0.0;
    double height = 0.0;
    double rectangularity = 0.0;
    double overlap = 0.0;
    double gap = 0.0;
    double shared = 0.0;
    double max_vertex_gap = 0.0;
    double geometry_score = 1e9;
    double texture_score = 0.0;
    double seam_error = 0.0;
    double signature_error = 0.0;
    double contour_error = 0.0;
    double contour_support = 0.0;
    double texture_information = 0.0;
    double symmetry_error = 0.0;
    double hole_ratio = 0.0;
    double total_score = 1e9;
    int peak_candidates = 0;
};

struct SolveOutput {
    json result;
    cv::Mat debug_image;
};

struct VisionFailure : std::runtime_error {
    std::string code;
    json diagnostics;
    VisionFailure(std::string code_value, std::string message, json details = {})
        : std::runtime_error(std::move(message)), code(std::move(code_value)), diagnostics(std::move(details)) {}
};

Options parse_options(const char* text);
Board prepare_board(const cv::Mat& source, const Options& options);
std::vector<Piece> detect_pieces(Board& board, bool poker);
std::vector<Candidate> generate_candidates(
    const std::vector<Piece>& pieces,
    bool poker,
    Clock::time_point deadline,
    int max_candidates,
    int beam_width,
    bool texture_guided = true
);
std::vector<Candidate> generate_topology_candidates(
    const std::vector<Piece>& pieces,
    bool poker,
    Clock::time_point deadline,
    int max_candidates,
    int max_nodes,
    bool texture_guided = false
);
std::vector<Candidate> generate_pattern_topology_candidates(
    const std::vector<Piece>& pieces,
    Clock::time_point deadline,
    int max_candidates,
    int max_nodes
);
std::vector<Candidate> generate_boundary_candidates(
    const std::vector<Piece>& pieces,
    bool poker,
    Clock::time_point deadline,
    int max_candidates
);
std::vector<Candidate> generate_corner_candidates(
    const std::vector<Piece>& pieces,
    bool poker,
    Clock::time_point deadline,
    int max_candidates
);
std::vector<Candidate> generate_constraint_candidates(
    const std::vector<Piece>& pieces,
    bool poker,
    Clock::time_point deadline,
    int max_candidates,
    bool dense_events = false,
    bool texture_guided = false
);
void score_poker_textures(const Board& board, const std::vector<Piece>& pieces, std::vector<Candidate>& candidates);
void prepare_poker_signatures(const Board& board, std::vector<Piece>& pieces);
double poker_edge_texture_error(const Piece& first, size_t first_edge, const Piece& second, size_t second_edge);
std::vector<double> poker_edge_texture_offsets(
    const Piece& source,
    size_t source_edge,
    const Piece& target,
    size_t target_edge,
    int max_offsets = 3
);
double poker_placed_edge_texture_error(
    const Piece& first,
    size_t first_edge,
    const Placement& first_placement,
    const Piece& second,
    size_t second_edge,
    const Placement& second_placement
);
json build_result(const Board& board, const std::vector<Piece>& pieces, const std::optional<Candidate>& solution, const Options& options, const json& diagnostics, double elapsed_ms);
cv::Mat draw_debug(const Board& board, const std::vector<Piece>& pieces, const std::optional<Candidate>& solution, bool poker);
SolveOutput solve_white(const cv::Mat& image, const Options& options);
SolveOutput solve_poker(const cv::Mat& image, const Options& options);

double polygon_area(const std::vector<cv::Point2f>& polygon);
cv::Point2f polygon_centroid(const std::vector<cv::Point2f>& polygon);
std::vector<std::pair<cv::Point2f, cv::Point2f>> polygon_edges(const std::vector<cv::Point2f>& polygon);
std::vector<cv::Point2f> transform_polygon(const std::vector<cv::Point2f>& polygon, double angle, const cv::Point2f& translation);
double normalize_angle(double angle);
double overlap_area(const std::vector<cv::Point2f>& first, const std::vector<cv::Point2f>& second);

}  // namespace puzzle
