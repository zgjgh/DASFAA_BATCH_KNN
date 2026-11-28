#include "capacity_model.hpp"

#include "batch.hpp"
#include "delta_tree.hpp"
#include "matrix.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace knnbatch {
namespace {

constexpr double HardwareCosts::* scalar_fields[] = {
    &HardwareCosts::element_bytes, &HardwareCosts::simd_lanes,
    &HardwareCosts::subtract, &HardwareCosts::fused_multiply_add,
    &HardwareCosts::add, &HardwareCosts::minimum, &HardwareCosts::permute,
    &HardwareCosts::square_root
};
constexpr const char* scalar_names[] = {
    "element_bytes", "simd_lanes", "subtract", "fused_multiply_add",
    "add", "minimum", "permute", "square_root"
};
constexpr std::array<unsigned, 2> HardwareCosts::* tier_fields[] = {
    &HardwareCosts::reused_leaf_tiers, &HardwareCosts::new_leaf_tiers,
    &HardwareCosts::cluster_tiers, &HardwareCosts::point_cluster_tiers,
    &HardwareCosts::assignment_tiers
};
constexpr const char* tier_names[] = {
    "reused_leaf_tiers", "new_leaf_tiers", "cluster_tiers",
    "point_cluster_tiers", "assignment_tiers"
};

void validate_hardware(const HardwareCosts& hw) {
    for (const auto field : scalar_fields) {
        if (!std::isfinite(hw.*field) || hw.*field < 0.0) {
            throw std::invalid_argument("hardware costs must be finite and nonnegative");
        }
    }
    if (hw.element_bytes < 1.0 || hw.simd_lanes < 1.0 ||
        std::floor(hw.element_bytes) != hw.element_bytes ||
        std::floor(hw.simd_lanes) != hw.simd_lanes) {
        throw std::invalid_argument("element_bytes and simd_lanes must be positive integers");
    }
    for (std::size_t i = 0; i < hw.latency.size(); ++i) {
        if (!std::isfinite(hw.latency[i]) || hw.latency[i] < 0.0 ||
            !std::isfinite(hw.bandwidth[i]) || hw.bandwidth[i] <= 0.0) {
            throw std::invalid_argument("invalid memory latency or bandwidth");
        }
    }
    for (const auto field : tier_fields) {
        for (unsigned tier : hw.*field) {
            if (tier > 4) {
                throw std::invalid_argument("memory tiers must be numbered 0 through 4");
            }
        }
    }
    if (hw.minimum_tier > 4) {
        throw std::invalid_argument("memory tiers must be numbered 0 through 4");
    }
}

bool read_hardware_field(std::istream& input, const std::string& name, HardwareCosts& hw) {
    for (std::size_t i = 0; i < std::size(scalar_names); ++i) {
        if (name == scalar_names[i]) {
            return static_cast<bool>(input >> hw.*scalar_fields[i]);
        }
    }
    for (std::size_t i = 0; i < std::size(tier_names); ++i) {
        if (name == tier_names[i]) {
            auto& tiers = hw.*tier_fields[i];
            return static_cast<bool>(input >> tiers[0] >> tiers[1]);
        }
    }
    if (name == "minimum_tier") {
        return static_cast<bool>(input >> hw.minimum_tier);
    }
    if (name == "latency" || name == "bandwidth") {
        auto& values = name == "latency" ? hw.latency : hw.bandwidth;
        for (double& value : values) {
            if (!(input >> value)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

double transfer_cost(double count, unsigned tier, const HardwareCosts& hw) {
    double latency = 0.0;
    double bottleneck = 0.0;
    for (unsigned link = tier; link > 0; --link) {
        latency += hw.latency[link - 1];
        bottleneck = std::max(bottleneck, latency + count * hw.element_bytes / hw.bandwidth[link - 1]);
    }
    return bottleneck;
}

double distance_cost(double dimensions, const std::array<unsigned, 2>& tiers,
                     bool square_root, const HardwareCosts& hw) {
    const double chunks = std::ceil(dimensions / hw.simd_lanes);
    const double reduction = std::ceil(std::log2(hw.simd_lanes)) * (hw.permute + hw.add);
    return transfer_cost(dimensions, tiers[0], hw) + transfer_cost(dimensions, tiers[1], hw) +
           chunks * (hw.subtract + hw.fused_multiply_add) + reduction +
           (square_root ? hw.square_root : 0.0);
}

double minimum_cost(double count, const HardwareCosts& hw) {
    const double chunks = std::ceil(count / hw.simd_lanes);
    return transfer_cost(count, hw.minimum_tier, hw) + (chunks - 1.0) * hw.minimum +
           std::ceil(std::log2(hw.simd_lanes)) * (hw.permute + hw.minimum);
}

// Continued fraction for the regularized incomplete beta function.
double beta_fraction(double a, double b, double x) {
    constexpr double small = 1e-300;
    const auto nonzero = [](double value) {
        return std::abs(value) < small ? std::copysign(small, value) : value;
    };
    double c = 1.0;
    double d = 1.0 / nonzero(1.0 - (a + b) * x / (a + 1.0));
    double fraction = d;
    for (int iteration = 1; iteration <= 512; ++iteration) {
        const double twice = 2.0 * iteration;
        const double even = iteration * (b - iteration) * x /
                            ((a + twice - 1.0) * (a + twice));
        d = 1.0 / nonzero(1.0 + even * d);
        c = nonzero(1.0 + even / c);
        fraction *= c * d;
        const double odd = -(a + iteration) * (a + b + iteration) * x /
                           ((a + twice) * (a + twice + 1.0));
        d = 1.0 / nonzero(1.0 + odd * d);
        c = nonzero(1.0 + odd / c);
        const double update = c * d;
        fraction *= update;
        if (std::abs(update - 1.0) < 1e-14) {
            break;
        }
    }
    return fraction;
}

struct Overlap {
    explicit Overlap(std::size_t dimensions)
        : a((static_cast<double>(dimensions) + 1.0) / 2.0),
          log_normalizer(std::lgamma(a + 0.5) - std::lgamma(a) - std::lgamma(0.5)) {}

    double operator()(double separation_ratio) const {
        if (separation_ratio >= 1.0) {
            return 0.0;
        }
        const double complement = separation_ratio * separation_ratio;
        if (complement == 0.0) {
            return 1.0;
        }
        const double z = 1.0 - complement;
        const double weight = std::exp(log_normalizer + a * std::log1p(-complement) +
                                       0.5 * std::log(complement));
        const double probability = z < (a + 1.0) / (a + 2.5)
            ? weight * beta_fraction(a, 0.5, z) / a
            : 1.0 - weight * beta_fraction(0.5, a, complement) / 0.5;
        return std::clamp(probability, 0.0, 1.0);
    }

    double a;
    double log_normalizer;
};

long double mean_volume(const std::vector<double>& radii, double scale, std::size_t dimensions) {
    // The common factor v_D * scale^D cancels in the radius calculation.
    long double sum = 0.0L;
    for (double radius : radii) {
        sum += std::pow(static_cast<long double>(radius) / scale,
                        static_cast<long double>(dimensions));
    }
    return sum / radii.size();
}

std::size_t rounded_quotient(std::size_t numerator, std::size_t divisor) {
    return numerator / divisor + (numerator % divisor >= divisor - divisor / 2);
}

struct LevelCost {
    double mean_cluster_size;
    double pruning_fraction;
    double distance;
};

}  // namespace

double HardwareCosts::default_simd_lanes() noexcept {
#if !defined(KNNBATCH_SIMD)
    return 1.0;
#elif defined(KNNBATCH_PREFER_AVX512) && defined(__AVX512F__)
    return 16.0;
#elif defined(__AVX__)
    return 8.0;
#elif defined(__SSE__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
    return 4.0;
#else
    return 1.0;
#endif
}

HardwareCosts read_hardware_costs(std::istream& input) {
    HardwareCosts hardware;
    std::string line;
    for (std::size_t number = 1; std::getline(input, line); ++number) {
        std::istringstream fields(line.substr(0, line.find('#')));
        std::string name;
        if (!(fields >> name)) {
            continue;
        }
        std::string extra;
        if (!read_hardware_field(fields, name, hardware) || fields >> extra) {
            throw std::invalid_argument("invalid hardware cost field on line " + std::to_string(number));
        }
    }
    if (input.bad()) {
        throw std::runtime_error("could not read hardware costs");
    }
    validate_hardware(hardware);
    return hardware;
}

CapacitySelection select_capacity(const DeltaTree& tree, const Matrix& base,
                                  std::size_t batch_size, std::size_t k,
                                  const CapacityOptions& options) {
    if (batch_size == 0) {
        return {};
    }
    if (base.rows() == 0 || base.cols() != tree.dimensions() || k == 0 || k > tree.size()) {
        throw std::invalid_argument("invalid workload for capacity selection");
    }
    if (options.samples == 0 || options.second_trial_anchors == 0 ||
        options.first_trial_anchors <= options.second_trial_anchors) {
        throw std::invalid_argument("capacity calibration requires a positive sample size and distinct trial anchor counts");
    }
    const auto& hw = options.hardware;
    validate_hardware(hw);

    CapacitySelection selection;
    selection.anchors = std::min({std::size_t{150}, batch_size, base.rows()});
    selection.capacity = rounded_quotient(batch_size, selection.anchors);
    selection.estimated_cycles = std::numeric_limits<double>::quiet_NaN();

    const std::size_t sample_count = std::min(options.samples, base.rows());
    std::mt19937_64 random(options.seed);
    std::unordered_set<std::size_t> sample;
    sample.reserve(sample_count);
    for (std::size_t upper = base.rows() - sample_count; upper < base.rows(); ++upper) {
        const std::size_t draw = std::uniform_int_distribution<std::size_t>(0, upper)(random);
        if (!sample.insert(draw).second) {
            sample.insert(upper);
        }
    }
    long double visited_sum = 0.0L;
    long double radius_sum = 0.0L;
    for (std::size_t row : sample) {
        LeafStats stats;
        tree.search(base.row(row), k, &stats);
        visited_sum += stats.visited;
        radius_sum += stats.radius;
    }
    selection.mean_visited = static_cast<double>(visited_sum / sample_count);
    selection.mean_visit_radius = static_cast<double>(radius_sum / sample_count);
    if (base.rows() < 2 || selection.mean_visit_radius <= 0.0) {
        return selection;
    }

    const std::size_t first_count = std::min(options.first_trial_anchors, base.rows());
    const std::size_t second_count = std::min(options.second_trial_anchors, first_count - 1);
    const auto first_radii = fit_cluster_radii(base, first_count, random());
    const auto second_radii = fit_cluster_radii(base, second_count, random());
    const double scale = std::max(*std::max_element(first_radii.begin(), first_radii.end()),
                                  *std::max_element(second_radii.begin(), second_radii.end()));
    if (scale == 0.0 || first_radii.size() == second_radii.size()) {
        return selection;
    }

    const long double population = base.rows();
    const long double first_size = population / first_radii.size();
    const long double second_size = population / second_radii.size();
    const auto dimensions = tree.dimensions();
    const long double first_volume = mean_volume(first_radii, scale, dimensions);
    const long double second_volume = mean_volume(second_radii, scale, dimensions);
    const long double volume_slope = (second_volume - first_volume) / (second_size - first_size);
    const Overlap overlap(dimensions);
    const double radius_ratio = (scale / selection.mean_visit_radius) / std::sqrt(2.0);
    const double refs = static_cast<double>(tree.size());
    const double batch = static_cast<double>(batch_size);
    const double mu = selection.mean_visited;

    const double reused_cost = distance_cost(static_cast<double>(dimensions), hw.reused_leaf_tiers, false, hw);
    const double new_cost = distance_cost(static_cast<double>(dimensions), hw.new_leaf_tiers, false, hw);
    const double deepest = static_cast<double>(tree.projection_dimensions());
    const double point_cluster_cost = distance_cost(deepest, hw.point_cluster_tiers, true, hw);
    const double assignment_cost = distance_cost(deepest, hw.assignment_tiers, false, hw);
    const auto& retained = tree.retained_variance();
    const auto& level_dimensions = tree.level_dimensions();
    const double total_variance = std::accumulate(retained.begin(), retained.end(), 0.0);
    std::vector<LevelCost> levels;
    double mean_cluster_size = refs;
    for (std::size_t level = 0; level < level_dimensions.size(); ++level) {
        mean_cluster_size /= tree.fanout();
        const double weight = total_variance > 0.0 ? retained[level] / total_variance
                                                    : 1.0 / level_dimensions.size();
        levels.push_back({mean_cluster_size, weight,
                          distance_cost(static_cast<double>(level_dimensions[level]), hw.cluster_tiers, true, hw)});
    }

    double best = std::numeric_limits<double>::infinity();
    for (std::size_t capacity = 1; capacity <= batch_size; ++capacity) {
        const std::size_t anchors = rounded_quotient(batch_size, capacity);
        if (anchors > base.rows()) {
            continue;
        }
        const long double first_weight = (second_size - capacity) / (second_size - first_size);
        const long double second_weight = (static_cast<long double>(capacity) - first_size) /
                                          (second_size - first_size);
        const long double volume = std::fma(first_weight, first_volume, second_weight * second_volume);
        if (volume <= 0.0L) {
            continue;
        }
        const double n = static_cast<double>(capacity);
        const double p = overlap(radius_ratio *
                                 static_cast<double>(std::pow(volume, 1.0L / dimensions)));
        const double visits = n * mu;
        const double distinct = capacity == 1 || p == 0.0 ? visits :
                                p == 1.0 ? mu : mu * (-std::expm1(n * std::log1p(-p)) / p);
        if (distinct > refs * (1.0 + 8.0 * std::numeric_limits<double>::epsilon())) {
            // With a growing radius, overlap cannot recover at a larger capacity.
            if (volume_slope >= 0.0L) {
                break;
            }
            continue;
        }
        const double new_references = std::min({distinct, visits, refs});
        const double point_cost = (visits - new_references) * reused_cost + new_references * new_cost;

        double cluster_cost = 0.0;
        double remaining = refs;
        for (const auto& level : levels) {
            cluster_cost += remaining / level.mean_cluster_size * level.distance;
            remaining -= level.pruning_fraction * (refs - new_references);
        }
        const double point_to_cluster = levels.empty() ? 0.0 :
                                        n * new_references / mean_cluster_size * point_cluster_cost;
        const double modeled_anchors = batch / n;
        const double assignment = batch * (modeled_anchors * assignment_cost +
                                            minimum_cost(modeled_anchors, hw));
        const double cost = modeled_anchors * (point_cost + cluster_cost + point_to_cluster) + assignment;
        if (cost < best) {
            best = cost;
            selection.capacity = capacity;
            selection.anchors = anchors;
            selection.estimated_cycles = cost;
            selection.calibrated = true;
        }
    }
    return selection;
}

}  // namespace knnbatch
