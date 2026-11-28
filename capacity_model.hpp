#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>

namespace knnbatch {

class DeltaTree;
class Matrix;

struct HardwareCosts {
    double element_bytes = 4.0;
    double simd_lanes = default_simd_lanes();
    double subtract = 1.0;
    double fused_multiply_add = 1.0;
    double add = 1.0;
    double minimum = 1.0;
    double permute = 3.0;
    double square_root = 12.0;

    // The four links connect L1, L2, L3 and main memory to the next faster tier.
    std::array<double, 4> latency = {5.0, 14.0, 50.0, 220.0};
    std::array<double, 4> bandwidth = {128.0, 64.0, 32.0, 8.0};

    // Operand locations: 0 = registers, 1 through 3 = caches, 4 = memory.
    std::array<unsigned, 2> reused_leaf_tiers = {2, 1};
    std::array<unsigned, 2> new_leaf_tiers = {2, 4};
    std::array<unsigned, 2> cluster_tiers = {2, 4};
    std::array<unsigned, 2> point_cluster_tiers = {2, 1};
    std::array<unsigned, 2> assignment_tiers = {2, 1};
    unsigned minimum_tier = 2;

private:
    static double default_simd_lanes() noexcept;
};

HardwareCosts read_hardware_costs(std::istream& input);

struct CapacityOptions {
    std::size_t samples = 256;
    std::size_t first_trial_anchors = 32;
    std::size_t second_trial_anchors = 4;
    std::uint64_t seed = 0;
    HardwareCosts hardware;
};

struct CapacitySelection {
    std::size_t capacity = 0;
    std::size_t anchors = 0;
    double estimated_cycles = 0.0;
    double mean_visited = 0.0;
    double mean_visit_radius = 0.0;
    bool calibrated = false;
};

CapacitySelection select_capacity(const DeltaTree& tree, const Matrix& base,
                                  std::size_t batch_size, std::size_t k,
                                  const CapacityOptions& options = {});

}  // namespace knnbatch
