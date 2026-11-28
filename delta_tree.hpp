#pragma once

#include "matrix.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace knnbatch {

struct TreeOptions {
    std::size_t fanout = 8;
    std::size_t leaf_size = 64;
    // Positive, nondecreasing PCA prefix sizes. The last size applies to deeper levels.
    std::vector<std::size_t> dimensions;
};

struct Neighbor {
    std::size_t id;
    double squared_distance;
};

using Neighbors = std::vector<Neighbor>;
using Projection = std::vector<double>;

struct LeafStats {
    std::size_t visited = 0;
    double radius = 0;
};

class DeltaTree {
public:
    using Projection = knnbatch::Projection;

    explicit DeltaTree(const Matrix& references, const TreeOptions& options = {});
    ~DeltaTree();
    DeltaTree(DeltaTree&&) noexcept;
    DeltaTree& operator=(DeltaTree&&) noexcept;

    std::size_t size() const;
    std::size_t dimensions() const;
    std::size_t projection_dimensions() const;
    std::size_t fanout() const;
    const std::vector<std::size_t>& level_dimensions() const;
    const std::vector<double>& retained_variance() const;

    Projection project(const float* point) const;
    Neighbors search(const float* query, std::size_t k, LeafStats* stats = nullptr) const;
    // Query projections and the anchor use this tree's PCA coordinates.
    void search_cluster(const Matrix& queries,
                        const std::vector<Projection>& projected,
                        const std::vector<std::size_t>& members,
                        const Projection& anchor, std::size_t k,
                        std::vector<Neighbors>& results) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace knnbatch
