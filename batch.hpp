#pragma once

#include "delta_tree.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace knnbatch {

Matrix fit_anchors(const Matrix& initial, std::size_t count, std::uint64_t seed = 0,
                   std::size_t iterations = 20);

// Full-space enclosing radii of the clusters in a trial fit.
std::vector<double> fit_cluster_radii(const Matrix& points, std::size_t count,
                                      std::uint64_t seed = 0, std::size_t iterations = 20);

class BatchSearch {
public:
    // The reference index must outlive the batch search.
    BatchSearch(const DeltaTree& tree, const Matrix& anchors);

    std::vector<Neighbors> search(const Matrix& queries, std::size_t k,
                                  std::size_t threads = 1) const;

    // Extend a same-k table in input order after the entire batch has completed.
    void append(const Matrix& queries, std::size_t k, std::vector<Neighbors>& table,
                std::size_t threads = 1) const;

private:
    const DeltaTree& tree_;
    std::vector<DeltaTree::Projection> anchors_;
};

}  // namespace knnbatch
