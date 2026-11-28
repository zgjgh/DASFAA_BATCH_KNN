#pragma once

#include "delta_tree.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace knnbatch {

enum class BaselineMethod { scan, idistance, faiss, nanoflann };

class Baseline {
public:
    // The reference matrix must remain alive and unchanged while the index is in use.
    Baseline(BaselineMethod method, const Matrix& references,
             std::size_t partitions = 32, std::uint64_t seed = 0);
    ~Baseline();

    std::vector<Neighbors> search(const Matrix& queries, std::size_t k,
                                  std::size_t threads = 1) const;

private:
    struct Index;
    BaselineMethod method_;
    const Matrix& references_;
    std::unique_ptr<Index> index_;
};

}  // namespace knnbatch
