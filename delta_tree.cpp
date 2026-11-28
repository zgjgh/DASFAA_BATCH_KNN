#include "delta_tree.hpp"

#include "kmeans.hpp"
#include "top_k.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>

namespace knnbatch {
namespace {

using DoubleRows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using FloatRows = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct Node;

struct Branch {
    Projection center;
    double radius = 0.0;
    std::size_t begin = 0;
    std::size_t end = 0;
    std::unique_ptr<Node> child;
};

struct Node {
    std::size_t level = 0;
    std::vector<Branch> branches;
};

struct PendingNode {
    const Node* node;
    double lower_bound;
};

struct LaterBound {
    bool operator()(const PendingNode& first, const PendingNode& second) const {
        return first.lower_bound > second.lower_bound;
    }
};

struct SearchQuery {
    SearchQuery(const float* point, const Projection& projected,
                std::size_t k, std::size_t dimensions)
        : point(point), projected(&projected), best(k, dimensions) {}

    const float* point;
    const Projection* projected;
    detail::TopK best;
};

std::vector<std::size_t> projection_schedule(const TreeOptions& options,
                                             std::size_t dimensions) {
    if (options.dimensions.empty()) {
        std::vector<std::size_t> schedule;
        for (std::size_t prefix : {4, 8, 16, 32, 64}) {
            schedule.push_back(std::min(dimensions, prefix));
            if (prefix >= dimensions) {
                break;
            }
        }
        return schedule;
    }
    if (options.dimensions.front() == 0 || options.dimensions.back() > dimensions ||
        !std::is_sorted(options.dimensions.begin(), options.dimensions.end())) {
        throw std::invalid_argument("PCA dimensions must be positive, nondecreasing and at most D");
    }
    return options.dimensions;
}

}  // namespace

struct DeltaTree::Impl {
    Impl(const Matrix& input, const TreeOptions& options)
        : references(input.rows(), input.cols()), reference_ids(input.rows()),
          fanout(options.fanout), leaf_size(options.leaf_size) {
        if (input.rows() == 0 || input.cols() == 0) {
            throw std::invalid_argument("the reference matrix must be nonempty");
        }
        if (fanout < 2 || leaf_size == 0) {
            throw std::invalid_argument("the fanout must be at least two and the leaf threshold positive");
        }
        const auto eigen_limit = static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max());
        if (input.rows() > eigen_limit || input.cols() > eigen_limit) {
            throw std::length_error("reference matrix exceeds the PCA index range");
        }
        const auto schedule = projection_schedule(options, input.cols());
        const auto projected_dims = static_cast<Eigen::Index>(schedule.back());
        const auto eigen_rows = static_cast<Eigen::Index>(input.rows());
        const auto eigen_dims = static_cast<Eigen::Index>(input.cols());
        if (eigen_rows > std::numeric_limits<Eigen::Index>::max() / projected_dims ||
            eigen_dims > std::numeric_limits<Eigen::Index>::max() / eigen_dims) {
            throw std::length_error("PCA matrix exceeds the index range");
        }

        const Eigen::VectorXd variance = fit_basis(input, projected_dims);
        DoubleRows projected(eigen_rows, projected_dims);
        for_each_block(input, [&](const Eigen::Map<const FloatRows>& block, Eigen::Index offset) {
            DoubleRows centered = block.cast<double>();
            centered.rowwise() -= mean.transpose();
            projected.middleRows(offset, block.rows()).noalias() = centered * basis;
        });

        std::iota(reference_ids.begin(), reference_ids.end(), std::size_t{0});
        root = build_node(projected, schedule, 0, 0, input.rows());
        for (std::size_t i = 0; i < input.rows(); ++i) {
            std::copy_n(input.row(reference_ids[i]), input.cols(), references.row(i));
        }

        const double total_variance = variance.sum();
        for (std::size_t prefix : level_dims) {
            const auto used = static_cast<Eigen::Index>(prefix);
            level_variance.push_back(total_variance == 0.0 ? 1.0 :
                std::min(1.0, variance.tail(used).sum() / total_variance));
        }
        basis = basis.leftCols(static_cast<Eigen::Index>(level_dims.back())).eval();
        const Eigen::MatrixXd gram = basis.transpose() * basis;
        const double residual = (gram - Eigen::MatrixXd::Identity(gram.rows(), gram.cols())).norm();
        const double prefix = static_cast<double>(basis.cols());
        const double dimension = static_cast<double>(basis.rows());
        const double epsilon = std::numeric_limits<double>::epsilon();

        // Allow for the accumulated rounding in PCA, cluster radii and distance bounds.
        projection_norm = std::sqrt(1.0 + residual + 8.0 * epsilon * dimension * prefix);
        rounding_factor = 32.0 * epsilon * ((dimension + 2.0) * std::sqrt(prefix) + prefix + 1.0);
    }

    template<class Visit>
    void for_each_block(const Matrix& input, Visit visit) const {
        const auto columns = static_cast<Eigen::Index>(input.cols());
        const std::size_t block_size = 1024;
        for (std::size_t begin = 0; begin < input.rows();) {
            const auto rows = std::min(block_size, input.rows() - begin);
            visit(Eigen::Map<const FloatRows>(input.row(begin), static_cast<Eigen::Index>(rows), columns),
                  static_cast<Eigen::Index>(begin));
            begin += rows;
        }
    }

    Eigen::VectorXd fit_basis(const Matrix& input, Eigen::Index projected_dims) {
        const auto columns = static_cast<Eigen::Index>(input.cols());
        mean = Eigen::VectorXd::Zero(columns);
        for_each_block(input, [&](const Eigen::Map<const FloatRows>& block, Eigen::Index) {
            if (!block.allFinite()) {
                throw std::invalid_argument("reference coordinates must be finite");
            }
            mean += block.cast<double>().colwise().sum().transpose();
        });
        mean /= static_cast<double>(input.rows());

        Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(columns, columns);
        double largest_squared_norm = 0.0;
        for_each_block(input, [&](const Eigen::Map<const FloatRows>& block, Eigen::Index) {
            DoubleRows centered = block.cast<double>();
            centered.rowwise() -= mean.transpose();
            largest_squared_norm = std::max(largest_squared_norm, centered.rowwise().squaredNorm().maxCoeff());
            covariance.selfadjointView<Eigen::Lower>().rankUpdate(centered.transpose());
        });
        reference_norm = std::sqrt(largest_squared_norm);
        covariance /= static_cast<double>(input.rows());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(covariance);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("PCA eigensolver failed");
        }
        basis = solver.eigenvectors().rightCols(projected_dims).rowwise().reverse();
        return solver.eigenvalues().cwiseMax(0.0);
    }

    std::vector<Branch> partition(const DoubleRows& projected, std::size_t dims,
                                  std::size_t begin, std::size_t end) {
        const std::size_t count = std::min(fanout, end - begin);
        const auto row = [&](std::size_t i) {
            return projected.row(static_cast<Eigen::Index>(reference_ids[begin + i])).data();
        };
        const auto fit = detail::kmeans(end - begin, dims, count, begin, 25, row);
        std::vector<std::size_t> offsets(count, 0);
        for (const auto label : fit.labels) {
            ++offsets[label];
        }
        std::vector<Branch> branches(count);
        std::size_t offset = begin;
        for (std::size_t i = 0; i < count; ++i) {
            Branch& branch = branches[i];
            branch.center.assign(fit.centers.data() + i * dims,
                                 fit.centers.data() + (i + 1) * dims);
            branch.begin = offset;
            offset += offsets[i];
            branch.end = offset;
            offsets[i] = branch.begin;
        }
        std::vector<std::size_t> partitioned(end - begin);
        for (std::size_t i = 0; i < fit.labels.size(); ++i) {
            const auto label = fit.labels[i];
            Branch& branch = branches[label];
            const double squared = detail::squared_distance(row(i), branch.center.data(), dims);
            branch.radius = std::max(branch.radius, squared);
            partitioned[offsets[label]++ - begin] = reference_ids[begin + i];
        }
        std::copy(partitioned.begin(), partitioned.end(), reference_ids.begin() + begin);
        for (auto& branch : branches) {
            branch.radius = std::sqrt(branch.radius);
        }
        return branches;
    }

    std::unique_ptr<Node> build_node(const DoubleRows& projected,
                                     const std::vector<std::size_t>& schedule,
                                     std::size_t level, std::size_t begin, std::size_t end) {
        const std::size_t prefix = schedule[std::min(level, schedule.size() - 1)];
        if (level == level_dims.size()) {
            level_dims.push_back(prefix);
        }
        auto node = std::make_unique<Node>();
        node->level = level;
        node->branches = partition(projected, prefix, begin, end);
        for (auto& branch : node->branches) {
            if (branch.end - branch.begin > leaf_size) {
                branch.child = build_node(projected, schedule, level + 1, branch.begin, branch.end);
            }
        }
        return node;
    }

    Projection project(const float* point) const {
        const Eigen::Map<const Eigen::VectorXf> coordinates(point, mean.size());
        if (!coordinates.allFinite()) {
            throw std::invalid_argument("query coordinates must be finite");
        }
        Projection projected(static_cast<std::size_t>(basis.cols()));
        Eigen::Map<Eigen::VectorXd>(projected.data(), basis.cols()).noalias() =
            basis.transpose() * (coordinates.cast<double>() - mean);
        return projected;
    }

    double centered_norm(const float* point) const {
        const Eigen::Map<const Eigen::VectorXf> coordinates(point, mean.size());
        return (coordinates.cast<double>() - mean).norm();
    }

    void validate_k(std::size_t k) const {
        if (k == 0 || k > references.rows()) {
            throw std::invalid_argument("k must be between one and the reference count");
        }
    }

    void scan(const Branch& branch, SearchQuery& query, LeafStats* stats) const {
        const auto dimensions = references.cols();
        if (stats) {
            stats->visited += branch.end - branch.begin;
            double largest = 0.0;
            for (std::size_t i = branch.begin; i < branch.end; ++i) {
                const double squared = squared_distance(query.point, references.row(i), dimensions);
                largest = std::max(largest, squared);
                query.best.offer({reference_ids[i], squared});
            }
            stats->radius = std::max(stats->radius, std::sqrt(largest));
            return;
        }
        for (std::size_t i = branch.begin; i < branch.end; ++i) {
            query.best.offer_point(reference_ids[i], query.point, references.row(i));
        }
    }

    void search(const Projection& anchor, std::vector<SearchQuery>& queries, LeafStats* stats) const {
        double query_radius_squared = 0.0;
        double max_query_norm = 0.0;
        for (const auto& query : queries) {
            const double anchor_distance = detail::squared_distance(
                anchor.data(), query.projected->data(), anchor.size());
            const double query_norm = centered_norm(query.point);
            if (!std::isfinite(anchor_distance) || !std::isfinite(query_norm)) {
                throw std::invalid_argument("query and anchor coordinates must be finite");
            }
            query_radius_squared = std::max(query_radius_squared, anchor_distance);
            max_query_norm = std::max(max_query_norm, query_norm);
        }
        const double anchor_norm = std::sqrt(std::inner_product(anchor.begin(), anchor.end(), anchor.begin(), 0.0));
        if (!std::isfinite(anchor_norm)) {
            throw std::invalid_argument("anchor coordinates must be finite");
        }
        const double radius = std::sqrt(query_radius_squared);
        const double slack = rounding_factor * (reference_norm + max_query_norm + anchor_norm + radius);

        std::priority_queue<PendingNode, std::vector<PendingNode>, LaterBound> queue;
        queue.push({root.get(), 0.0});
        double cluster_bound = std::numeric_limits<double>::infinity();
        while (!queue.empty() && queue.top().lower_bound <= cluster_bound) {
            const Node& node = *queue.top().node;
            queue.pop();
            const std::size_t dims = level_dims[node.level];
            for (const auto& branch : node.branches) {
                const double lower_bound = std::sqrt(
                    detail::squared_distance(anchor.data(), branch.center.data(), dims)) - branch.radius;
                if (lower_bound > cluster_bound) {
                    continue;
                }
                if (branch.child) {
                    queue.push({branch.child.get(), lower_bound});
                    continue;
                }

                double max_bound_squared = 0.0;
                for (auto& query : queries) {
                    const double point_bound = query.projected == &anchor ? lower_bound :
                        std::sqrt(detail::squared_distance(query.projected->data(), branch.center.data(), dims)) -
                        branch.radius;
                    if (point_bound <= projection_norm * query.best.bound() + slack) {
                        scan(branch, query, stats);
                    }
                    max_bound_squared = std::max(max_bound_squared, query.best.squared_bound());
                }
                cluster_bound = radius + projection_norm * std::sqrt(max_bound_squared) + slack;
            }
        }
    }

    Matrix references;
    std::vector<std::size_t> reference_ids;
    std::size_t fanout;
    std::size_t leaf_size;
    std::vector<std::size_t> level_dims;
    std::vector<double> level_variance;
    Eigen::VectorXd mean;
    Eigen::MatrixXd basis;
    double reference_norm;
    double projection_norm;
    double rounding_factor;
    std::unique_ptr<Node> root;
};

DeltaTree::DeltaTree(const Matrix& references, const TreeOptions& options)
    : impl_(std::make_unique<Impl>(references, options)) {}

DeltaTree::~DeltaTree() = default;
DeltaTree::DeltaTree(DeltaTree&&) noexcept = default;
DeltaTree& DeltaTree::operator=(DeltaTree&&) noexcept = default;

std::size_t DeltaTree::size() const { return impl_->references.rows(); }
std::size_t DeltaTree::dimensions() const { return impl_->references.cols(); }
std::size_t DeltaTree::projection_dimensions() const { return impl_->level_dims.back(); }
std::size_t DeltaTree::fanout() const { return impl_->fanout; }
const std::vector<std::size_t>& DeltaTree::level_dimensions() const { return impl_->level_dims; }
const std::vector<double>& DeltaTree::retained_variance() const { return impl_->level_variance; }

DeltaTree::Projection DeltaTree::project(const float* point) const {
    return impl_->project(point);
}

Neighbors DeltaTree::search(const float* query, std::size_t k, LeafStats* stats) const {
    impl_->validate_k(k);
    const auto projected = project(query);
    std::vector<SearchQuery> queries;
    queries.emplace_back(query, projected, k, dimensions());
    if (stats) {
        *stats = {};
    }
    impl_->search(projected, queries, stats);
    return std::move(queries.front().best).sorted();
}

void DeltaTree::search_cluster(const Matrix& queries, const std::vector<Projection>& projected,
                               const std::vector<std::size_t>& members, const Projection& anchor,
                               std::size_t k, std::vector<Neighbors>& results) const {
    impl_->validate_k(k);
    if (queries.cols() != dimensions() || results.size() != queries.rows() ||
        projected.size() != queries.rows() || anchor.size() != projection_dimensions()) {
        throw std::invalid_argument("query cluster dimensions do not match the index");
    }
    if (members.empty()) {
        return;
    }
    std::vector<SearchQuery> active;
    active.reserve(members.size());
    for (const auto member : members) {
        if (member >= queries.rows() || projected[member].size() != anchor.size()) {
            throw std::invalid_argument("invalid query cluster member");
        }
        active.emplace_back(queries.row(member), projected[member], k, queries.cols());
    }
    impl_->search(anchor, active, nullptr);
    for (std::size_t i = 0; i < members.size(); ++i) {
        results[members[i]] = std::move(active[i].best).sorted();
    }
}

}  // namespace knnbatch
