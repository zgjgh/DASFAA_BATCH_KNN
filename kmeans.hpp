#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace knnbatch::detail {

struct KMeans {
    std::vector<double> centers;
    std::vector<std::size_t> labels;
};

template<class X, class Y>
double squared_distance(const X* x, const Y* y, std::size_t dimensions) {
    double total = 0.0;
#ifdef KNNBATCH_SIMD
#pragma omp simd reduction(+:total)
#endif
    for (std::size_t j = 0; j < dimensions; ++j) {
        const double difference = static_cast<double>(x[j]) - static_cast<double>(y[j]);
        total += difference * difference;
    }
    return total;
}

template<class Row>
KMeans kmeans(std::size_t rows, std::size_t cols, std::size_t count,
              std::uint64_t seed, std::size_t iterations, Row row) {
    const auto copy_center = [cols](const auto* point, double* center) {
        std::copy_n(point, cols, center);
    };

    KMeans fit;
    fit.centers.resize(count * cols);
    fit.labels.assign(rows, count);
    if (rows == count) {
        for (std::size_t i = 0; i < rows; ++i) {
            copy_center(row(i), fit.centers.data() + i * cols);
            fit.labels[i] = i;
        }
        return fit;
    }
    std::vector<double> distances(rows, std::numeric_limits<double>::infinity());
    std::mt19937_64 generator(seed);
    std::uniform_int_distribution<std::size_t> choose_row(0, rows - 1);
    std::size_t selected = choose_row(generator);

    for (std::size_t cluster = 0; cluster < count; ++cluster) {
        double* center = fit.centers.data() + cluster * cols;
        copy_center(row(selected), center);
        if (cluster + 1 == count) {
            break;
        }
        double total = 0.0;
        for (std::size_t i = 0; i < rows; ++i) {
            distances[i] = std::min(distances[i], squared_distance(row(i), center, cols));
            total += distances[i];
        }
        if (total > 0.0) {
            const double threshold = std::generate_canonical<double, 53>(generator) * total;
            double cumulative = 0.0;
            for (std::size_t i = 0; i < rows; ++i) {
                cumulative += distances[i];
                if (distances[i] > 0.0) {
                    selected = i;
                    if (cumulative > threshold) {
                        break;
                    }
                }
            }
        } else {
            selected = choose_row(generator);
        }
    }

    std::vector<std::size_t> population(count);
    std::vector<double> sums(count * cols);
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        std::fill(population.begin(), population.end(), 0);
        bool changed = false;
        for (std::size_t i = 0; i < rows; ++i) {
            const auto* point = row(i);
            std::size_t nearest = 0;
            double best = std::numeric_limits<double>::infinity();
            for (std::size_t cluster = 0; cluster < count; ++cluster) {
                const double distance = squared_distance(point, fit.centers.data() + cluster * cols, cols);
                if (distance < best ||
                    (distance == best && population[cluster] < population[nearest])) {
                    nearest = cluster;
                    best = distance;
                }
            }
            changed = changed || fit.labels[i] != nearest;
            fit.labels[i] = nearest;
            distances[i] = best;
            ++population[nearest];
        }
        for (std::size_t cluster = 0; cluster < count; ++cluster) {
            if (population[cluster] != 0) {
                continue;
            }
            std::size_t farthest = rows;
            for (std::size_t i = 0; i < rows; ++i) {
                if (population[fit.labels[i]] > 1 &&
                    (farthest == rows || distances[i] > distances[farthest])) {
                    farthest = i;
                }
            }
            --population[fit.labels[farthest]];
            fit.labels[farthest] = cluster;
            ++population[cluster];
            changed = true;
        }
        if (!changed) {
            break;
        }

        std::fill(sums.begin(), sums.end(), 0.0);
        for (std::size_t i = 0; i < rows; ++i) {
            const auto* point = row(i);
            double* sum = sums.data() + fit.labels[i] * cols;
            for (std::size_t j = 0; j < cols; ++j) {
                sum[j] += point[j];
            }
        }
        for (std::size_t cluster = 0; cluster < count; ++cluster) {
            for (std::size_t j = 0; j < cols; ++j) {
                const std::size_t offset = cluster * cols + j;
                fit.centers[offset] = sums[offset] / static_cast<double>(population[cluster]);
            }
        }
    }
    return fit;
}

}  // namespace knnbatch::detail
