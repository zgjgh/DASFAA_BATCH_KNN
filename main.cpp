#include "baselines.hpp"
#include "batch.hpp"
#include "capacity_model.hpp"
#include "io.hpp"
#include "profile.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace knnbatch;
using Clock = std::chrono::steady_clock;

struct Options {
    std::string method;
    std::string data, references, base, queries, output, hardware, dataset_key;
    TreeOptions tree;
    CapacityOptions model;
    std::size_t k = 10;
    std::size_t capacity = 0;
    std::size_t threads = 0;
    std::size_t partitions = 32;
    std::uint64_t seed = 0;
    bool profile = false;
};

struct Input {
    Matrix references;
    Matrix base;
    Matrix queries;
};

void usage(std::ostream& out) {
    out << "batch_knn METHOD (--data FILE | --references I --queries W [--base U])\n"
        << "Methods: point, batch, model, parallel, scan, idistance, faiss, nanoflann\n"
        << "Options: --k K --fanout F --leaf-size N --pca-dims D1,D2,...\n"
        << "         --capacity N --threads N --seed N --output FILE --partitions N\n"
        << "         --hardware FILE --samples N --trial-anchors A B\n"
        << "         --dataset-key KEY --profile\n";
}

template <class Integer>
Integer integer(std::string_view value, std::string_view key, bool allow_zero = false) {
    Integer result{};
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        (!allow_zero && result == 0)) {
        throw std::invalid_argument("invalid value for " + std::string(key));
    }
    return result;
}

Options parse(int argc, char** argv) {
    Options options;
    options.method = argv[1];
    const std::vector<std::string_view> methods = {
        "point", "batch", "model", "parallel", "scan", "idistance", "faiss", "nanoflann"};
    if (std::find(methods.begin(), methods.end(), options.method) == methods.end()) {
        throw std::invalid_argument("invalid search method");
    }
    for (int i = 2; i < argc; ++i) {
        const std::string_view key = argv[i];
        const auto argument = [&]() -> std::string_view {
            if (++i == argc) throw std::invalid_argument("missing value for " + std::string(key));
            return argv[i];
        };
        const auto count = [&]() { return integer<std::size_t>(argument(), key); };
        if (key == "--data") options.data = argument();
        else if (key == "--references") options.references = argument();
        else if (key == "--base") options.base = argument();
        else if (key == "--queries") options.queries = argument();
        else if (key == "--output") options.output = argument();
        else if (key == "--hardware") options.hardware = argument();
        else if (key == "--dataset-key") options.dataset_key = argument();
        else if (key == "--profile") options.profile = true;
        else if (key == "--k") options.k = count();
        else if (key == "--fanout") options.tree.fanout = count();
        else if (key == "--leaf-size") options.tree.leaf_size = count();
        else if (key == "--capacity") options.capacity = count();
        else if (key == "--threads") options.threads = count();
        else if (key == "--partitions") options.partitions = count();
        else if (key == "--samples") options.model.samples = count();
        else if (key == "--seed") options.seed = integer<std::uint64_t>(argument(), key, true);
        else if (key == "--trial-anchors") {
            options.model.first_trial_anchors = count();
            options.model.second_trial_anchors = count();
        } else if (key == "--pca-dims") {
            auto remaining = argument();
            for (;;) {
                const auto comma = remaining.find(',');
                options.tree.dimensions.push_back(
                    integer<std::size_t>(remaining.substr(0, comma), key));
                if (comma == std::string_view::npos) break;
                remaining.remove_prefix(comma + 1);
            }
        } else {
            throw std::invalid_argument("unknown option " + std::string(key));
        }
    }
    if ((options.data.empty() && (options.references.empty() || options.queries.empty())) ||
        (!options.data.empty() &&
         (!options.references.empty() || !options.base.empty() || !options.queries.empty()))) {
        throw std::invalid_argument("provide --data or separate input files");
    }
    const auto& method = options.method;
    if (options.threads == 0) options.threads = method == "parallel" ? 16 : 1;
    if (options.threads > 1 && method != "parallel" &&
        method != "faiss" && method != "nanoflann") {
        throw std::invalid_argument("thread count applies to parallel, faiss and nanoflann");
    }
    if (options.capacity && method != "batch" && method != "parallel") {
        throw std::invalid_argument("fixed capacity applies to batch and parallel");
    }
    options.model.seed = options.seed;
    if (!options.hardware.empty()) {
        if (method != "model") throw std::invalid_argument("hardware costs apply to model");
        std::ifstream stream(options.hardware);
        if (!stream) throw std::runtime_error("cannot open hardware cost file");
        options.model.hardware = read_hardware_costs(stream);
    }
    return options;
}

Input read_input(const Options& options) {
    const auto read = [&](const std::string& path) {
        return read_vectors(path, options.dataset_key);
    };
    if (options.data.empty()) {
        auto references = read(options.references);
        auto base = options.base.empty() ? Matrix(0, references.cols()) : read(options.base);
        auto queries = read(options.queries);
        return {std::move(references), std::move(base), std::move(queries)};
    }

    const auto data = read(options.data);
    if (data.rows() < 4) throw std::invalid_argument("a data split requires at least four rows");
    std::vector<std::size_t> order(data.rows());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 random(options.seed);
    std::shuffle(order.begin(), order.end(), random);
    const auto n_reference = data.rows() / 2;
    const auto n_base = data.rows() / 4;
    Input input{Matrix(n_reference, data.cols()), Matrix(n_base, data.cols()),
                Matrix(data.rows() - n_reference - n_base, data.cols())};
    auto index = order.begin();
    for (auto* part : {&input.references, &input.base, &input.queries}) {
        for (std::size_t i = 0; i < part->rows(); ++i, ++index) {
            std::copy_n(data.row(*index), data.cols(), part->row(i));
        }
    }
    return input;
}

double seconds(Clock::duration duration) {
    return std::chrono::duration<double>(duration).count();
}

template <class Search>
std::vector<Neighbors> measure_search(const Options& options, Search&& search) {
    const auto& method = options.method;
    const bool collect_cycles = options.profile &&
        (method == "point" || method == "batch" || method == "model");
    SearchProfile profile(collect_cycles);
    auto results = search();
    const auto metrics = profile.stop();
    std::cout << "search_seconds " << metrics.seconds << '\n';
    if (collect_cycles) {
        if (metrics.cycles) std::cout << "cpu_cycles " << *metrics.cycles << '\n';
        else std::cout << "cpu_cycles unavailable\n";
    }
    return results;
}

std::vector<Neighbors> run(const Options& options, const Input& input) {
    const auto& method = options.method;
    if (method == "scan" || method == "idistance" || method == "faiss" || method == "nanoflann") {
        const auto kind = method == "scan" ? BaselineMethod::scan :
                          method == "idistance" ? BaselineMethod::idistance :
                          method == "faiss" ? BaselineMethod::faiss : BaselineMethod::nanoflann;
        const Baseline baseline(kind, input.references, options.partitions, options.seed);
        return measure_search(options, [&] {
            return baseline.search(input.queries, options.k, options.threads);
        });
    }

    const auto construction_model_begin = method == "model" ? Clock::now() : Clock::time_point{};
    const DeltaTree tree(input.references, options.tree);
    if (method == "point") {
        return measure_search(options, [&] {
            std::vector<Neighbors> results;
            results.reserve(input.queries.rows());
            for (std::size_t i = 0; i < input.queries.rows(); ++i) {
                results.push_back(tree.search(input.queries.row(i), options.k));
            }
            return results;
        });
    }

    const auto batch_size = input.queries.rows();
    std::size_t capacity = std::min(options.capacity, batch_size);
    std::size_t anchor_count = std::min({std::size_t{150}, batch_size, input.base.rows()});
    if (capacity != 0) {
        const auto remainder = batch_size % capacity;
        anchor_count = std::min(input.base.rows(),
            batch_size / capacity + (remainder >= capacity - capacity / 2));
    }
    if (method == "model") {
        const auto selected = select_capacity(tree, input.base, batch_size, options.k, options.model);
        const auto construction_model_time = Clock::now() - construction_model_begin;
        capacity = selected.capacity;
        anchor_count = selected.anchors;
        std::cout << "construction_model_seconds " << seconds(construction_model_time) << '\n'
                  << "model_calibrated " << selected.calibrated << '\n'
                  << "mean_visited_references " << selected.mean_visited << '\n'
                  << "mean_visit_radius " << selected.mean_visit_radius << '\n';
        if (selected.calibrated) {
            std::cout << "estimated_cycles " << selected.estimated_cycles << '\n';
        }
    }
    if (capacity == 0) {
        const auto remainder = batch_size % anchor_count;
        capacity = batch_size / anchor_count + (remainder >= anchor_count - anchor_count / 2);
    }

    const auto anchors = fit_anchors(input.base, anchor_count, options.seed);
    const BatchSearch batch(tree, anchors);
    std::cout << "capacity " << capacity << '\n'
              << "anchors " << anchor_count << '\n';
    return measure_search(options, [&] {
        std::vector<Neighbors> results;
        batch.append(input.queries, options.k, results, options.threads);
        return results;
    });
}

void write_results(const std::string& path, const std::vector<Neighbors>& rows) {
    if (std::ifstream(path, std::ios::binary)) {
        throw std::invalid_argument("result file already exists");
    }
    std::ofstream output(path);
    if (!output) throw std::runtime_error("cannot open result file");
    output << std::setprecision(17);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (const auto& neighbor : rows[i]) {
            output << i << '\t' << neighbor.id << '\t' << neighbor.squared_distance << '\n';
        }
    }
    output.close();
    if (!output) throw std::runtime_error("cannot write result file");
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1 || std::string_view(argv[1]) == "--help") {
        usage(std::cout);
        return argc == 1 ? 1 : 0;
    }
    try {
        const auto options = parse(argc, argv);
        const auto input = read_input(options);
        if (input.references.rows() < options.k || input.queries.rows() == 0 ||
            input.queries.cols() != input.references.cols() ||
            input.base.cols() != input.references.cols()) {
            throw std::invalid_argument("invalid input sizes or dimensions for kNN search");
        }
        if (input.base.rows() == 0 && (options.method == "batch" ||
            options.method == "parallel" || options.method == "model")) {
            throw std::invalid_argument("batch search requires an initial query set");
        }
        std::cout << std::setprecision(9) << "method " << options.method << '\n';
        const auto results = run(options, input);
        std::cout << "queries " << results.size() << '\n';
        if (!options.output.empty()) write_results(options.output, results);
    } catch (const std::exception& error) {
        std::cerr << "batch_knn: " << error.what() << '\n';
        return 1;
    }
}
