#include "io.hpp"

#ifdef KNNBATCH_USE_HDF5
#include <hdf5.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace knnbatch {
namespace {

constexpr std::size_t word_bytes = 4;
static_assert(sizeof(float) == word_bytes && std::numeric_limits<float>::is_iec559,
              "binary vectors require IEEE 754 single-precision floats");

enum class Coordinates : std::size_t { bytes = 1, floats = word_bytes };

std::uintmax_t file_size(std::ifstream& file) {
    file.seekg(0, std::ios::end);
    const auto bytes = file.tellg();
    file.seekg(0, std::ios::beg);
    if (bytes < 0 || !file) {
        throw std::runtime_error("cannot determine binary vector file length");
    }
    return static_cast<std::uintmax_t>(static_cast<std::streamoff>(bytes));
}

std::uint32_t read_word(std::ifstream& file) {
    unsigned char bytes[word_bytes];
    if (!file.read(reinterpret_cast<char*>(bytes), word_bytes)) {
        throw std::runtime_error("incomplete binary vector header");
    }
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < word_bytes; ++i) {
        value |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    }
    return value;
}

void validate_finite(const float* begin, std::size_t count) {
    if (!std::all_of(begin, begin + count, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("binary vector coordinates must be finite");
    }
}

void read_floats(std::ifstream& file, float* destination, std::size_t count) {
    const std::uint32_t one = 1;
    const bool little_endian = *reinterpret_cast<const unsigned char*>(&one) == 1;
    constexpr std::size_t block_floats = 1 << 20;
    while (count != 0) {
        const auto block = std::min(count, block_floats);
        auto* bytes = reinterpret_cast<char*>(destination);
        if (!file.read(bytes, static_cast<std::streamsize>(block * word_bytes))) {
            throw std::runtime_error("incomplete binary vector data");
        }
        if (!little_endian) {
            for (std::size_t i = 0; i < block; ++i) {
                std::reverse(bytes + i * word_bytes, bytes + (i + 1) * word_bytes);
            }
        }
        validate_finite(destination, block);
        destination += block;
        count -= block;
    }
}

void read_coordinates(std::ifstream& file, float* output, std::size_t count,
                      Coordinates coordinates) {
    if (coordinates == Coordinates::floats) {
        read_floats(file, output, count);
        return;
    }
    unsigned char bytes[4096];
    while (count != 0) {
        const auto block = std::min(count, sizeof(bytes));
        if (!file.read(reinterpret_cast<char*>(bytes), static_cast<std::streamsize>(block))) {
            throw std::runtime_error("incomplete binary vector data");
        }
        std::copy_n(bytes, block, output);
        output += block;
        count -= block;
    }
}

Matrix read_bin(std::ifstream& file, Coordinates format) {
    const auto bytes = file_size(file);
    const auto rows = read_word(file);
    const auto dimensions = read_word(file);
    const auto payload = bytes - 2 * word_bytes;
    const auto width = static_cast<std::size_t>(format);
    const auto coordinates = payload / width;
    if (dimensions == 0 || payload % width != 0 ||
        coordinates % dimensions != 0 || coordinates / dimensions != rows) {
        throw std::runtime_error("binary vector header does not match the file length");
    }
    Matrix matrix(rows, dimensions);
    if (rows != 0) {
        read_coordinates(file, matrix.row(0), matrix.rows() * matrix.cols(), format);
    }
    return matrix;
}

Matrix read_vecs(std::ifstream& file, Coordinates format) {
    const auto bytes = file_size(file);
    const auto dimensions = read_word(file);
    const auto record_bytes = word_bytes + static_cast<std::uintmax_t>(dimensions) *
                                             static_cast<std::size_t>(format);
    const auto rows = bytes / record_bytes;
    if (dimensions == 0 || dimensions > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        bytes % record_bytes != 0 || rows > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("vector record size does not match the file length");
    }
    Matrix matrix(static_cast<std::size_t>(rows), dimensions);
    for (std::size_t i = 0; i < matrix.rows(); ++i) {
        if (i != 0 && read_word(file) != dimensions) {
            throw std::runtime_error("vector records have inconsistent dimensions");
        }
        read_coordinates(file, matrix.row(i), matrix.cols(), format);
    }
    return matrix;
}

#ifdef KNNBATCH_USE_HDF5
template<herr_t (*Close)(hid_t)>
class Hdf5Handle {
public:
    Hdf5Handle(hid_t id, const char* error) : id_(id) {
        if (id < 0) throw std::runtime_error(error);
    }
    Hdf5Handle(const Hdf5Handle&) = delete;
    Hdf5Handle& operator=(const Hdf5Handle&) = delete;
    ~Hdf5Handle() { Close(id_); }
    hid_t get() const { return id_; }

private:
    hid_t id_;
};

Matrix read_hdf5(const std::string& path, const std::string& key) {
    if (key.empty()) throw std::invalid_argument("HDF5 input requires a dataset key");
    Hdf5Handle<H5Fclose> file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT),
                             "cannot open HDF5 vector file");
    Hdf5Handle<H5Dclose> dataset(H5Dopen2(file.get(), key.c_str(), H5P_DEFAULT),
                                "cannot open HDF5 vector dataset");
    Hdf5Handle<H5Sclose> space(H5Dget_space(dataset.get()), "cannot read HDF5 dataset shape");
    Hdf5Handle<H5Tclose> type(H5Dget_type(dataset.get()), "cannot read HDF5 dataset type");
    const auto data_class = H5Tget_class(type.get());
    if (data_class != H5T_FLOAT && data_class != H5T_INTEGER) {
        throw std::runtime_error("HDF5 vector coordinates must be numeric");
    }
    hsize_t shape[2];
    if (H5Sget_simple_extent_ndims(space.get()) != 2 ||
        H5Sget_simple_extent_dims(space.get(), shape, nullptr) < 0 ||
        shape[0] > std::numeric_limits<std::size_t>::max() ||
        shape[1] == 0 || shape[1] > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("HDF5 vector dataset must be a rows-by-dimensions matrix");
    }
    Matrix matrix(static_cast<std::size_t>(shape[0]), static_cast<std::size_t>(shape[1]));
    if (matrix.rows() != 0) {
        if (H5Dread(dataset.get(), H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                    matrix.row(0)) < 0) {
            throw std::runtime_error("cannot read HDF5 vector coordinates");
        }
        validate_finite(matrix.row(0), matrix.rows() * matrix.cols());
    }
    return matrix;
}
#endif

bool whitespace(char character) {
    return std::isspace(static_cast<unsigned char>(character)) != 0;
}

Matrix read_text(std::ifstream& file) {
    std::optional<Matrix> matrix;
    std::vector<float> values;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(file, line)) {
        ++line_number;
        values.clear();
        const char* text = line.data();
        const char* end = text + line.size();
        while (text < end) {
            if (whitespace(*text)) {
                ++text;
                continue;
            }
            char* next = nullptr;
            const float value = std::strtof(text, &next);
            if (text == next || !std::isfinite(value) || (next < end && !whitespace(*next))) {
                throw std::runtime_error("invalid vector coordinate at line " + std::to_string(line_number));
            }
            values.push_back(value);
            text = next;
        }
        if (values.empty()) {
            continue;
        }
        if (!matrix) {
            matrix.emplace(0, values.size());
        } else if (values.size() != matrix->cols()) {
            throw std::runtime_error("inconsistent vector dimensions at line " + std::to_string(line_number));
        }
        matrix->append(values.data());
    }
    if (file.bad()) {
        throw std::runtime_error("cannot read text vector data");
    }
    if (!matrix) {
        throw std::runtime_error("text vector file is empty");
    }
    return std::move(*matrix);
}

} // namespace

Matrix read_vectors(const std::string& path, const std::string& dataset) {
    const auto suffix = path.find_last_of('.');
    std::string extension = suffix == std::string::npos ? "" : path.substr(suffix);
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    if (extension == ".h5" || extension == ".hdf5") {
#ifdef KNNBATCH_USE_HDF5
        return read_hdf5(path, dataset);
#else
        throw std::runtime_error("HDF5 input requires KNNBATCH_USE_HDF5 at build time");
#endif
    }
#ifndef KNNBATCH_USE_HDF5
    (void)dataset;
#endif
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open vector file: " + path);
    }
    if (extension == ".fbin") {
        return read_bin(file, Coordinates::floats);
    }
    if (extension == ".u8bin") {
        return read_bin(file, Coordinates::bytes);
    }
    if (extension == ".fvecs") {
        return read_vecs(file, Coordinates::floats);
    }
    if (extension == ".bvecs") {
        return read_vecs(file, Coordinates::bytes);
    }
    return read_text(file);
}

} // namespace knnbatch
