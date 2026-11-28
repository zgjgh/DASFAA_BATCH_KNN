#pragma once

#include "matrix.hpp"

#include <string>

namespace knnbatch {

Matrix read_vectors(const std::string& path, const std::string& dataset = {});

} // namespace knnbatch
