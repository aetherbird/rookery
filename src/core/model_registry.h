#pragma once

#include "core/model_interface.h"

#include <memory>
#include <string>
#include <vector>

namespace rookery {

// Instantiates and loads the appropriate CUDA or CPU/NPU IModel implementation for `opts.arch`.
// Throws std::runtime_error if the architecture is unsupported on the selected backend.
std::unique_ptr<IModel> create_model(const ModelLoadOpts & opts);

// Lists architecture keys supported in the current build (for diagnostics & unit tests).
std::vector<std::string> supported_architectures(bool cpu_only = false);

} // namespace rookery
