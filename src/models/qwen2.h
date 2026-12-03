#pragma once

#include "core/model_interface.h"

#include <memory>

namespace rookery {

std::unique_ptr<IModel> create_qwen2_cuda_model(const ModelLoadOpts & opts);

} // namespace rookery
