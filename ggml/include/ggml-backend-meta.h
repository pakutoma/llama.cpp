#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_API struct ggml_tensor * ggml_backend_meta_get_simple_tensor_for_dev(const struct ggml_tensor * tensor, ggml_backend_dev_t dev);

#ifdef __cplusplus
}
#endif
