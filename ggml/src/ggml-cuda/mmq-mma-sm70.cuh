#pragma once

#include "common-context.cuh"

bool ggml_cuda_should_use_mmq_mma_sm70(
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * dst,
    int cc);

void ggml_cuda_mul_mat_q_mma_sm70(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst);
