#pragma once

// Maximum number of label keys the GPU backends can check per scan. The OpenCL and Metal
// kernel sources define the same value as MAX_LABEL_KEYS, and must be kept in sync.
static constexpr int UFSECP_GPU_MAX_LABEL_KEYS = 16;
