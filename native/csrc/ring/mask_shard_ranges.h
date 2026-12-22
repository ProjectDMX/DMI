// ring/mask_shard_ranges.h -- host declaration of the mask-shard range launcher
// (kernel in producer.cu; torch op ring::mask_shard_segment_ranges in
// ring_torch_op.cpp).  Kept out of producer.cuh so host-only builds of that
// header need no CUDA runtime header.

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace ring {

// Segment ranges of selected row shards of a [rows, cols] boolean mask, in the
// order of a column-major stable permutation (see producer.cu).
static constexpr uint32_t MAX_SHARD_SELECTION = 8;
struct ShardSelection {
    int64_t ids[MAX_SHARD_SELECTION];
    int32_t count;
};

void launch_mask_shard_segment_ranges(
    const bool* mask, int64_t rows, int64_t cols, int64_t shard_rows,
    const ShardSelection& selection, int64_t* starts, int64_t* ends,
    int64_t* counts, cudaStream_t stream = 0);

}  // namespace ring
