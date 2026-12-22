// CPU-only stand-in for <c10/cuda/CUDAGuard.h>, enough for
// ring/ring_torch_op.cpp: the device guard its engine-independent ops take
// and the current-device query (which the real header brings in).
// Placed ahead of the Torch include directories, it shadows the real header,
// so the ops compile against CPU-only Torch without the CUDA toolkit.  It
// never switches a device.
#pragma once
#include <c10/core/Device.h>

namespace c10::cuda {

inline c10::DeviceIndex current_device() { return 0; }

struct CUDAGuard {
    explicit CUDAGuard(c10::Device) {}
    CUDAGuard(const CUDAGuard&) = delete;
    CUDAGuard& operator=(const CUDAGuard&) = delete;
};

}  // namespace c10::cuda
