// Preloaded shim: cudaEventCreateWithFlags fails while armed, otherwise
// forwards to the CUDA runtime.  Built and preloaded by
// tests/test_record_step_gated_drain_gpu.py.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

typedef int (*event_create_fn)(void**, unsigned);
typedef int (*malloc_fn)(void**, size_t);

static int armed_failures = 0;
static int injected_failures = 0;

// The next `count` calls fail.
void dmi_test_fail_event_create(int count) { armed_failures = count; }

// Number of calls failed so far.
int dmi_test_failed_event_creates(void) { return injected_failures; }

int cudaEventCreateWithFlags(void** event, unsigned flags) {
    if (armed_failures > 0) {
        --armed_failures;
        ++injected_failures;
        if (event) *event = NULL;
        // A recoverable failure from the CUDA runtime itself, so the
        // calling thread's last error is set as by a real failed creation.
        static malloc_fn cuda_malloc = NULL;
        if (!cuda_malloc) cuda_malloc = (malloc_fn)dlsym(RTLD_NEXT, "cudaMalloc");
        void* unused = NULL;
        return cuda_malloc(&unused, SIZE_MAX / 2);
    }
    static event_create_fn real = NULL;
    if (!real) real = (event_create_fn)dlsym(RTLD_NEXT, "cudaEventCreateWithFlags");
    return real(event, flags);
}
