// Streaming-safe memset/memcpy/memmove: clang calls these from streaming functions, and
// darwin's compiler-rt does not ship them (llvm/llvm-project#80009).

#include "sme_gemm_api.h"

#include <arm_sme.h>
#include <stddef.h>
#include <string.h>

__attribute__((used, visibility("default"))) void *
__arm_sc_memset(void *dest, int ch, size_t count) __arm_streaming_compatible {
    return memset(dest, ch, count);
}

__attribute__((used, visibility("default"))) void *
__arm_sc_memcpy(void *dest, const void *src, size_t count) __arm_streaming_compatible {
    return memcpy(dest, src, count);
}

__attribute__((used, visibility("default"))) void *
__arm_sc_memmove(void *dest, const void *src, size_t count) __arm_streaming_compatible {
    return memmove(dest, src, count);
}
