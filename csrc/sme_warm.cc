// A short streaming burst that keeps the cluster's SME unit awake (src/warm.rs). Vector
// FMLAs only: a ZA burst slows a call in flight.
#include "sme_gemm_api.h"

#include <arm_sme.h>

__arm_locally_streaming float sme_warm_tick(void) {
    svbool_t pg = svptrue_b32();
    svfloat32_t h = svdup_n_f32(0.5f), a = svdup_n_f32(1.0f), b = a, c = a, d = a;
    for (int i = 0; i < 8; i++) {
        a = svmla_f32_x(pg, a, a, h);
        b = svmla_f32_x(pg, b, b, h);
        c = svmla_f32_x(pg, c, c, h);
        d = svmla_f32_x(pg, d, d, h);
    }
    return svaddv_f32(pg, svadd_f32_x(pg, svadd_f32_x(pg, a, b), svadd_f32_x(pg, c, d)));
}
