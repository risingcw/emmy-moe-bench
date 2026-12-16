#ifndef EMMY_BENCH_PAGER_H
#define EMMY_BENCH_PAGER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { MAX_EXPERTS = 256 };
struct counts {
    uint64_t resident, slot_hits, copies, direct;
};

/* picks is step-major, with k distinct physical positions per step.
   Returns 0 on success, -1 on a shape error, -2 on an invalid step. */
int replay_pages(const uint16_t *picks, size_t steps, unsigned n, unsigned k,
                 unsigned budget, struct counts *out);

#ifdef __cplusplus
}
#endif
#endif
