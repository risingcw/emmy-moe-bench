#include "pager.h"

int replay_pages(const uint16_t *picks, size_t steps, unsigned n, unsigned k,
                 unsigned budget, struct counts *out) {
    if (!out || !picks || !steps || !k || k > n || n > MAX_EXPERTS ||
        !budget || budget > n || steps > SIZE_MAX / k)
        return -1;
    const unsigned slots = budget == n ? 0 : (k < budget ? k : budget);
    const unsigned fixed = budget - slots;
    unsigned page[MAX_EXPERTS];
    size_t age[MAX_EXPERTS] = {0};
    struct counts result = {0};
    for (unsigned s = 0; s < slots; ++s)
        page[s] = n;

    for (size_t t = 0; t < steps; ++t) {
        unsigned char pending[MAX_EXPERTS] = {0};
        unsigned char protected_slot[MAX_EXPERTS] = {0};
        for (unsigned i = 0; i < k; ++i) {
            const unsigned e = picks[t * k + i];
            if (e >= n || pending[e])
                return -2;
            pending[e] = 1;
            result.resident += e < fixed;
        }
        /* Protect the entire step before replacing anything. */
        for (unsigned s = 0; s < slots; ++s) {
            if (page[s] != n && pending[page[s]]) {
                ++result.slot_hits;
                pending[page[s]] = 0;
                protected_slot[s] = 1;
                age[s] = t + 1;
            }
        }
        for (unsigned e = fixed; e < n; ++e) {
            if (!pending[e])
                continue;
            unsigned victim = slots;
            for (unsigned s = 0; s < slots; ++s)
                if (!protected_slot[s] && (victim == slots || age[s] < age[victim]))
                    victim = s;
            if (victim == slots) {
                ++result.direct;
                continue;
            }
            ++result.copies;
            page[victim] = e;
            age[victim] = t + 1;
            protected_slot[victim] = 1;
        }
    }
    *out = result;
    return 0;
}
