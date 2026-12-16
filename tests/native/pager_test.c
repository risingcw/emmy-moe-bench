#include "pager.h"
#include <stdio.h>

/* Keep checks enabled in Release builds, including those compiled with NDEBUG. */
#define CHECK(test) do { if (!(test)) { \
    fprintf(stderr, "line %d failed: %s\n", __LINE__, #test); return 1; \
} } while (0)

int main(void) {
    const uint16_t route[] = {0, 1, 0, 2, 2, 0};
    const uint16_t duplicate[] = {0, 1, 2, 2};
    const uint16_t invalid[] = {1, 4};
    struct counts out = {0};

    CHECK(replay_pages(route, 3, 4, 2, 2, &out) == 0);
    CHECK(out.slot_hits == 3 && out.copies == 3);
    CHECK(replay_pages(route, 3, 4, 2, 1, &out) == 0);
    CHECK(out.direct == 3 && out.copies == 1 && out.slot_hits == 2);
    CHECK(replay_pages(route, 3, 4, 2, 4, &out) == 0);
    CHECK(out.resident == 6 && out.slot_hits + out.direct + out.copies == 0);

    CHECK(replay_pages(duplicate, 2, 4, 2, 1, &out) == -2);
    CHECK(replay_pages(invalid, 1, 4, 2, 2, &out) == -2);
    CHECK(replay_pages(route, SIZE_MAX, 4, 2, 1, &out) == -1);
    CHECK(replay_pages(NULL, 1, 4, 2, 1, &out) == -1);
    CHECK(replay_pages(route, 1, 4, 2, 0, &out) == -1);
    CHECK(replay_pages(route, 1, 4, 2, 1, NULL) == -1);
    /* Failed calls leave the caller's previous success intact. */
    CHECK(out.resident == 6);
    return 0;
}
