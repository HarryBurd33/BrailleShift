/* Host smoke test of the board entry point. No timing or meter emulation. */
#include "embedded.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

static int active;
static unsigned windows;

static void mark(int high) {
    if (active == high) exit(1);
    active = high;
    if (active) ++windows;
}

int main(void) {
    bs_totals totals;
    if (!bs_replay(3, 2, mark, &totals) || active) return 1;
    printf("%" PRIu32 " %" PRIu32 " %" PRIu32 " %" PRIu32 " %u\n",
           totals.records, totals.bytes[0], totals.bytes[1], totals.bytes[2], windows);
    return 0;
}
