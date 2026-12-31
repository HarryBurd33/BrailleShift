#ifndef BRAILLESHIFT_EMBEDDED_H
#define BRAILLESHIFT_EMBEDDED_H

#include "reader.h"

typedef struct {
    uint32_t records;
    uint32_t bytes[3]; /* BS_FULL, BS_TRAINED, BS_ADAPTIVE, one pass each */
} bs_totals;

/* Return 1 only after all checks pass. Discard the entire trace on 0.
 * Start with the marker low. mark(1) and mark(0) bracket one batch. */
int bs_replay(unsigned rounds, unsigned passes, void (*mark)(int), bs_totals *out);

#endif
