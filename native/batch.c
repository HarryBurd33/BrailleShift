/* Separate translation unit so each pass must call the actual reader. */
#include "reader.h"

typedef struct {
    const bs_model *model;
    const uint8_t *packet;
    size_t length;
} trial;

uint64_t bs_batch(const trial *rows, size_t n, int policy, size_t passes, uint8_t *out) {
    uint64_t total = 0;
    for (size_t r = 0; r < passes; ++r) {
        uint64_t checksum = 0;
        for (size_t i = 0; i < n; ++i) {
            out[i] = bs_decode(rows[i].model, rows[i].packet, rows[i].length, policy);
            checksum = 257 * checksum + out[i];  /* unsigned wrap is intentional */
        }
        total += checksum;
    }
    return total;
}
