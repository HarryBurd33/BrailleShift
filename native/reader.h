#ifndef BRAILLESHIFT_READER_H
#define BRAILLESHIFT_READER_H

#include <stddef.h>
#include <stdint.h>

typedef struct bs_model bs_model;
enum { BS_FULL, BS_TRAINED, BS_ADAPTIVE };

/* Two heads of [bias, 24 weights]. For each width k = 0..16 supply
 * 3k block indices in a 48-byte slot (use 012012... for unseen k).
 * Returns NULL for invalid coefficients, plans or failed allocation. */
#ifdef BS_STATIC_MODEL
/* One shared instance, overwritten on every load. Single-threaded use only. */
const bs_model *bs_load(const int64_t heads[50], const uint8_t plans[17 * 48]);
#else
bs_model *bs_create(const int64_t heads[50], const uint8_t plans[17 * 48]);
void bs_free(bs_model *model);
#endif
/* Size of one model including its table and plans, excluding allocator overhead. */
size_t bs_model_bytes(void);

/* Returns (logical bytes << 2) | (AND << 1) | XOR, or 0 on error. */
uint8_t bs_decode(const bs_model *model, const uint8_t *packet, size_t length, int policy);

#endif
