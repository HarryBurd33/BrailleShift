/* Exact two-head inference on 24 unsigned 16-bit counts in bit planes. */
#include "reader.h"
#ifndef BS_STATIC_MODEL
#include <stdlib.h>
#endif

struct bs_model {
    int64_t bias[2];
    int32_t low[3][2], high[3][2], table[3][256][2];
    uint64_t gain[4][3];  /* unresolved-head mask, block */
    uint8_t plan[17][48];
};

static int prepare(bs_model *m, const int64_t *heads, const uint8_t *plans) {
    /* Cross-normalized priority <= 2 * (2^23)^2 * 2^15 = 2^62. */
    const int64_t limit = INT64_C(1) << 23;
    uint64_t mass[2] = {0, 0};
    for (int h = 0; h < 2; ++h) {
        const int64_t *head = heads + 25 * h;
        m->bias[h] = head[0];
        for (int i = 0; i < 24; ++i) {
            int64_t w = head[i + 1];
            if (w < -limit || w > limit) return 0;
            mass[h] += (uint64_t)(w < 0 ? -w : w);
            if (mass[h] > (uint64_t)limit) return 0;
            if (w < 0) m->low[i / 8][h] += (int32_t)w;
            else m->high[i / 8][h] += (int32_t)w;
            for (int v = 0; v < 256; ++v)
                if (v & (1 << (i % 8))) m->table[i / 8][v][h] += (int32_t)w;
        }
        int64_t room = INT64_MAX - 65535 * (int64_t)mass[h];
        if (head[0] < -room || head[0] > room) return 0;
        if (!mass[h]) mass[h] = 1;
    }
    for (int b = 0; b < 3; ++b) {
        for (int h = 0; h < 2; ++h)
            m->gain[1 << h][b] = (uint64_t)(m->high[b][h] - m->low[b][h]) * mass[1 - h];
        m->gain[3][b] = m->gain[1][b] + m->gain[2][b];
    }
    for (int k = 0; k <= 16; ++k) {
        int count[3] = {0, 0, 0};
        for (int j = 0; j < 3 * k; ++j) {
            uint8_t b = plans[48 * k + j];
            if (b >= 3 || ++count[b] > k) return 0;
            m->plan[k][j] = b;
        }
    }
    return 1;
}

#ifdef BS_STATIC_MODEL
const bs_model *bs_load(const int64_t heads[50], const uint8_t plans[17 * 48]) {
    static bs_model model;
    model = (bs_model){0};
    return heads && plans && prepare(&model, heads, plans) ? &model : NULL;
}
#else
bs_model *bs_create(const int64_t heads[50], const uint8_t plans[17 * 48]) {
    bs_model *m = calloc(1, sizeof *m);
    if (!m || !heads || !plans || !prepare(m, heads, plans)) {
        free(m);
        return NULL;
    }
    return m;
}

void bs_free(bs_model *model) {
    free(model);
}
#endif

size_t bs_model_bytes(void) {
    return sizeof(bs_model);
}

static uint8_t result(size_t used, const int64_t score[2]) {
    return (uint8_t)((used << 2) | ((size_t)(score[1] > 0) << 1) | (score[0] > 0));
}

uint8_t bs_decode(const bs_model *m, const uint8_t *p, size_t length, int policy) {
    if (!m || !p || !length || policy < BS_FULL || policy > BS_ADAPTIVE) return 0;
    int k = p[0];
    if (k > 16 || length != (size_t)(1 + 3 * k)) return 0;

    int64_t lo[2] = {m->bias[0], m->bias[1]};
    if (policy == BS_FULL) {
        for (int b = 0; b < 3; ++b) {
            for (int j = 0; j < k; ++j) {
                const int32_t *v = m->table[b][p[1 + b * k + j]];
                int64_t place = INT64_C(1) << (k - 1 - j);
                for (int h = 0; h < 2; ++h) lo[h] += place * v[h];
            }
        }
        return result(length, lo);
    }

    int remaining[3] = {k, k, k};
    int64_t hi[2] = {m->bias[0], m->bias[1]};
    int64_t maximum = (INT64_C(1) << k) - 1;
    for (int b = 0; b < 3; ++b) {
        for (int h = 0; h < 2; ++h) {
            lo[h] += maximum * m->low[b][h];
            hi[h] += maximum * m->high[b][h];
        }
    }
    for (size_t used = 1; used <= length; ++used) {
        int mask = (lo[0] <= 0 && hi[0] > 0) | ((lo[1] <= 0 && hi[1] > 0) << 1);
        if (!mask) return result(used, lo);
        if (used == length) return 0;
        int b = -1;
        if (policy == BS_TRAINED) {
            b = m->plan[k][used - 1];
        } else {
            uint64_t best = 0;
            for (int i = 0; i < 3; ++i) {
                if (!remaining[i]) continue;
                uint64_t gain = m->gain[mask][i] << (remaining[i] - 1);
                if (b < 0 || gain > best) {  /* first maximum wins */
                    best = gain;
                    b = i;
                }
            }
        }
        if (b < 0 || b >= 3 || !remaining[b]) return 0;
        const int32_t *v = m->table[b][p[1 + b * k + k - remaining[b]]];
        int64_t place = INT64_C(1) << --remaining[b];
        /* Replace this plane's extremal contributions with its exact value. */
        for (int h = 0; h < 2; ++h) {
            lo[h] += place * (v[h] - m->low[b][h]);
            hi[h] += place * (v[h] - m->high[b][h]);
        }
    }
    return 0;
}
