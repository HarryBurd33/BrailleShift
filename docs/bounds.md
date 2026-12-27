# What the byte counts prove

The reader receives three blocks of eight unsigned event counts and must exactly reproduce two fixed binary decisions. This is a **stored-record replay**. The source has already counted, inspected and packed every channel. This experiment does not reduce acquisition, stimulation, or recording cost.

## The contract

For each held-out group, fold the trained affine transform and decision threshold into two functions of raw counts. Round their coefficients and shifted intercepts to the nearest integer after multiplying by 65,536. Classify positive scores as 1 and zero or negative as 0. Require |bias| + 65,535 Σ|w| to fit signed 64-bit for each head. The reference policy uses Python integers for its priority computation. A fixed-width port must also check priority products for overflow.

A record starts with one byte k, the largest bit length among the 24 counts. A zero record has k = 0. The next three streams each contain k bytes. In each byte, bit i gives the next most significant bit of channel i of that block. Total size is 1 + 3k. Access is by logical byte offset. A valid source checks the record length. This assumes an intact packet and does not protect against corrupted but correctly sized data.

## Exact decisions from prefixes

Suppose the top bits of one count have been received, leaving r unknown bits. Padding the prefix with zeros yields a. Every valid count is in [a, a + 2ʳ − 1]. For each coefficient multiply both ends by the weight. Sum the smaller products plus bias for L and the larger products plus bias for U. Negative weights therefore use the opposite endpoint. The unseen completion has score in [L, U]. Consequently L > 0 proves class 1 and U ≤ 0 proves class 0. Stop only when both heads resolve. Reading another plane narrows the box, so a resolved head cannot change. At full depth the box is a point. This proves fidelity to the integer decisions on valid records, including ties. It does not guarantee correct labels or a faithful floating-point approximation.

The adaptive rule chooses the block with the largest reduction in total interval width for unresolved heads. For each head, divide that block’s absolute coefficient sum by the absolute coefficient sum of the head, then multiply by 2^(r−1). Sum over unresolved heads, treating a zero-mass head as zero. Ties go to the first block. This greedy rule has no general optimality guarantee.

## A stronger fixed baseline

A fixed schedule interleaves the three streams in a predetermined order. It may stop early with the same certificate. Optimize a separate schedule per observed training width, with a round-robin fallback for an unseen width. The model and ordering are then frozen for test records.

At state r = (r1, r2, r3), let N(r) be the number of training records still unresolved under these prefixes. Every path to r has revealed the same bits for any still-active record. Because intervals nest, all and only these records pay for the next plane. Let C(0,0,0) = 0. Then

```
C(r) = N(r) + min C(r − e_b)  over blocks b with r_b > 0
```

Every path begins with one available b. By induction on the number of remaining planes, this recurrence finds the exact minimum **training** byte sum for a common fixed order at each width. A 5-bit width admits 15! / (5!)³ = 756,756 interleavings but needs only 216 states. Neither this optimum nor the test-time greedy result establishes the best online policy. One unseen six-bit record used the fallback.

## A finite lower bound

With a stored record in hand, enumerate every triple of prefix depths from 0 through k. Charge the header and the three depths. Find the cheapest triple that resolves both heads under the same interval rule. Every admissible reader must stop at one such triple, so the sum of per-record minima lower-bounds any online policy. The minimizer sees the whole record and may be unrealizable online.

| Policy | Total logical bytes | Mean per record |
|---|---:|---:|
| Packed full read | 12,659 | 16.004 |
| Round robin with stopping | 11,670 | 14.753 |
| Fixed order optimized on training data | 11,606 | 14.673 |
| Adaptive order with stopping | 11,588 | 14.650 |
| Record-wise hindsight bound | 11,406 | 14.420 |

The independent verifier visits 790 × 216 + 343 = **170,983** held-out record states. Adaptive reading reaches the bound on 620 records, costs one extra byte on 160 and two extra on 11. This accounts for the entire 182-byte gap. The largest possible saving relative to the packed full read within this contract is 1,253 / 12,659 = 9.90%. No change to read order alone can reach 10% on these rows under these rules. Another representation, different metadata, another certificate or a different model changes the problem.

Adaptive beats the trained fixed order on 40 rows, ties on 730 and loses on 21. The aggregate difference is **18 bytes**, only 0.023 bytes per record. A realistic overhead could erase it. The 95th percentile adaptive read is 16 bytes. All 791 decisions matched full integer evaluation, with zero observed quantization changes, and 571 records had at least one wrong label. Here rows are the denominator, whereas scientific accuracy gives letters equal weight.

## Measured CPU cost

The [C11 reader](../native/README.md) compares identical packed inputs, shared lookup tables and three read policies. Every decision and byte count matched Python on all 791 records. In the [saved Apple M3 run](../native/example.json), the median within-round ratio of adaptive to trained-order time was 3.85. The extra decisions cost more CPU time than the 18 saved logical reads returned in this warm, in-memory benchmark. Real transport delays and energy remain unmeasured.

## Verify or extend

Run `python verification/independent_replay.py --result results/results.json` after fetching and analyzing the data. This script fits the coefficients again by augmented least squares, computes both extremal vertices explicitly, constructs the schedule by a forward recurrence, and uses rational priorities. It imports no benchmark code. Synthetic tests independently enumerate all schedules through two bits.

For a hardware extension, start with a weight-blind source and count header, requests, responses, framing and padding. Compare the same exact decisions with a contiguous full read, a trained fixed order, and an adaptive order. Also time a fixed, dense local dot product. If the source can run both heads, sending just the decisions changes the comparison. Benchmark wall-clock latency, memory and energy on a named device before making any real efficiency claim.
