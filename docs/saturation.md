# When does a frozen half-adder have to fail?

This is a **dimensionless mathematical example**. Its assumptions are much stronger than anything established by the public recordings. The example is useful as a test fixture because both success and failure can be derived.

## A link to circuit and biochemical models

Let m be the exact sum of two input bits. An illustrative leak model τ dv/dt = −v + m and a balance dc/dt = m − αc have steady states v = m and c = m/α when the input is constant and α, τ are positive. A saturating response y = c/(1+c) then gives y = m/(α+m). These are normalized variables. The circuit motivates memory and the balance motivates saturation. Neither time constants nor chemical clearance rates are observable in the released event totals.

This example gives the decoder a clean count m and a second, curved feature y. A conventional nonlinear program could already compute the answer from m. The question is whether a **fixed affine threshold** can recover it across a family of curves.

## First fixed readout

Take the sum bit to be 1 iff −2m + 6y − 1/2 > 0 and carry to be 1 iff m > 3/2. For m = 0 the sum score is always negative. For m = 1 the score must be positive, requiring α < 7/5. For m = 2 the score must be nonpositive, requiring α ≥ 2/3. This particular readout therefore gets every input right exactly on **[2/3, 7/5)**.

## A sharp robustness bound for every affine readout

Suppose α can be anywhere in the closed interval [L, U], with 0 < L ≤ U. The readout observes exact m and z = y + e, where the additive error in the curved feature can have either sign, |e| ≤ ε, with no clipping. One fixed readout must work for all admitted inputs, rates and errors. Write

```
a = 1 / (L + 2)
b = (1 / (U + 1) − a) / 2
```

**Claim.** A frozen affine sum decision exists if and only if ε < b. The carry decision still uses m alone. For positive b the number b is a supremum. It is excluded for a closed error interval.

**Construction.** Use sum = 1 iff z − a·m − b > 0. At m = 0 and m = 2 the largest possible score is ε − b. At m = 1 the smallest is b − ε. Both signs are correct whenever ε < b.

**Why no affine decision can do better.** If U ≥ L + 1, consider the noiseless negative examples (0, 0) and (2, 2/(L+2)). Their midpoint is the valid positive example (1, 1/(L+2)) at α = L+1. If U < L + 1 and ε ≥ b, choose error +b for both negative examples at α = L and −b for the positive at α = U. The two negatives now have midpoint (1, a+b), exactly the positive point. An affine score at a midpoint is the average of the endpoint scores. Two nonpositive scores cannot average to a strictly positive one. This proves necessity including the tie.

For **L = 0.6, U = 1.4**, the slope is 5/13 and b = 5/312 ≈ 0.016026. The original readout fails at the ends of this range. The derived one covers it with any uniform error bound strictly below 5/312. A richer readout, an imperfect m, clipped noise or different underlying dynamics changes the problem.

Run `python extensions/saturation.py` for exact rational examples. See `tests/test_saturation.py` for endpoint checks.
