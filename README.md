# Twin Monographs 6A & 6B: Standalone Verification Suites

Standalone, zero-dependency Python 3 verification suites reproducing every exact finite-field witness, counterexample, rational soundness certificate, and table in the twin monographs by **Jonas Hertner** (ORCID: `0009-0009-4575-8521`):

- **Monograph 6A:** *The Binary Chasm and the Twisted Bundle: Small-Characteristic Reed-Solomon Obstructions, Derivative-Free Cartier-X^2 Bezout Decoding, Vector-Bundle AG Codes, Full-Capacity Tensor Proximity, and k-Free Differential Elimination* (IACR ePrint `xxxx/114780`, pending).
- **Monograph 6B:** *Capacity Without Constants: Function-Field Cramer-Pruning Proximity Gaps, End-to-End 128-Bit Folded WHIR and STIR, the Kernel-Separation Leaf Wall, and Live Apple-Silicon Proving* (IACR ePrint `xxxx/114781`, pending).

Interactive portal: https://brave.new/proximity

## Quick Verification

Requires Python 3.9+ (standard library only, zero external packages). Run both verification suites with strict warnings-as-errors:

```bash
python3 -W error verify_monograph6a.py
python3 -W error verify_monograph6b.py
```

Both scripts exit `0` if and only if every assertion passes (`16/16` checks for Monograph 6A, `9/9` check groups for Monograph 6B, `0` warnings).

## Suite Coverage

### `verify_monograph6a.py` (`16/16` Checks)

Verifies all constructive finite-field theorems, counterexamples, and exact algebraic computations in Monograph 6A, including small-characteristic Reed-Solomon obstructions, derivative-free Cartier-`X^2` Bezout decoding, vector-bundle algebraic-geometry codes, full-capacity tensor proximity, and `k`-free differential elimination.

### `verify_monograph6b.py` (`9/9` Check Groups)

1. **Part I, Lemma 2.2:** Exact `PruneThreshold` Bellman slack (`d = 1` and `d > 1`), naive drop-weighting refutation, and exhaustive Folded Reed-Solomon (`r = 2`) audit.
2. **Part I, Theorem 2.4 & Corollary 2.5:** Live `F_q[Z]` Bareiss/Cramer FRS certification (`F_61`, `F_127`, `GF(2^8)`, live `H = 0` over `F_257` at `delta = 0.50`, forced `r = 1` dual curves, specialized rank-jump absorption, and adversarial overlapping-support 2D affine lift over `F_31^2`).
3. **Part I, Theorem 3.1:** Live `Mult / F_127` Hasse-jet Siegel + Bareiss Cramer certification, elliptic finite-ramification pole audit (`E: y^2 = x^3 - x / F_101`), repaired `MultAG` ledger, and Hermitian differential obstruction.
4. **Part I, Exact-Fraction Laptop-Field Tables 2, 3, and 4:** All `14/14` `min-s` rows vs `[GG26]`, `H = H_min >= 0` single-round table, and exact combined `<= 2^-128` multi-round Folded FRI.
5. **Part II, Lemma 4.2, Theorem 4.3, and Theorem 4.4:** Exact big-integer `math.comb` monomial closing (`8/8` rows), live Vandermonde `ell = 1, 2, 3`, `b_0` clamp check, and repaired Graham-Sloane mod-`M` barrier.
6. **Part II, Theorem 5.1:** Exact Jacobian codimension over `F_1000003` for `d = 2` (`5/5` factor-of-2 jumps) and `d >= 3` Pullback RNC counterexamples (`8/8`).
7. **Part III, Theorem 6.6 & Repaired Lemma 6.2:** Live `F_257` accidental cancellation & disjoint-support counterexample, live CP-CF-WHIR (`F_257`), Char-2 ICF-WHIR + `k_0 = 2` block-split degree-2 sumcheck (`GF(2^16)`), and live CF-STIR degree-overflow check.
8. **Part III, Theorems 7.1 & 7.3:** Exact-`Fraction` `128.00`-bit frontier across `K in {2^20, 2^24, 2^28}`, `[LXYZ26]` GS/Siegel integer checks, `[BCIKS20]` comparison, `BF64.Ext2` ceiling, and the Kernel-Separation Leaf Wall.
9. **Part IV:** Exact-`Fraction` re-audit of all `24/24` live `cramer_whir` configurations plus `4/4` `pq-court-verify` 192-bit Solinas `H = 0` profiles (`129.55b` combined).

## Interactive Portals and Companion Repositories

- **Interactive Proximity & QROM Portal:** https://brave.new/proximity
- **Post-Quantum TLS Field Guide:** https://brave.new/pqc-guide
- **Lean 4.36 QROM & Cramer-WHIR Formal Certificates:** https://github.com/jonashertner/soundcalc-qrom-lean
- **CI Soundness Gate & 12-zkVM Playbook:** https://github.com/jonashertner/soundness-gate
- **C11/NEON/Metal-4 Prover & 17 KiB WASM Verifier:** https://github.com/jonashertner/cramer-whir
- **OpenSSL 4.1 TLS PQC Auditor CLI:** https://github.com/jonashertner/pqc-check

## License

Released under the [MIT License](LICENSE).
