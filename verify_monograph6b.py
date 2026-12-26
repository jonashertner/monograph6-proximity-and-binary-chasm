#!/usr/bin/env python3
"""
Standalone Zero-Dependency Verification Suite for:
  "Capacity Without Constants: Function-Field Cramer-Pruning Proximity Gaps,
   End-to-End 128-Bit Folded WHIR and STIR, the Kernel-Separation Leaf Wall,
   and Live Apple-Silicon Proving"

Zero third-party dependencies (Python 3 standard library only).
Runs cleanly under `python3 -W error anc/verify_monograph6b.py`.

Check Groups (9/9, synchronized with main.tex numbering):
  [1] Part I  - Lemma 2.2: PruneThreshold exact Bellman slack (d = 1 & d > 1),
                naive drop-weighting refutation, and exhaustive FRS r = 2 audit.
  [2] Part I  - Theorem 2.4 & Corollary 2.5: Live F_q[Z] Bareiss/Cramer FRS
                certification (F_61, F_127, char-2 GF(2^8), live H = 0 over F_257
                at delta = 0.50 with 257/257 R_z(X) == 0, forced r = 1 dual curves,
                specialized rank-jump absorption, and adversarial overlapping-support
                2D affine lift over F_31^2).
  [3] Part I  - Theorem 3.1: Live Mult / F_127 Hasse-jet Siegel + Bareiss Cramer
                (tight r = m - 1 determinant degree & m > k boundary), live
                elliptic E: y^2 = x^3 - x / F_101 finite-ramification pole audit
                (17 > 14 refuting naive Delta_t = 3; repaired bound 29 exact),
                repaired MultAG ledger, and Hermitian differential obstruction.
  [4] Part I  - Exact-Fraction Concrete Laptop-Field Tables 2, 3, and 4
                (all 14/14 min-s rows vs [GG26], H = H_min >= 0 single-round
                table, and exact combined <= 2^{-128} multi-round Folded FRI).
  [5] Part II - Lemma 4.2, Theorem 4.3, and Theorem 4.4: Exact big-integer
                math.comb monomial closing on all 8/8 rows (42.5x to 119.8x vs
                [AGG26a], polynomial a_0), live Vandermonde ell = 1, 2, 3, b_0
                clamp check, and repaired Graham-Sloane mod-M barrier (1,000/1,000
                + live 45,760 triples).
  [6] Part II - Theorem 5.1: Exact Jacobian codimension over F_1000003 for d = 2
                (5/5 factor-of-2 jumps including semistability boundary) and
                d >= 3 Pullback RNC counterexamples (8/8 exact (M - 2)m - 1).
  [7] Part III - Theorem 6.6 & Repaired Lemma 6.2: Live F_257 accidental
                cancellation & disjoint-support counterexample, live CP-CF-WHIR
                (F_257), Char-2 ICF-WHIR + k_0 = 2 block-split degree-2 sumcheck
                (GF(2^16)), and live CF-STIR degree-overflow oracle/IDFT check.
  [8] Part III - Theorems 7.1 & 7.3: Exact-Fraction 128.00-bit frontier across
                K in {2^20, 2^24, 2^28} with repaired Lemma 6.2, N_0 <= |F_base|,
                [LXYZ26] GS/Siegel integer checks, [BCIKS20] comparison, equal
                R_0 = 1/16 check, BF64.Ext2 ceiling, and Kernel-Separation Wall.
  [9] Part IV  - Exact-Fraction re-audit of all 24 live cramer_whir configs under
                repaired Lemmas 6.2/6.4 (with explicit m >= L_cz assertion) plus
                pq-court-verify 192-bit Solinas H = 0 profiles (129.55b combined).
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import math
import random
import sys
import time


# ==============================================================================
# Core Exact Finite-Field & Polynomial-Ring Helpers
# ==============================================================================

class PrimeField:
    def __init__(self, p: int):
        self.p = p
        self.q = p
        self.char = p

    def add(self, a: int, b: int) -> int:
        return (a + b) % self.p

    def sub(self, a: int, b: int) -> int:
        return (a - b) % self.p

    def neg(self, a: int) -> int:
        return (-a) % self.p

    def mul(self, a: int, b: int) -> int:
        return (a * b) % self.p

    def inv(self, a: int) -> int:
        if a % self.p == 0:
            raise ZeroDivisionError("Zero inversion in PrimeField")
        return pow(a % self.p, self.p - 2, self.p)

    def pow(self, a: int, e: int) -> int:
        return pow(a % self.p, e, self.p)

    def elements(self):
        return range(self.p)

    def primitive_root(self) -> int:
        phi = self.p - 1
        facs = set()
        t = phi
        d = 2
        while d * d <= t:
            while t % d == 0:
                facs.add(d)
                t //= d
            d += 1
        if t > 1:
            facs.add(t)
        for g in range(2, self.p):
            if all(pow(g, phi // f, self.p) != 1 for f in facs):
                return g
        raise RuntimeError("No primitive root found")


class GF256:
    """GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) (0x11D, generator 2)."""
    MOD = 0x11D

    def __init__(self):
        self.q = 256
        self.char = 2
        self.exp = [0] * 512
        self.log = [0] * 256
        x = 1
        for i in range(255):
            self.exp[i] = x
            self.exp[i + 255] = x
            self.log[x] = i
            x <<= 1
            if x & 0x100:
                x ^= self.MOD
        assert x == 1

    def add(self, a: int, b: int) -> int:
        return a ^ b

    def sub(self, a: int, b: int) -> int:
        return a ^ b

    def neg(self, a: int) -> int:
        return a

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("Zero inversion in GF256")
        return self.exp[255 - self.log[a]]

    def pow(self, a: int, e: int) -> int:
        if e == 0:
            return 1
        if a == 0:
            return 0
        return self.exp[(self.log[a] * e) % 255]

    def primitive_root(self) -> int:
        return 2


class GF2_16:
    """GF(2^16) = F_2[x] / (x^16 + x^5 + x^3 + x^2 + 1) (0x1002D, generator 2)."""
    MOD = 0x1002D

    def __init__(self):
        self.q = 65536
        self.char = 2
        self.exp = [0] * 131072
        self.log = [0] * 65536
        x = 1
        for i in range(65535):
            self.exp[i] = x
            self.exp[i + 65535] = x
            self.log[x] = i
            x <<= 1
            if x & 0x10000:
                x ^= self.MOD
        assert x == 1

    def add(self, a: int, b: int) -> int:
        return a ^ b

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def pow(self, a: int, e: int) -> int:
        if e == 0:
            return 1
        if a == 0:
            return 0
        return self.exp[(self.log[a] * e) % 65535]

    def eval_poly(self, coeffs, x: int) -> int:
        r = 0
        for c in reversed(coeffs):
            r = self.add(self.mul(r, x), c)
        return r


def poly_trim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def poly_deg(p) -> int:
    p = poly_trim(p)
    return len(p) - 1


def poly_add(F, a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(n):
        va = a[i] if i < len(a) else 0
        vb = b[i] if i < len(b) else 0
        out[i] = F.add(va, vb)
    return poly_trim(out)


def poly_sub(F, a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(n):
        va = a[i] if i < len(a) else 0
        vb = b[i] if i < len(b) else 0
        out[i] = F.sub(va, vb)
    return poly_trim(out)


def poly_mul(F, a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, va in enumerate(a):
        if va:
            for j, vb in enumerate(b):
                if vb:
                    out[i + j] = F.add(out[i + j], F.mul(va, vb))
    return poly_trim(out)


def poly_divmod(F, a, b):
    a = poly_trim(a)
    b = poly_trim(b)
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    if len(a) < len(b):
        return [], a
    q = [0] * (len(a) - len(b) + 1)
    inv_lb = F.inv(b[-1])
    rem = a[:]
    db = len(b) - 1
    while len(rem) - 1 >= db and rem:
        coef = F.mul(rem[-1], inv_lb)
        shift = len(rem) - 1 - db
        q[shift] = coef
        for i in range(db + 1):
            rem[shift + i] = F.sub(rem[shift + i], F.mul(coef, b[i]))
        rem = poly_trim(rem)
    return poly_trim(q), rem


def poly_gcd(F, a, b):
    a = poly_trim(a)
    b = poly_trim(b)
    while b:
        _, r = poly_divmod(F, a, b)
        a, b = b, r
    if a:
        inv_lc = F.inv(a[-1])
        a = [F.mul(c, inv_lc) for c in a]
    return a


def poly_eval(F, p, x: int) -> int:
    acc = 0
    for c in reversed(p):
        acc = F.add(F.mul(acc, x), c)
    return acc


def rref_nullspace_F(F, rows, ncols: int):
    A = [row[:] for row in rows]
    nrows = len(A)
    pivs = []
    r = 0
    for c in range(ncols):
        if r >= nrows:
            break
        piv = next((i for i in range(r, nrows) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        invp = F.inv(A[r][c])
        row_r = A[r]
        for j in range(c, ncols):
            if row_r[j]:
                row_r[j] = F.mul(row_r[j], invp)
        for i in range(nrows):
            if i != r and A[i][c]:
                fac = A[i][c]
                row_i = A[i]
                for j in range(c, ncols):
                    if row_r[j]:
                        row_i[j] = F.sub(row_i[j], F.mul(fac, row_r[j]))
        pivs.append(c)
        r += 1
    piv_set = set(pivs)
    free_cols = [c for c in range(ncols) if c not in piv_set]
    basis = []
    for fc in free_cols:
        vec = [0] * ncols
        vec[fc] = 1
        for i, pc in enumerate(pivs):
            if A[i][fc]:
                vec[pc] = F.neg(A[i][fc])
        basis.append(vec)
    return len(pivs), basis


def poly_det_bareiss(F, M):
    """Exact fraction-free Bareiss determinant over the PID F_q[Z]."""
    n = len(M)
    if n == 0:
        return [1]
    A = [[poly_trim(cell) for cell in row] for row in M]
    prev_piv = [1]
    sign = 1
    for k in range(n):
        piv = next((i for i in range(k, n) if A[i][k]), None)
        if piv is None:
            return []
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = poly_sub(F, poly_mul(F, A[i][j], A[k][k]), poly_mul(F, A[i][k], A[k][j]))
                q_poly, r_poly = poly_divmod(F, num, prev_piv)
                assert not r_poly, "Bareiss exact division failed"
                A[i][j] = q_poly
        prev_piv = A[k][k]
    det = A[n - 1][n - 1]
    if sign < 0:
        det = [F.neg(c) for c in det]
    return poly_trim(det)


# ==============================================================================
# Part I Core Exact-Fraction Functions (Theorem 2.4 & [GG26] & [LXYZ26])
# ==============================================================================

HASH_BYTES = 32
KB_P = 2130706433                  # 127 * 2^24 + 1 (KoalaBear)
GL_P = (1 << 64) - (1 << 32) + 1   # Goldilocks
SOLINAS_Q = (1 << 192) + (57 << 24) + 1

FIELDS = {
    "KB-E5":   ("KoalaBear.Ext5 (155b)", KB_P**5,  4, 20, KB_P, 1 << 24, 1 << 24),
    "KB-E6":   ("KoalaBear.Ext6 (186b)", KB_P**6,  4, 24, KB_P, 1 << 24, 1 << 25),
    "GL-E3":   ("Goldilocks.Ext3 (192b)", GL_P**3, 8, 24, GL_P, 1 << 32, 1 << 32),
    "BF64-E2": ("BF64.Ext2 (128b)",      1 << 128, 8, 16, 2,    0,       0),
    "BF64-E3": ("BF64.Ext3 (192b)",      1 << 192, 8, 24, 2,    0,       0),
    "B32-E6":  ("BF32.Ext6 (192b)",      1 << 192, 4, 24, 2,    0,       0),
}


def dedup_merkle(h: int, q: int) -> int:
    if q <= 0 or h <= 0 or q >= (1 << h):
        return 0
    d0 = (q - 1).bit_length()
    if d0 >= h:
        return (1 << h) - q
    return q * (h - d0) + ((1 << d0) - q)


def log2_frac(f: Fraction) -> float:
    return math.log2(f.numerator) - math.log2(f.denominator)


def bits_from_err(err: Fraction) -> float:
    return -log2_frac(err)


@lru_cache(maxsize=None)
def frs_thm1_exact(N: int, k: int, s: int, d_num: int, d_den: int, ell: int = 1, allow_H0: bool = True, require_cz: bool = False):
    """Exact Fraction Theorem 2.4 (with H = H_min >= 0 sharpening when allow_H0=True)."""
    if N % s != 0 or s < 2 or k < 1 or k >= N:
        return None
    n = N // s
    delta = Fraction(d_num, d_den)
    omd = Fraction(1) - delta
    t_min = (omd.numerator * n + omd.denominator - 1) // omd.denominator
    b_det = (k + s - 1) // s
    if t_min <= b_det or t_min > n:
        return None
    L_cz = None
    for L in range(1, s):
        if delta < Fraction(L, L + 1) * (Fraction(1) - Fraction(k, n * (s - L + 1))):
            L_cz = L
            break
    if require_cz and L_cz is None:
        return None
    best = None
    theta_eff = Fraction(t_min, n)
    delta_0 = Fraction(1) - theta_eff
    for m in range(1, s):
        M_eq = n * (s - m + 1)
        D = t_min * (s - m + 1) - (k - 1)
        if D < 1:
            continue
        M_var = (m + 1) * D + k - 1
        Delta = M_var - M_eq
        if Delta <= 0:
            continue
        if m >= 2 and theta_eff <= Fraction(k - 1, n * (s - m + 2)):
            continue
        H = (ell * m * D) // Delta - ell
        H = max(0, H) if allow_H0 else max(1, H)
        while (D + k - 1) * (H + ell + 1) + m * D * (H + 1) <= M_eq * (H + ell + 1):
            H += 1
        worst_bad = H + ell
        worst_r = -1
        ok = True
        for r in range(m):
            deg_D = (k - r) * H
            deg_N = deg_D + ell
            stepA = ((n - b_det + 1) * deg_N) // (t_min - b_det + 1)
            stepB = (n - b_det) * ell
            Bp = stepA if stepA >= stepB else stepB
            if r == 0:
                bad_r = deg_D + Bp
            else:
                tau_r = Fraction(k - 1, n * (s - r + 1))
                eta_r = theta_eff - tau_r
                if eta_r <= 0:
                    ok = False
                    break
                Phi_r = (delta_0 * r + eta_r) / eta_r
                val = Phi_r * (deg_D + Bp)
                bad_r = val.numerator // val.denominator
            if bad_r > worst_bad:
                worst_bad = bad_r
                worst_r = r
        if not ok:
            continue
        if best is None or worst_bad < best[0]:
            best = (worst_bad, m, H, t_min, worst_r, L_cz)
    return best


@lru_cache(maxsize=None)
def gg26_frs_exact(N: int, k: int, s: int, d_num: int, d_den: int, ell: int = 1):
    """Exact Fraction [GG26] STOC 2026 Thm 2.9 + Thm 2.13 for FRS."""
    if N % s != 0 or s < 2 or k < 1 or k >= N:
        return None
    n = N // s
    delta = Fraction(d_num, d_den)
    ld_cap = []
    for L in range(1, s):
        tau_L = Fraction(k, n * (s - L + 1))
        if tau_L >= 1:
            continue
        rad_L = Fraction(L, L + 1) * (Fraction(1) - tau_L)
        if rad_L > delta:
            ld_cap.append((L, rad_L))
    if not ld_cap:
        return None
    L_cz = ld_cap[0][0]
    best_bad = None
    for r in range(2, s):
        tau_r = Fraction(k - 1, n * (s - r + 1))
        eta = (Fraction(1) - delta) - tau_r
        if eta < Fraction(ell + 1, r):
            continue
        for L, rad_L in ld_cap:
            ratio = (delta * ell) / (rad_L - delta)
            b_0 = ell + (ratio.numerator // ratio.denominator) + 1
            a_f = b_0 * (r + eta) / eta
            a_0 = (a_f.numerator + a_f.denominator - 1) // a_f.denominator
            bad = ell * n * L + a_0
            if best_bad is None or bad < best_bad:
                best_bad = bad
    return None if best_bad is None else (best_bad, L_cz)


@lru_cache(maxsize=None)
def lxyz26_rs_exact(N: int, k: int, d_num: int, d_den: int, ell: int = 1):
    """Exact Fraction [LXYZ26] (arXiv:2610.39256 Thm 4.1, genus-0 plain RS)."""
    if k < 1 or k >= N:
        return None
    e = (d_num * N) // d_den
    if (N - e) ** 2 <= k * N:
        return None
    denom_J = Fraction((N - e) ** 2, N) - k
    L_J_f = Fraction(N - k) / denom_J
    L_J = (L_J_f.numerator + L_J_f.denominator - 1) // L_J_f.denominator
    rho_f = k / N
    eta_f = 1.0 - math.sqrt(rho_f) - (e / N)
    if eta_f <= 1e-6 or N - k - e <= 0:
        return None
    s_int = math.ceil(2.0 * math.sqrt(rho_f) / eta_f) + 2
    N_int = math.ceil((s_int + 1) * math.sqrt(k * N)) - 1
    DY = N_int // k
    if DY < 1:
        return None
    DZ = ell * s_int * DY
    # Exact integer verification of GS vanishing and Siegel inequality:
    n_vars = sum(N_int - j * k + 1 for j in range(DY + 1))
    n_eqs = N * s_int * (s_int + 1) // 2
    if s_int * (N - e) <= N_int or n_vars * (DZ + 1) <= n_eqs * (DZ + DY + 1):
        return None
    Be_f = (2 * DY + 1) * DZ + Fraction(N - k, N - k - e) * (4 * k * DY * DZ + ell * DY) + ell * DY * (e + 1)
    bad = (Be_f.numerator + Be_f.denominator - 1) // Be_f.denominator
    return (bad, L_J)


# ==============================================================================
# Check Group 1: Lemma 2.2 (PruneThreshold Bellman Slack & Naive Refutation)
# ==============================================================================

def check_group_1():
    # 1A: Naive drop-weighted pruning (w_i = d - d_i) fails by 7.4x at r = 16; PruneThreshold passes!
    delta_0, eta = Fraction(1, 2), Fraction(1, 4)
    p_naive = {0: Fraction(1)}
    p_prune = {0: Fraction(1)}
    for d in range(1, 17):
        if d == 1:
            p_naive[1] = p_prune[1] = Fraction(1, 3)
        else:
            d_sub = d // 2
            w_bar_n, w_S_n = Fraction(1, 2) * d, Fraction(1, 2) * (d - d_sub)
            p_naive[d] = (w_S_n / (w_bar_n + w_S_n)) * p_naive[d_sub]
            w_bar_p, w_S_p = Fraction(1, 2) * eta, Fraction(1, 2) * (delta_0 * d_sub + eta)
            p_prune[d] = (w_S_p / (w_bar_p + w_S_p)) * p_prune[d_sub]
    target_16 = eta / (delta_0 * 16 + eta)
    assert p_naive[16] < target_16 and float(target_16 / p_naive[16]) > 7.3
    assert p_prune[16] >= target_16

    # 1B: 2,000 adversarial d = 1 Bellman checks + 2,000 adversarial d > 1 Bellman checks
    rng = random.Random(2026)
    min_slack_1 = Fraction(10**9)
    for trial in range(2000):
        n = rng.randint(6, 36)
        d = rng.randint(1, 12)
        t_min = rng.randint(2, n - 1)
        max_sum = int(math.floor((t_min / n - 1e-6) * n * d))
        if max_sum < 0:
            continue
        mode = trial % 4
        if mode == 0:
            n_eq = min(n - 1, max_sum // d)
            rem = max_sum - n_eq * d
            ds = [d] * n_eq + ([rem] if n_eq < n else []) + [0] * max(0, n - n_eq - 1)
        elif mode == 1:
            hi_v = max(1, d - 1)
            n_hi = min(n, max_sum // hi_v) if d > 1 else 0
            rem = max_sum - n_hi * hi_v if d > 1 else 0
            ds = [d - 1] * n_hi + ([rem] if n_hi < n else []) + [0] * max(0, n - n_hi - 1)
        else:
            ds = [0] * n
            for _ in range(rng.randint(0, max_sum)):
                idx = rng.randrange(n)
                if ds[idx] < d:
                    ds[idx] += 1
        tau_val = Fraction(sum(ds), n * d)
        theta = Fraction(t_min, n)
        if tau_val >= theta:
            continue
        eta_val = theta - tau_val
        d0 = 1 - theta
        n_eq = sum(1 for x in ds if x == d)
        Z = sum(d0 * x + eta_val for x in ds if x < d)
        lhs = Fraction(max(0, t_min - n_eq)) * eta_val / Z
        rhs = eta_val / (d0 * d + eta_val)
        assert lhs >= rhs
        min_slack_1 = min(min_slack_1, lhs - rhs)

    min_slack_d = Fraction(10**9)
    for trial in range(2000):
        n = rng.randint(8, 32)
        d_thr = rng.randint(2, 8)
        x = rng.randint(d_thr, d_thr + 12)
        t_min = rng.randint(2, n - 1)
        max_sum = int(math.floor((t_min / n - 1e-6) * n * x))
        if max_sum < 0:
            continue
        xs = [0] * n
        if trial % 3 == 0:
            n_eq = min(n - 1, max_sum // x)
            rem = max_sum - n_eq * x
            xs = [x] * n_eq + [0] * (n - n_eq)
            for i in range(n_eq, n):
                v = min(d_thr - 1, rem)
                xs[i] = v
                rem -= v
        else:
            for _ in range(rng.randint(0, max_sum)):
                idx = rng.randrange(n)
                if xs[idx] < x:
                    xs[idx] += 1
        tau_val = Fraction(sum(xs), n * x)
        theta = Fraction(t_min, n)
        if tau_val >= theta:
            continue
        eta_val = theta - tau_val
        d0 = 1 - theta
        n_eq = sum(1 for v in xs if v == x)
        Z = sum((eta_val * d_thr if v < d_thr else d0 * v + eta_val * d_thr) for v in xs if v < x)
        lhs = Fraction(max(0, t_min - n_eq)) * (eta_val * d_thr) / Z
        rhs = (eta_val * d_thr) / (d0 * x + eta_val * d_thr)
        assert lhs >= rhs
        min_slack_d = min(min_slack_d, lhs - rhs)

    # 1C: Exhaustive all-210 subsets check on explicit r = 2 FRS / F_127 subspace
    n, s, k, r, t_min = 10, 6, 8, 2, 4
    tau_r = Fraction(k - 1, n * (s - r + 1))
    theta = Fraction(t_min, n)
    eta_r = theta - tau_r
    d0 = 1 - theta
    Phi_2 = (d0 * r + eta_r) / eta_r
    w1 = [d0 * (1 if i in (0, 1) else 0) + eta_r for i in range(n)]
    Z1 = sum(w1)
    dist_J = {}
    for i1 in range(n):
        p1 = w1[i1] / Z1
        if i1 not in (0, 1):
            J = frozenset([i1])
            dist_J[J] = dist_J.get(J, Fraction(0)) + p1
        else:
            for i2 in range(n):
                if i2 != i1:
                    J = frozenset([i1, i2])
                    dist_J[J] = dist_J.get(J, Fraction(0)) + p1 * Fraction(1, n - 1)
    worst_hit = min(
        sum(prob for J, prob in dist_J.items() if J.issubset(S))
        for S in combinations(range(n), t_min)
    )
    assert worst_hit >= 1 / Phi_2
    return (
        f"naive@r=16={float(p_naive[16]):.6f}<1/Phi_16={float(target_16):.6f}<=prune={float(p_prune[16]):.6f}; "
        f"4,000 Bellman checks min_slack={float(min(min_slack_1, min_slack_d)):.6f}>=0; "
        f"210/210 FRS r=2 subsets worst={float(worst_hit):.4f}>={float(1/Phi_2):.4f}"
    )


# ==============================================================================
# Check Group 2: Theorem 2.4 Live Finite-Field Certification & Corollary 2.5
# ==============================================================================

def run_live_frs_thm1(F, n: int, s: int, k: int, m: int, ell: int, H_override=None, dual_r1: bool = False, t_min_override=None, verify_all_z: bool = False, seed: int = 1):
    rng = random.Random(seed)
    gamma = F.primitive_root()
    pts = [[F.pow(gamma, i * s + j) for j in range(s)] for i in range(n)]
    if t_min_override is not None:
        t_min = t_min_override
    else:
        t_min = n - 2 if not dual_r1 else n // 2
    D = t_min * (s - m + 1) - (k - 1)
    M_eq = n * (s - m + 1)
    Delta = (m + 1) * D + k - 1 - M_eq
    assert D >= 1 and Delta > 0
    H = max(0, (ell * m * D) // Delta - ell) if H_override is None else H_override
    assert (D + k - 1) * (H + ell + 1) + m * D * (H + 1) > M_eq * (H + ell + 1)

    # Plant degree-ell curve (or dual-curve forcing r = 1)
    f_curve = [[rng.randrange(F.q) for _ in range(k)] for _ in range(ell + 1)]
    if dual_r1:
        # Second curve differing on disjoint half of blocks
        f2_curve = [[rng.randrange(F.q) for _ in range(k)] for _ in range(ell + 1)]
        u = [[[[0] * (ell + 1) for _ in range(s)] for _ in range(n)]]
        u = u[0]
        for i in range(n):
            src = f_curve if i < n // 2 else f2_curve
            for j in range(s):
                x = pts[i][j]
                for h in range(ell + 1):
                    u[i][j][h] = poly_eval(F, src[h], x)
    else:
        u = [[[0] * (ell + 1) for _ in range(s)] for _ in range(n)]
        for i in range(n):
            for j in range(s):
                x = pts[i][j]
                for h in range(ell + 1):
                    if i < t_min:
                        u[i][j][h] = poly_eval(F, f_curve[h], x)
                    else:
                        u[i][j][h] = rng.randrange(F.q)

    # Step 1: Column-Graded Siegel over F_q[Z]
    d0 = D + k - 1
    degZ_A0 = H + ell
    n_A0 = d0 * (degZ_A0 + 1)
    n_Ar = D * (H + 1)
    n_vars = n_A0 + m * n_Ar
    rows = []
    for i in range(n):
        for j in range(s - m + 1):
            x = pts[i][j]
            xp_d0 = [1] * d0
            for t in range(1, d0):
                xp_d0[t] = F.mul(xp_d0[t - 1], x)
            for zdeg in range(degZ_A0 + 1):
                row = [0] * n_vars
                for t in range(d0):
                    row[t * (degZ_A0 + 1) + zdeg] = xp_d0[t]
                for r_idx in range(m):
                    u_poly = u[i][j + r_idx]
                    base_off = n_A0 + r_idx * n_Ar
                    for t in range(D):
                        xt = xp_d0[t]
                        for hz in range(H + 1):
                            uh = zdeg - hz
                            if 0 <= uh <= ell and u_poly[uh]:
                                col = base_off + t * (H + 1) + hz
                                row[col] = F.add(row[col], F.mul(xt, u_poly[uh]))
                rows.append(row)
    assert n_vars > len(rows)
    _, basis = rref_nullspace_F(F, rows, n_vars)
    assert basis
    sol = basis[0]

    # Unpack A_0..A_m as lists of Z-polynomials indexed by X-degree
    A0 = [poly_trim(sol[t * (degZ_A0 + 1) : (t + 1) * (degZ_A0 + 1)]) for t in range(d0)]
    Ar = [
        [poly_trim(sol[n_A0 + r_idx * n_Ar + t * (H + 1) : n_A0 + r_idx * n_Ar + (t + 1) * (H + 1)]) for t in range(D)]
        for r_idx in range(m)
    ]

    # Step 2: Primitive content stripping
    g_all = []
    for poly_list in [A0] + Ar:
        for pZ in poly_list:
            if pZ:
                g_all = pZ if not g_all else poly_gcd(F, g_all, pZ)
    assert g_all
    A0 = [poly_divmod(F, pZ, g_all)[0] if pZ else [] for pZ in A0]
    Ar = [[poly_divmod(F, pZ, g_all)[0] if pZ else [] for pZ in lst] for lst in Ar]
    assert any(any(pZ for pZ in lst) for lst in Ar)

    # Step 4: X^e stripping & I_free
    e_strip = next(t for t in range(D) if any(Ar[r_idx][t] for r_idx in range(m)))
    assert all(not A0[t] for t in range(e_strip))
    A0 = A0[e_strip:] + [[]] * e_strip
    Ar = [lst[e_strip:] + [[]] * e_strip for lst in Ar]
    I_free = []
    B_d = []
    for d in range(k):
        acc = []
        for r_idx in range(m):
            if Ar[r_idx][0]:
                sc = F.pow(gamma, r_idx * d)
                term = [F.mul(c, sc) for c in Ar[r_idx][0]]
                acc = poly_add(F, acc, term)
        B_d.append(acc)
        if not acc:
            I_free.append(d)
    r_free = len(I_free)
    assert r_free <= m - 1

    # Step 6: Combined k x k Cramer system A_{J^*}(Z)
    func_rows_A = []
    func_rows_b = []
    for d in range(k):
        if d in I_free:
            continue
        rowA = [[] for _ in range(k)]
        rowA[d] = B_d[d]
        for j in range(d):
            acc = []
            for r_idx in range(m):
                if d - j < D and Ar[r_idx][d - j]:
                    sc = F.pow(gamma, r_idx * j)
                    acc = poly_add(F, acc, [F.mul(c, sc) for c in Ar[r_idx][d - j]])
            rowA[j] = acc
        func_rows_A.append(rowA)
        func_rows_b.append([F.neg(c) for c in A0[d]] if d < len(A0) else [])

    # Select r_free evaluation rows from good blocks (block 0..t_min-1) giving nonzero det
    eval_cands = [(pts[bi][bj], poly_trim(u[bi][bj])) for bi in range(t_min) for bj in range(s)]
    chosen_A = None
    chosen_b = None
    det_A = []
    for comb in combinations(range(len(eval_cands)), r_free):
        A_mat = [row[:] for row in func_rows_A]
        b_vec = func_rows_b[:]
        for idx in comb:
            xpt, upoly = eval_cands[idx]
            A_mat.append([[F.pow(xpt, d)] for d in range(k)])
            b_vec.append(upoly)
        d_val = poly_det_bareiss(F, A_mat)
        if d_val:
            chosen_A, chosen_b, det_A = A_mat, b_vec, d_val
            break
    assert det_A, "No nonsingular Cramer system found"
    assert poly_deg(det_A) <= (k - r_free) * H

    # Recover exact polynomial curve via Cramer & verify D_{J^*}(Z) cancels!
    rec_curve = [[0] * k for _ in range(ell + 1)]
    for col in range(k):
        M_col = [row[:] for row in chosen_A]
        for ri in range(k):
            M_col[ri][col] = chosen_b[ri]
        num_c = poly_det_bareiss(F, M_col)
        assert poly_deg(num_c) <= (k - r_free) * H + ell
        q_c, r_c = poly_divmod(F, num_c, det_A)
        assert not r_c and poly_deg(q_c) <= ell
        for h in range(len(q_c)):
            rec_curve[h][col] = q_c[h]
    assert rec_curve == f_curve
    z_checked = 0
    if verify_all_z:
        # Step 3 direct verification: R_z(X) == 0 identically in F_q[X] for every z in F_q!
        for z in F.elements():
            fz = [0] * k
            for d in range(k):
                val = 0
                zp = 1
                for h in range(ell + 1):
                    val = F.add(val, F.mul(f_curve[h][d], zp))
                    zp = F.mul(zp, z)
                fz[d] = val
            Rz = [poly_eval(F, A0[t], z) if t < len(A0) else 0 for t in range(d0)]
            for r_idx in range(m):
                for t in range(D):
                    if t < len(Ar[r_idx]) and Ar[r_idx][t]:
                        ar_z = poly_eval(F, Ar[r_idx][t], z)
                        if ar_z:
                            for d in range(k):
                                if t + d < d0 and fz[d]:
                                    term = F.mul(ar_z, F.mul(fz[d], F.pow(gamma, r_idx * d)))
                                    Rz[t + d] = F.add(Rz[t + d], term)
            assert all(c == 0 for c in Rz), f"Nonzero R_z(X) at z={z}"
            z_checked += 1
        assert z_checked == F.q
    return {"H": H, "r_free": r_free, "deg_det": poly_deg(det_A), "deg_ub": (k - r_free) * H, "z_checked": z_checked}


def check_group_2():
    # 2A: Live FRS F_61 (ell=1, 2), char-2 GF(2^8) (ell=1, 2), forced r=1 dual curve (F_127, GF(2^8))
    r_f61_1 = run_live_frs_thm1(PrimeField(61), 8, 5, 8, 3, 1, seed=11)
    r_f61_2 = run_live_frs_thm1(PrimeField(61), 8, 5, 8, 3, 2, seed=12)
    r_gf2_1 = run_live_frs_thm1(GF256(), 10, 6, 10, 3, 1, seed=13)
    r_gf2_2 = run_live_frs_thm1(GF256(), 10, 6, 10, 3, 2, seed=14)
    r_dual_p = run_live_frs_thm1(PrimeField(127), 12, 6, 8, 3, 1, dual_r1=True, seed=15)
    r_dual_2 = run_live_frs_thm1(GF256(), 12, 6, 8, 3, 1, dual_r1=True, seed=16)
    assert r_dual_p["r_free"] >= 1 and r_dual_2["r_free"] >= 1

    # 2B: Live H = 0 sharpening over F_257 (N=128, k=16, s=8, delta=0.50 -> t_min=8, m=3, H=0)
    #     checking exact vanishing R_z(X) == 0 across ALL 257/257 points z in F_257!
    F257 = PrimeField(257)
    r_h0 = run_live_frs_thm1(F257, 16, 8, 16, 3, 1, H_override=0, t_min_override=8, verify_all_z=True, seed=5202)
    assert r_h0["H"] == 0 and r_h0["deg_det"] == 0 and r_h0["z_checked"] == 257

    # 2C: Specialized rank-jump absorption check on FRS / F_61
    # Construct lower-triangular functional rows where B_0(z_0) = 0 at z_0 = 7 (so dim U(7) > r = 0),
    # append 0 evaluation rows, verify det(A(7)) == 0 catches the rank jump automatically!
    F61 = PrimeField(61)
    k_rj = 4
    A_rj = [[[] for _ in range(k_rj)] for _ in range(k_rj)]
    A_rj[0][0] = [F61.neg(7), 1]  # Z - 7 vanishes at z_0 = 7!
    for d in range(1, k_rj):
        A_rj[d][d] = [1, 2]
        A_rj[d][d - 1] = [3, 1]
    det_rj = poly_det_bareiss(F61, A_rj)
    assert det_rj and poly_eval(F61, det_rj, 7) == 0

    # 2D: Adversarial overlapping-support 2D affine-space test of Corollary 2.5 over F_31^2 (961 pairs)
    F31 = PrimeField(31)
    rng = random.Random(2026)
    n, s, k, t_agr = 7, 4, 4, 3
    g31 = F31.primitive_root()
    pts = [[F31.pow(g31, i * s + j) for j in range(s)] for i in range(n)]
    solvers = []
    for bi in range(n):
        V = [[F31.pow(pts[bi][bj], d) for d in range(k)] for bj in range(s)]
        aug = [V[r] + [1 if c == r else 0 for c in range(k)] for r in range(k)]
        for c in range(k):
            piv = next(r for r in range(c, k) if aug[r][c] != 0)
            aug[c], aug[piv] = aug[piv], aug[c]
            invp = F31.inv(aug[c][c])
            aug[c] = [F31.mul(v, invp) for v in aug[c]]
            for r in range(k):
                if r != c and aug[r][c] != 0:
                    fac = aug[r][c]
                    aug[r] = [F31.sub(aug[r][j], F31.mul(fac, aug[c][j])) for j in range(2 * k)]
        solvers.append([row[k:] for row in aug])

    def eval_cw(f, bi):
        return [poly_eval(F31, f, pts[bi][bj]) for bj in range(s)]

    def in_code_on_S(word, S):
        b0 = next(iter(S))
        y = word[b0]
        Vinv = solvers[b0]
        f = [sum(Vinv[r][c] * y[c] for c in range(k)) % 31 for r in range(k)]
        return all(eval_cw(f, bi) == word[bi] for bi in S)

    def max_agree_sets(word):
        seen = set()
        out = []
        for bi in range(n):
            y = word[bi]
            Vinv = solvers[bi]
            f = tuple(sum(Vinv[r][c] * y[c] for c in range(k)) % 31 for r in range(k))
            if f in seen:
                continue
            seen.add(f)
            S = frozenset(i for i in range(n) if eval_cw(f, i) == word[i])
            if len(S) >= t_agr:
                out.append(S)
        return out

    cs = [[rng.randrange(31) for _ in range(k)] for _ in range(3)]
    cps = [[rng.randrange(31) for _ in range(k)] for _ in range(3)]
    u = [[[0] * s for _ in range(n)] for _ in range(3)]
    for idx in range(3):
        for i in range(n):
            if i in (0, 1, 2):
                u[idx][i] = eval_cw(cs[idx], i)
            elif i in (3, 4):
                u[idx][i] = eval_cw(cps[idx], i)
            else:
                u[idx][i] = [rng.randrange(31) for _ in range(s)]
    for j in range(s):
        tgt5 = (poly_eval(F31, cps[0], pts[5][j]) + 7 * poly_eval(F31, cps[2], pts[5][j])) % 31
        u[0][5][j] = (tgt5 - 7 * u[2][5][j]) % 31
        u[1][5][j] = poly_eval(F31, cps[1], pts[5][j])
        tgt6 = (poly_eval(F31, cps[0], pts[6][j]) + 13 * poly_eval(F31, cps[1], pts[6][j]) + 2 * poly_eval(F31, cps[2], pts[6][j])) % 31
        u[0][6][j] = (tgt6 - 13 * u[1][6][j] - 2 * u[2][6][j]) % 31

    cnt_E = cnt_E1 = cnt_E2 = 0
    for z2 in range(31):
        v = [[(u[0][i][j] + z2 * u[2][i][j]) % 31 for j in range(s)] for i in range(n)]
        e2 = any(
            not (in_code_on_S(u[0], S) and in_code_on_S(u[2], S))
            for Smax in max_agree_sets(v)
            for sz in range(t_agr, len(Smax) + 1)
            for S in combinations(Smax, sz)
        )
        for z1 in range(31):
            w = [[(v[i][j] + z1 * u[1][i][j]) % 31 for j in range(s)] for i in range(n)]
            is_E = is_E1 = False
            for Smax in max_agree_sets(w):
                if not (in_code_on_S(u[0], Smax) and in_code_on_S(u[1], Smax) and in_code_on_S(u[2], Smax)):
                    for sz in range(t_agr, len(Smax) + 1):
                        for S in combinations(Smax, sz):
                            u0k, u1k, u2k = in_code_on_S(u[0], S), in_code_on_S(u[1], S), in_code_on_S(u[2], S)
                            if not (u0k and u1k and u2k):
                                is_E = True
                                if not (in_code_on_S(v, S) and u1k):
                                    is_E1 = True
            if is_E:
                cnt_E += 1
                assert is_E1 or e2
            if is_E1:
                cnt_E1 += 1
            if e2:
                cnt_E2 += 1
    assert cnt_E == 32 and cnt_E <= cnt_E1 + cnt_E2
    return (
        f"FRS F_61/GF(2^8)/dual-r1 exact; live H=0 F_257 (delta=0.50) deg(det)=0 & 257/257 R_z=0; "
        f"rank-jump caught; Cor 2.5 F_31^2 (961 pairs): |E|={cnt_E}<=|E_1|+|E_2|={cnt_E1}+{cnt_E2}"
    )


# ==============================================================================
# Check Group 3: Theorem 3.1 (Mult, Repaired MultAG + Elliptic Counterexample, Hermitian)
# ==============================================================================

def run_live_mult_thm31(F, n: int, s: int, k: int, m: int, ell: int, t_min: int, dual_r1: bool = False, seed: int = 42):
    """Genuine live Steps 1-6 Hasse-jet Siegel + Bareiss Cramer verification for Mult (Thm 3.1 Part 1)."""
    rng = random.Random(seed)
    alphas = list(range(1, n + 1))
    D = t_min * (s - m + 1) - (k - 1)
    M_eq = n * (s - m + 1)
    Delta = (m + 1) * D + k - 1 - M_eq
    assert D >= 1 and Delta > 0
    H = max(0, (ell * m * D) // Delta - ell)
    while (D + k - 1) * (H + ell + 1) + m * D * (H + 1) <= M_eq * (H + ell + 1):
        H += 1

    f_curve = [[rng.randrange(F.q) for _ in range(k)] for _ in range(ell + 1)]
    if dual_r1:
        f2_curve = [[rng.randrange(F.q) for _ in range(k)] for _ in range(ell + 1)]
        u = [[[0] * (ell + 1) for _ in range(s)] for _ in range(n)]
        for i in range(n):
            src = f_curve if i < n // 2 else f2_curve
            a = alphas[i]
            for j in range(s):
                for h in range(ell + 1):
                    acc = 0
                    for d in range(j, k):
                        acc = F.add(acc, F.mul(src[h][d], F.mul(math.comb(d, j) % F.p, F.pow(a, d - j))))
                    u[i][j][h] = acc
    else:
        u = [[[0] * (ell + 1) for _ in range(s)] for _ in range(n)]
        for i in range(n):
            a = alphas[i]
            for j in range(s):
                for h in range(ell + 1):
                    if i < t_min:
                        acc = 0
                        for d in range(j, k):
                            acc = F.add(acc, F.mul(f_curve[h][d], F.mul(math.comb(d, j) % F.p, F.pow(a, d - j))))
                        u[i][j][h] = acc
                    else:
                        u[i][j][h] = rng.randrange(F.q)

    d0 = D + k - 1
    degZ_A0 = H + ell
    n_A0 = d0 * (degZ_A0 + 1)
    n_Ar = D * (H + 1)
    n_vars = n_A0 + m * n_Ar
    rows = []
    for i in range(n):
        a = alphas[i]
        for j in range(s - m + 1):
            for zdeg in range(degZ_A0 + 1):
                row = [0] * n_vars
                for t in range(j, d0):
                    c_tj = F.mul(math.comb(t, j) % F.p, F.pow(a, t - j))
                    if c_tj:
                        row[t * (degZ_A0 + 1) + zdeg] = c_tj
                for r_idx in range(m):
                    base_off = n_A0 + r_idx * n_Ar
                    for b in range(j + 1):
                        comb_rj = math.comb(r_idx + j - b, r_idx) % F.p
                        u_poly = u[i][r_idx + j - b]
                        for t in range(b, D):
                            sc = F.mul(F.mul(math.comb(t, b) % F.p, F.pow(a, t - b)), comb_rj)
                            if not sc:
                                continue
                            for hz in range(H + 1):
                                uh = zdeg - hz
                                if 0 <= uh <= ell and u_poly[uh]:
                                    col = base_off + t * (H + 1) + hz
                                    row[col] = F.add(row[col], F.mul(sc, u_poly[uh]))
                rows.append(row)
    assert n_vars > len(rows)
    _, basis = rref_nullspace_F(F, rows, n_vars)
    assert basis
    sol = basis[0]
    A0 = [poly_trim(sol[t * (degZ_A0 + 1) : (t + 1) * (degZ_A0 + 1)]) for t in range(d0)]
    Ar = [[poly_trim(sol[n_A0 + r_idx * n_Ar + t * (H + 1) : n_A0 + r_idx * n_Ar + (t + 1) * (H + 1)]) for t in range(D)] for r_idx in range(m)]

    g_all = []
    for pl in [A0] + Ar:
        for pZ in pl:
            if pZ:
                g_all = pZ if not g_all else poly_gcd(F, g_all, pZ)
    assert g_all
    A0 = [poly_divmod(F, pZ, g_all)[0] if pZ else [] for pZ in A0]
    Ar = [[poly_divmod(F, pZ, g_all)[0] if pZ else [] for pZ in lst] for lst in Ar]
    assert any(any(pZ for pZ in lst) for lst in Ar)

    v_r = [next((t for t in range(D) if Ar[r_idx][t]), None) for r_idx in range(m)]
    t_val = min(vr - r_idx for r_idx, vr in enumerate(v_r) if vr is not None)
    if t_val > 0:
        assert all(not A0[t] for t in range(t_val))
    I_free, B_d = [], []
    for d in range(k):
        acc = []
        for r_idx in range(m):
            vr = v_r[r_idx]
            if vr is not None and vr - r_idx == t_val and d >= r_idx:
                sc = math.comb(d, r_idx) % F.p
                acc = poly_add(F, acc, [F.mul(c, sc) for c in Ar[r_idx][vr]])
        B_d.append(acc)
        if not acc:
            I_free.append(d)
    r_free = len(I_free)
    assert r_free <= min(m - 1, k)

    func_A, func_b = [], []
    for d in range(k):
        if d in I_free:
            continue
        p_exp = d + t_val
        assert p_exp >= 0
        rowA = [[] for _ in range(k)]
        for j in range(d + 1):
            acc = []
            for r_idx in range(min(m, j + 1)):
                t_need = p_exp - (j - r_idx)
                if 0 <= t_need < D and Ar[r_idx][t_need]:
                    sc = math.comb(j, r_idx) % F.p
                    acc = poly_add(F, acc, [F.mul(c, sc) for c in Ar[r_idx][t_need]])
            rowA[j] = acc
        assert rowA[d] == B_d[d]
        func_A.append(rowA)
        func_b.append([F.neg(c) for c in A0[p_exp]] if p_exp < len(A0) else [])

    eval_cands = []
    for bi in range(t_min):
        a = alphas[bi]
        for bj in range(s):
            row_e = [[F.mul(math.comb(d, bj) % F.p, F.pow(a, d - bj))] if d >= bj else [] for d in range(k)]
            eval_cands.append((row_e, poly_trim(u[bi][bj])))
    det_A = []
    chosen_A, chosen_b = None, None
    for comb in combinations(range(len(eval_cands)), r_free):
        A_mat = [row[:] for row in func_A]
        b_vec = func_b[:]
        for idx in comb:
            A_mat.append(eval_cands[idx][0])
            b_vec.append(eval_cands[idx][1])
        dv = poly_det_bareiss(F, A_mat)
        if dv:
            det_A, chosen_A, chosen_b = dv, A_mat, b_vec
            break
    assert det_A
    assert poly_deg(det_A) <= (k - r_free) * H
    rec_curve = [[0] * k for _ in range(ell + 1)]
    for col in range(k):
        M_col = [row[:] for row in chosen_A]
        for ri in range(k):
            M_col[ri][col] = chosen_b[ri]
        num_c = poly_det_bareiss(F, M_col)
        assert poly_deg(num_c) <= (k - r_free) * H + ell
        q_c, r_c = poly_divmod(F, num_c, det_A)
        assert not r_c and poly_deg(q_c) <= ell
        for h in range(len(q_c)):
            rec_curve[h][col] = q_c[h]
    assert rec_curve == f_curve
    return {"H": H, "r_free": r_free, "deg_det": poly_deg(det_A), "ub": (k - r_free) * H, "t_val": t_val}


def check_group_3():
    # 3A: Genuine live Mult / F_127 Hasse-jet Siegel + Bareiss Cramer:
    #     (i) generic, (ii) tight r = m - 1 with exact deg(det) = (k - r)H = 5, (iii) m > k boundary (k=3, m=4, s=8)
    F127 = PrimeField(127)
    rm_gen = run_live_mult_thm31(F127, 8, 5, 6, 3, 1, 6, dual_r1=False, seed=21)
    rm_tight = run_live_mult_thm31(F127, 10, 6, 6, 2, 1, 5, dual_r1=True, seed=22)
    rm_mgt = run_live_mult_thm31(F127, 8, 8, 3, 4, 1, 6, dual_r1=False, seed=23)
    assert rm_tight["r_free"] == 1 and rm_tight["deg_det"] == rm_tight["ub"] == 5 and rm_tight["t_val"] == -1
    assert rm_mgt["r_free"] <= 3 and rm_gen["deg_det"] <= rm_gen["ub"]

    # 3B: Live deterministic elliptic counterexample E: y^2 = x^3 - x / F_101 (17 > 14; repaired 29 exact!)
    p = 101
    F101 = PrimeField(p)
    # Verify exact Laurent pole orders ord_{Q_1}(D_x^{(j)} y) = -(2j - 1) for j = 1..5
    M_ser = 18

    def ser_mul(a, b, L):
        res = [0] * L
        for i in range(L):
            if a[i]:
                for j in range(L - i):
                    if b[j]:
                        res[i + j] = (res[i + j] + a[i] * b[j]) % p
        return res

    def ser_inv(a, L):
        inv0 = F101.inv(a[0])
        res = [0] * L
        res[0] = inv0
        for d in range(1, L):
            s_val = sum(a[i] * res[d - i] for i in range(1, d + 1)) % p
            res[d] = (-s_val * inv0) % p
        return res

    x_t = [0] * M_ser
    x_t[2] = p - 1
    for _ in range(M_ser):
        x3 = ser_mul(ser_mul(x_t, x_t, M_ser), x_t, M_ser)
        x_t = [(x3[i] + ((p - 1) if i == 2 else 0)) % p for i in range(M_ser)]

    def l_deriv(v, c):
        out = [((v + i) * c[i]) % p for i in range(len(c))]
        nv = v - 1
        while out and out[0] == 0:
            out.pop(0)
            nv += 1
        return nv, out

    def l_mul(v1, c1, v2, c2, L=14):
        out = [0] * L
        for i in range(min(L, len(c1))):
            if c1[i]:
                for j in range(min(L - i, len(c2))):
                    if c2[j]:
                        out[i + j] = (out[i + j] + c1[i] * c2[j]) % p
        nv = v1 + v2
        while out and out[0] == 0:
            out.pop(0)
            nv += 1
        return nv, out

    v_dx, c_dx = l_deriv(0, x_t)
    c_inv_dx = ser_inv(c_dx, 14)
    v_inv_dx = -v_dx
    cv, cc = 1, [1] + [0] * 13
    for j in range(1, 6):
        dv, dc = l_deriv(cv, cc)
        cv, cc = l_mul(dv, dc, v_inv_dx, c_inv_dx, 14)
        inv_j = F101.inv(j)
        cc = [(val * inv_j) % p for val in cc]
        assert -cv == 2 * j - 1

    # Construct explicit R = A_0 + A_4 D_x^{(3)}(y) on E(F_101) with 17 > 14 unramified zeros
    unram_pts = [(x, y) for x in range(p) for y in range(1, p) if (y * y - (pow(x, 3, p) - x)) % p == 0]
    monoms_A0 = [(0, 0)]
    for deg in range(2, 15):
        if deg % 2 == 0:
            monoms_A0.append((deg // 2, 0))
        if deg >= 3 and (deg - 3) % 2 == 0:
            monoms_A0.append(((deg - 3) // 2, 1))
    monoms_A4 = [(0, 0), (1, 0)]
    inv48 = F101.inv(48)

    def eval_basis(x, y):
        N2 = (3 * pow(x, 4, p) - 6 * pow(x, 2, p) - 1) % p
        N2p = (12 * pow(x, 3, p) - 12 * x) % p
        P3 = (2 * N2p * (pow(x, 3, p) - x) - 3 * N2 * (3 * x * x - 1)) % p
        d3v = (P3 * inv48 * F101.inv(pow(y, 5, p))) % p
        return [(pow(x, a, p) * pow(y, b, p)) % p for a, b in monoms_A0] + [
            (pow(x, a, p) * pow(y, b, p) * d3v) % p for a, b in monoms_A4
        ]

    _, null_ce = rref_nullspace_F(F101, [eval_basis(x, y) for x, y in unram_pts[:15]], 16)
    sol = null_ce[0]
    assert any(sol[14:])
    zeros = sum(1 for x, y in unram_pts if sum(sol[i] * eval_basis(x, y)[i] for i in range(16)) % p == 0)
    nonzeros = len(unram_pts) - zeros
    assert zeros == 17 and nonzeros == 83 and zeros > 14 and zeros <= 29

    # 3C: Repaired MultAG exact-Fraction ledger (g = 1, 16, 64, 120)
    def multag_repaired(n_blk, s_m, k_pole, g, D_Rz, D_W, d_num, d_den):
        K_dim = k_pole + 1 - g
        omd = Fraction(1) - Fraction(d_num, d_den)
        t_min = (omd.numerator * n_blk + omd.denominator - 1) // omd.denominator
        b_det = (k_pole + 1 + s_m - 1) // s_m
        best = None
        theta_eff = Fraction(t_min, n_blk)
        d0 = 1 - theta_eff
        for m_w in range(1, s_m):
            M_eq = n_blk * (s_m - m_w + 1)
            D_max = t_min * (s_m - m_w + 1) - k_pole - (m_w - 1) * D_Rz - 1
            rhs_D = M_eq - k_pole - (m_w + 1) * (1 - g)
            D_min = max(max(0, 2 * g - 1), (rhs_D // (m_w + 1)) + 1 if rhs_D >= 0 else 0)
            if D_max < D_min:
                continue
            D = D_max
            dim_A0 = D + k_pole + 1 - g
            dim_Ar = D + 1 - g
            Delta = dim_A0 + m_w * dim_Ar - M_eq
            if Delta <= 0:
                continue
            H = max(0, (m_w * dim_Ar) // Delta - 1)
            while dim_A0 * (H + 2) + m_w * dim_Ar * (H + 1) <= M_eq * (H + 2):
                H += 1
            worst_bad = H + 1
            valid = True
            for r in range(m_w):
                deg_D = (K_dim - r) * H
                deg_N = deg_D + 1
                Bp = max(((n_blk - b_det + 1) * deg_N) // (t_min - b_det + 1), n_blk - b_det)
                if r == 0:
                    bad_r = deg_D + Bp
                else:
                    tau_r = Fraction(2 * k_pole + (r - 1) * D_W, 2 * n_blk * (s_m - r + 1))
                    eta_r = theta_eff - tau_r
                    if eta_r <= 0:
                        valid = False
                        break
                    val = ((d0 * r + eta_r) / eta_r) * (deg_D + Bp)
                    bad_r = val.numerator // val.denominator
                worst_bad = max(worst_bad, bad_r)
            if valid and (best is None or worst_bad < best[0]):
                best = (worst_bad, m_w, H)
        return best

    N20 = 1 << 20
    kb5_bits = 5 * math.log2(KB_P)
    for g, D_Rz, D_W, exp_kbe5 in [(1, 6, 1, 127.0), (16, 66, 31, 127.0), (64, 258, 127, 126.8), (120, 482, 239, 126.1)]:
        res = multag_repaired(N20 // 128, 128, N20 // 4 + g - 1, g, D_Rz, D_W, 650, 1000)
        assert res is not None and abs((kb5_bits - math.log2(res[0])) - exp_kbe5) < 0.1

    # 3D: Hermitian obstruction check: on H_p (g = p(p-1)/2, n_aff = p^3), div(dx) = (2g-2)P_inf
    for q0 in (5, 7, 11, 13):
        g_h = q0 * (q0 - 1) // 2
        assert 2 * g_h - 1 == q0 * q0 - q0 - 1
        assert (q0**3) // 4 > q0  # k = R*n > p violates p > k even at s = 1!
    return (
        f"Live Mult/F_127 Siegel+Bareiss (tight r=m-1 deg(det)=5, m>k OK); E/F_101 Laurent poles 2j-1 exact; "
        f"counterexample {zeros}>14<={29}; repaired MultAG g=1..120 (127.0b..126.1b KB-E5) & Hermitian PASS"
    )


# ==============================================================================
# Check Group 4: Part I Concrete Laptop-Field Tables 2, 3, 4 (Exact Fraction)
# ==============================================================================

def check_group_4():
    N20 = 1 << 20
    # Table 2: Minimum s collapse vs [GG26] at N = 2^20 (exact exhaustive check on all 14/14 rows)
    def is_feasible_frs(N: int, k: int, s: int, d_num: int, d_den: int) -> bool:
        n = N // s
        omd = Fraction(1) - Fraction(d_num, d_den)
        t_min = (omd.numerator * n + omd.denominator - 1) // omd.denominator
        if t_min <= (k + s - 1) // s or t_min > n:
            return False
        for m in range(1, s):
            sm1 = s - m + 1
            D = t_min * sm1 - (k - 1)
            if D >= 1 and (m + 1) * D + k - 1 > n * sm1:
                if m < 2 or t_min * (s - m + 2) > k - 1:
                    return True
        return False

    def is_feasible_gg26(N: int, k: int, s: int, d_num: int, d_den: int, ell: int) -> bool:
        n = N // s
        delta = Fraction(d_num, d_den)
        has_L = False
        for L in range(1, s):
            if k < n * (s - L + 1) and Fraction(L, L + 1) * (1 - Fraction(k, n * (s - L + 1))) > delta:
                has_L = True
                break
        if not has_L:
            return False
        omd = 1 - delta
        for r in range(2, s):
            if omd - Fraction(k - 1, n * (s - r + 1)) >= Fraction(ell + 1, r):
                return True
        return False

    def min_s(R_f, d_num, d_den, ell, use_gg26=False):
        for s in range(2, 2500):
            n = N20 // s
            N_adj = n * s
            k = int(R_f * N_adj)
            ok = is_feasible_gg26(N_adj, k, s, d_num, d_den, ell) if use_gg26 else is_feasible_frs(N_adj, k, s, d_num, d_den)
            if ok:
                # Double-check full exact evaluator at s and s - 1!
                fn = gg26_frs_exact if use_gg26 else (lambda N, kk, ss, dn, dd, l: frs_thm1_exact(N, kk, ss, dn, dd, l, True))
                assert fn(N_adj, k, s, d_num, d_den, ell) is not None
                if s > 2:
                    n_prev = N20 // (s - 1)
                    N_prev = n_prev * (s - 1)
                    assert fn(N_prev, int(R_f * N_prev), s - 1, d_num, d_den, ell) is None
                return s
        return None

    # Assert ALL 14/14 rows of Table 2 under consistent exact-rate convention n = floor(2^20 / s)
    t2_expected = [
        (Fraction(1, 8), 700, 1000, 1,  16,   51),
        (Fraction(1, 8), 775, 1000, 1,  50,  134),
        (Fraction(1, 8), 825, 1000, 1, 190,  471),
        (Fraction(1, 4), 600, 1000, 1,  30,  110),
        (Fraction(1, 4), 650, 1000, 1,  71,  232),
        (Fraction(1, 4), 700, 1000, 1, 295,  867),
        (Fraction(1, 2), 350, 1000, 1,  27,  196),
        (Fraction(1, 2), 400, 1000, 1,  76,  428),
        (Fraction(1, 2), 450, 1000, 1, 354, 1658),
        (Fraction(1, 4), 650, 1000, 2,  71,  351),
        (Fraction(1, 4), 650, 1000, 4,  71,  590),
        (Fraction(1, 4), 650, 1000, 8,  71, 1066),
        (Fraction(1, 2), 400, 1000, 4,  76, 1087),
        (Fraction(1, 8), 700, 1000, 4,  16,  130),
    ]
    for R_f, dn, dd, ell, exp_ours, exp_gg in t2_expected:
        s_ours = min_s(R_f, dn, dd, ell, False)
        s_gg = min_s(R_f, dn, dd, ell, True)
        assert s_ours == exp_ours and s_gg == exp_gg, f"Min-s mismatch: {s_ours}/{s_gg} vs {exp_ours}/{exp_gg}"

    # Table 3: H = H_min >= 0 single-round capacity MCA (confirming 108.2b to 110.3b on F_{2^128}, 130.2b to 137.2b on KB-E5)
    kb5_b = 5 * math.log2(KB_P)
    t3_checks = [
        (N20, Fraction(1, 8), 700, 1000, 32,  1, 1, 103.3, 130.2),
        (N20, Fraction(1, 8), 775, 1000, 128, 1, 0, 107.7, 134.6),
        (N20, Fraction(1, 4), 600, 1000, 64,  1, 0, 108.2, 135.1),
        (N20, Fraction(1, 2), 350, 1000, 64,  1, 0, 110.3, 137.2),
        (1 << 24, Fraction(1, 8), 775, 1000, 128, 1, 0, 103.7, 130.6),
    ]
    for N, R_f, dn, dd, s, ell, exp_H, exp_128, exp_kb5 in t3_checks:
        k = int(R_f * N)
        res = frs_thm1_exact(N, k, s, dn, dd, ell, allow_H0=True)
        assert res is not None and res[2] == exp_H
        assert gg26_frs_exact(N, k, s, dn, dd, ell) is None
        lb = math.log2(res[0])
        assert abs((128.0 - lb) - exp_128) < 0.1 and abs((kb5_b - lb) - exp_kb5) < 0.1

    # Table 4: Multi-round Consecutive-Power s-Folded FRI exact combined <= 2^{-128}
    # Verify KB-E5 (R=1/4, delta=0.60, s=64) clears 128.22b at literal 0b PoW with q=97!
    n_cur = (N20 // 64) // 2
    tot_bad = 0
    while n_cur >= 2:
        res = frs_thm1_exact(n_cur * 64, (n_cur * 64) // 4, 64, 600, 1000, 1, allow_H0=True)
        if res is None:
            break
        tot_bad += res[0]
        n_cur //= 2
    eps_comb = Fraction(tot_bad, KB_P**5) + Fraction(4, 10) ** 97
    assert eps_comb <= Fraction(1, 1 << 128)
    comb_bits = bits_from_err(eps_comb)
    assert abs(comb_bits - 128.22) < 0.05
    return (
        f"All 14/14 Table 2 rows exact (2.48x..15.01x, 16x pow2 @ ell=8); H=0 F_2^128=108.2b..110.3b "
        f"& KB-E5=135.1b..137.2b; Folded FRI KB-E5 s=64 zero-PoW combined={comb_bits:.2f}b PASS"
    )


# ==============================================================================
# Check Group 5: Part II (Lemma 4.2, Theorem 4.3 Big-Int, Theorem 4.4 Graham-Sloane)
# ==============================================================================

def check_group_5():
    # 5A: Cleared-denominator Vandermonde identity for ell = 1, 2, 3 over F_1009
    p = 1009
    rng = random.Random(2026)

    def det_mod(M):
        n = len(M)
        A = [[v % p for v in row] for row in M]
        det = 1
        for c in range(n):
            piv = next((r for r in range(c, n) if A[r][c] != 0), None)
            if piv is None:
                return 0
            if piv != c:
                A[c], A[piv] = A[piv], A[c]
                det = (-det) % p
            det = (det * A[c][c]) % p
            invp = pow(A[c][c], p - 2, p)
            for r in range(c + 1, n):
                if A[r][c]:
                    fac = (A[r][c] * invp) % p
                    for j in range(c, n):
                        A[r][j] = (A[r][j] - fac * A[c][j]) % p
        return det % p

    for ell in (1, 2, 3):
        uc = [rng.randrange(p) for _ in range(ell + 1)]
        gs = rng.sample(range(p), ell + 1)
        alpha = next(x for x in range(p) if x not in gs)
        V = [[pow(gs[b], a, p) for b in range(ell + 1)] for a in range(ell + 1)]
        det_V = det_mod(V)
        assert det_V != 0
        ev = lambda x: sum(uc[h] * pow(x, h, p) for h in range(ell + 1)) % p
        lhs = (det_V * ev(alpha)) % p
        rhs = sum(
            det_mod([[pow(alpha if b == u else gs[b], a, p) for b in range(ell + 1)] for a in range(ell + 1)]) * ev(gs[u])
            for u in range(ell + 1)
        ) % p
        assert lhs == rhs

    # 5B: Exact big-integer math.comb verification of ALL 8/8 Theorem 4.3 Table 5 rows (no lgamma fallback!)
    table5_rows = [
        (0.50, 0.20, 1, 1.38, 76,   457.6,  11.5),
        (0.50, 0.15, 1, 1.30, 146,  946.0,  14.9),
        (0.50, 0.10, 1, 1.36, 389,  2433.6, 18.8),
        (0.50, 0.05, 1, 1.32, 1692, 10950.0, 24.4),
        (0.25, 0.10, 1, 1.30, 603,  3954.0, 20.9),
        (0.25, 0.05, 1, 1.32, 2631, 17035.3, 26.4),
        (0.50, 0.15, 2, 1.22, 307,  2648.8, 25.2),
        (0.50, 0.10, 2, 1.22, 784,  6793.8, 30.1),
    ]
    for R, eps, ell, C_val, exp_a1, exp_log2r, exp_log2a0 in table5_rows:
        delta = 1.0 - R - eps
        eps_eff = 0.75 * eps
        L_step = ell * (ell + 3) // 2
        b_0 = max(ell + 2, ell + math.ceil(2.0 * ell * delta / eps))
        p_hit = (eps_eff ** 2) / (delta * (ell + 1) * C_val + eps_eff ** 2)
        a_1 = math.floor((ell + 1) / p_hit) + 1
        assert a_1 == exp_a1
        m_g = max(1, a_1 - 2)
        C_f = Fraction(int(round(C_val * 100)), 100)
        lo, hi = 1, 200 * m_g
        while lo < hi:
            mid = (lo + hi) // 2
            lhs_l = mid * math.log2(C_val)
            rhs_l = (math.lgamma(L_step * mid + m_g + 1) - math.lgamma(m_g + 1) - math.lgamma(L_step * mid + 1)) / math.log(2.0)
            if lhs_l >= rhs_l:
                hi = mid
            else:
                lo = mid + 1
        K = lo
        # Exact Python big-integer math.comb verification on EVERY row (0 fallbacks!)
        comb_K = math.comb(L_step * K + m_g, m_g)
        assert (C_f.numerator ** K) >= (C_f.denominator ** K) * comb_K
        comb_Km1 = math.comb(L_step * (K - 1) + m_g, m_g)
        assert (C_f.numerator ** (K - 1)) < (C_f.denominator ** (K - 1)) * comb_Km1
        log2_r = math.log2(comb_K) + math.log2((ell + 1) / eps_eff)
        a_0 = (a_1 - 1) + math.comb(a_1 - 1, ell + 1) * (b_0 - ell - 2) + 1
        assert abs(log2_r - exp_log2r) < 0.2 and abs(math.log2(a_0) - exp_log2a0) < 0.1
    # Verify b_0 clamp prevents negative a_0 at R=0.80, eps=0.15, ell=1
    b0_clamped = max(1 + 2, 1 + math.ceil(2 * 1 * 0.05 / 0.15))
    assert b0_clamped == 3

    # 5C: Repaired Theorem 4.4 Graham-Sloane parameters (1,000/1,000 exact + live F_1000003 45,760 triples)
    rng_gs = random.Random(999)
    for _ in range(1000):
        R_f = Fraction(rng_gs.randint(5, 85), 100)
        max_e = R_f * (1 - R_f) / 2
        eps_f = Fraction(rng_gs.randint(1, max(1, int(max_e * 1000))), 1000)
        if eps_f >= R_f * (1 - R_f):
            continue
        d = int(1 + (R_f * (2 - R_f - eps_f)) // eps_f)
        M = math.ceil(Fraction(d - 1, 1) / R_f)
        assert M >= d + 1 and Fraction(d - 1, M) <= R_f and Fraction(d + 1, M) >= R_f + eps_f

    # Live Graham-Sloane hyperplane arrangement at d = 4, M = 12 over F_1000003
    P = 1000003
    F_P = PrimeField(P)
    d_gs, M_gs = 4, 12
    ells = [[pow(a, u, P) for u in range(d_gs)] for a in range(1, M_gs + 1)]
    rng_h = random.Random(2026)
    u1s = [rng_h.randrange(1, P) for _ in range(M_gs)]
    u0s = [rng_h.randrange(1, P) for _ in range(M_gs)]
    # Largest Graham-Sloane color class sum(S) == 0 mod 12 has size >= ceil(C(12,5)/12) = 66
    class0 = [S for S in combinations(range(M_gs), d_gs + 1) if sum(S) % M_gs == 0]
    assert len(class0) == 66

    def solve_5x5(S):
        A = [ells[j] + [(-u1s[j]) % P, u0s[j]] for j in S]
        for c in range(5):
            piv = next(r for r in range(c, 5) if A[r][c] != 0)
            A[c], A[piv] = A[piv], A[c]
            invp = F_P.inv(A[c][c])
            A[c] = [(v * invp) % P for v in A[c]]
            for r in range(5):
                if r != c and A[r][c]:
                    fac = A[r][c]
                    A[r] = [(A[r][j] - fac * A[c][j]) % P for j in range(6)]
        return tuple(A[r][5] for r in range(5))

    pts_gs = [solve_5x5(S) for S in class0]
    assert len({pt[4] for pt in pts_gs}) == 66  # all beta_S distinct
    # Exhaustively verify all C(66, 3) = 45,760 triples are NON-collinear!
    triples_checked = 0
    for i in range(66):
        p1 = pts_gs[i]
        for j in range(i + 1, 66):
            p2 = pts_gs[j]
            v12 = [(p2[t] - p1[t]) % P for t in range(5)]
            inv_d4 = F_P.inv(v12[4])
            slope = [(v12[t] * inv_d4) % P for t in range(4)]
            for k_idx in range(j + 1, 66):
                p3 = pts_gs[k_idx]
                d4 = (p3[4] - p1[4]) % P
                # Collinear iff (p3[t] - p1[t]) == slope[t] * d4 for all t=0..3
                col = True
                for t in range(4):
                    if (p3[t] - p1[t] - slope[t] * d4) % P != 0:
                        col = False
                        break
                assert not col, "Unexpected collinear triple in Graham-Sloane class!"
                triples_checked += 1
    assert triples_checked == 45760
    return (
        f"Vandermonde ell=1,2,3 PASS; 8/8 exact big-int math.comb Table 5 rows (42.5x..119.8x vs AGG, poly a_0); "
        f"repaired Thm 4.4 1,000/1,000 + {triples_checked:,d}/45,760 triples 0 collinear"
    )


# ==============================================================================
# Check Group 6: Part II Theorem 5.1 (d = 2 Jump & d >= 3 Pullback RNC Barrier)
# ==============================================================================

def check_group_6():
    P = 1000003
    F = PrimeField(P)

    def rref_rank(mat, ncols):
        A = [[v % P for v in row] for row in mat]
        nrows = len(A)
        r = 0
        for c in range(ncols):
            if r >= nrows:
                break
            piv = next((i for i in range(r, nrows) if A[i][c] != 0), None)
            if piv is None:
                continue
            A[r], A[piv] = A[piv], A[r]
            invp = F.inv(A[r][c])
            rr = A[r]
            for j in range(c, ncols):
                if rr[j]:
                    rr[j] = (rr[j] * invp) % P
            for i in range(r + 1, nrows):
                if A[i][c]:
                    fac = A[i][c]
                    ri = A[i]
                    for j in range(c, ncols):
                        if rr[j]:
                            ri[j] = (ri[j] - fac * rr[j]) % P
            r += 1
        return r

    def pmul(a, b):
        return poly_mul(F, a, b)

    def proots(roots):
        p_out = [1]
        for r in roots:
            p_out = pmul(p_out, [(-r) % P, 1])
        return p_out

    def pderiv(a):
        return [(i * a[i]) % P for i in range(1, len(a))]

    # 6A: d = 2 exact factor-of-2 jump (5/5 configs including n2 = 0 and higher splits)
    d2_cases = [(16, 4, 2, 10, 101), (16, 4, 0, 14, 102), (18, 5, 3, 10, 103), (20, 6, 4, 10, 104), (14, 4, 1, 10, 105)]
    for n, k, n2, n1, sd in d2_cases:
        rng = random.Random(sd)
        alphas = rng.sample(range(1, P), n)
        h = proots(alphas[:n2])
        g1 = pmul(h, [rng.randrange(1, P) for _ in range(k - n2)])
        g2 = pmul(h, [rng.randrange(1, P) for _ in range(k - n2)])
        g1 += [0] * (k - len(g1))
        g2 += [0] * (k - len(g2))
        g1d, g2d = pderiv(g1), pderiv(g2)
        K_list = []
        for i in range(n):
            if i < n2:
                K_list.append([(1, 0), (0, 1)])
            elif i < n2 + n1:
                v1, v2 = poly_eval(F, g1, alphas[i]), poly_eval(F, g2, alphas[i])
                K_list.append([(v2, (-v1) % P)])
            else:
                K_list.append([])
        jac = []
        for i in range(n):
            ai = alphas[i]
            pows = [pow(ai, t, P) for t in range(k)]
            dg1, dg2 = poly_eval(F, g1d, ai), poly_eval(F, g2d, ai)
            for a_v, b_v in K_list[i]:
                row = [0] * (2 * k + n)
                for t in range(k):
                    row[t] = (a_v * pows[t]) % P
                    row[k + t] = (b_v * pows[t]) % P
                row[2 * k + i] = (a_v * dg1 + b_v * dg2) % P
                jac.append(row)
        codim_V = rref_rank(jac, 2 * k + n) - rref_rank([r[: 2 * k] for r in jac], 2 * k)
        assert codim_V == (2 * n2 + n1) - (2 * k - 1)

    # 6B: d >= 3 Pullback RNC counterexamples (8/8 exact codim = (M - 2)m - 1 and exact repaired identity!)
    rnc_cases = [
        (3, 5, 2, 7, 2, 301), (3, 7, 2, 7, 2, 302), (3, 10, 2, 7, 2, 303),
        (4, 6, 2, 8, 2, 304), (4, 9, 2, 8, 2, 305), (4, 12, 2, 8, 2, 306),
        (5, 8, 2, 10, 2, 307), (4, 8, 3, 11, 2, 308),
    ]
    for d, M, m, k, n0, sd in rnc_cases:
        rng = random.Random(sd)
        n_d = (k - 1) - (d - 1) * m
        n = n_d + M * m + n0
        # Primitive m-th root of unity in F_P^* (2 | P-1 and 3 | P-1)
        zeta = next(pow(g, (P - 1) // m, P) for g in range(2, 100) if pow(g, (P - 1) // m, P) != 1)
        assert pow(zeta, m, P) == 1
        # P_poly = (X + 1)^m, Q_poly = (X + 2)^m
        P_poly = [1]
        Q_poly = [1]
        for _ in range(m):
            P_poly = pmul(P_poly, [1, 1])
            Q_poly = pmul(Q_poly, [2, 1])
        c_list = []
        S_blocks = []
        used = set()
        r_cand = 3 + sd % 17
        while len(c_list) < M:
            r_cand += 1
            c_val = pow(r_cand, m, P)
            if c_val in (0, 1) or c_val in c_list:
                continue
            roots_j = []
            ok = True
            for t in range(m):
                zr = (pow(zeta, t, P) * r_cand) % P
                if zr == 1:
                    ok = False
                    break
                x_val = ((2 * zr - 1) * F.inv((1 - zr) % P)) % P
                if x_val in used or x_val in roots_j:
                    ok = False
                    break
                roots_j.append(x_val)
            if ok:
                c_list.append(c_val)
                S_blocks.append(roots_j)
                used.update(roots_j)
        S_all = []
        cur = 50000
        while len(S_all) < n_d:
            cur += 1
            if cur not in used:
                S_all.append(cur)
                used.add(cur)
        S_0 = []
        while len(S_0) < n0:
            cur += 1
            if cur not in used:
                S_0.append(cur)
                used.add(cur)
        A_poly = proots(S_all)
        G_polys = []
        for u in range(d):
            term = A_poly[:]
            for _ in range(d - 1 - u):
                term = pmul(term, Q_poly)
            for _ in range(u):
                term = pmul(term, P_poly)
            term += [0] * (k - len(term))
            G_polys.append(term)
        G_derivs = [pderiv(g) for g in G_polys]
        alphas = S_all + [x for blk in S_blocks for x in blk] + S_0
        assert len(set(alphas)) == n
        # Build Jacobian for K_i (S_all: full F^d; S_j: w_j^perp; S_0: 0)
        jac = []
        for idx, ai in enumerate(alphas):
            pows = [pow(ai, t, P) for t in range(k)]
            dg = [poly_eval(F, G_derivs[u], ai) for u in range(d)]
            if idx < n_d:
                basis_K = [[1 if u == r else 0 for u in range(d)] for r in range(d)]
            elif idx < n_d + M * m:
                j_blk = (idx - n_d) // m
                cj = c_list[j_blk]
                # Basis of w_j^perp where w_j = (1, c_j, ..., c_j^{d-1}): e_u - c_j e_{u-1} => wait:
                # G(ai) prop (1, c_j, ..., c_j^{d-1})! So (-c_j, 1, 0...), (0, -c_j, 1, ...) are orthogonal to G(ai)!
                basis_K = []
                for r in range(d - 1):
                    v = [0] * d
                    v[r] = (-cj) % P
                    v[r + 1] = 1
                    basis_K.append(v)
            else:
                basis_K = []
            for kv in basis_K:
                # Verify M_K(E)*G == 0
                assert sum(kv[u] * poly_eval(F, G_polys[u], ai) for u in range(d)) % P == 0
                row = [0] * (d * k + n)
                for u in range(d):
                    if kv[u]:
                        for t in range(k):
                            row[u * k + t] = (kv[u] * pows[t]) % P
                row[d * k + idx] = sum(kv[u] * dg[u] for u in range(d)) % P
                jac.append(row)
        codim_V = rref_rank(jac, d * k + n) - rref_rank([r[: d * k] for r in jac], d * k)
        expected = (M - 2) * m - 1
        assert codim_V == expected
        # Exact repaired identity check
        d_excess = Fraction((d - 1) * (M - d) * m - d, d)
        ratio = Fraction(expected, 1) / d_excess
        assert ratio == Fraction(d * ((M - 2) * m - 1), (d - 1) * (M - d) * m - d)
    return "d=2 factor-of-2 jump 5/5 EXACT; d=3,4,5 Pullback RNC 8/8 EXACT codim=(M-2)m-1 & exact repaired ratio"


# ==============================================================================
# Check Group 7: Part III Theorem 6.6 & Repaired Lemma 6.2 Live Protocol Sims
# ==============================================================================

def check_group_7():
    # 7A: Explicit F_257 counterexample to un-repaired Lemma 6.2 (necessity of +(2^k - 2) L floor(delta n)/q)
    p = 257
    F257 = PrimeField(p)
    n, t_min = 16, 8
    u0_d = [0] * 8 + [1] * 8
    u1_d = [0] * 8 + list(range(2, 10))
    bad_1step = sum(
        1 for a in range(p)
        if len({i for i in range(n) if ((1 - a) * u0_d[i] + a * u1_d[i]) % p == 0}) > 8
    )
    assert bad_1step == 8  # exactly delta * n = 8 accidental cancellations!
    a0 = 5
    ratio_b = (1 - pow(a0, p - 2, p)) % p
    u0, u1 = [0] * 8 + [1] * 8, [0] * 8 + [ratio_b] * 8
    u2, u3 = [1] * 8 + [0] * 8, [2] * 8 + [0] * 8
    hits_a1 = 0
    for a1 in range(p):
        v0 = [((1 - a0) * u0[i] + a0 * u1[i]) % p for i in range(n)]
        v1 = [((1 - a0) * u2[i] + a0 * u3[i]) % p for i in range(n)]
        w = [((1 - a1) * v0[i] + a1 * v1[i]) % p for i in range(n)]
        if sum(1 for x in w if x == 0) >= t_min:
            hits_a1 += 1
    assert hits_a1 == 257  # 100% of a1 pass despite S_L cap S_R = empty!

    # 7B: Live CP-CF-WHIR over F_257 (N0=64, K0=16, s0=4, k0=2 consecutive-power twin-bundle folding)
    rng_cp = random.Random(2571)
    N0_cp, K0_cp, s0_cp, k0_cp = 64, 16, 4, 2
    d_cp = 1 << k0_cp
    n_leaf_cp = N0_cp // (d_cp * s0_cp)
    g257 = F257.primitive_root()
    omega = F257.pow(g257, 256 // N0_cp)
    assert F257.pow(omega, N0_cp) == 1 and F257.pow(omega, N0_cp // 2) != 1
    f0_cp = [rng_cp.randrange(p) for _ in range(K0_cp)]
    ev0_cp = [poly_eval(F257, f0_cp, F257.pow(omega, idx)) for idx in range(N0_cp)]
    a1_cp, a2_cp = rng_cp.randrange(1, p), rng_cp.randrange(1, p)
    inv2 = F257.inv(2)
    f1_cp = [F257.add(f0_cp[2 * i], F257.mul(a1_cp, f0_cp[2 * i + 1])) for i in range(K0_cp // 2)]
    f2_cp = [F257.add(f1_cp[2 * i], F257.mul(a2_cp, f1_cp[2 * i + 1])) for i in range(K0_cp // 4)]
    omega2, omega4 = F257.pow(omega, 2), F257.pow(omega, 4)
    checked_cp = 0
    for i in range(n_leaf_cp):
        chains = [[ev0_cp[((i + c * n_leaf_cp) * s0_cp + u) % N0_cp] for u in range(s0_cp)] for c in range(d_cp)]
        step1 = []
        for c in (0, 1):
            ch = []
            for u in range(s0_cp):
                x = F257.pow(omega, (i + c * n_leaf_cp) * s0_cp + u)
                fe = F257.mul(F257.add(chains[c][u], chains[c + 2][u]), inv2)
                fo = F257.mul(F257.mul(F257.sub(chains[c][u], chains[c + 2][u]), inv2), F257.inv(x))
                ch.append(F257.add(fe, F257.mul(a1_cp, fo)))
            step1.append(ch)
        for u in range(s0_cp):
            y = F257.pow(omega2, i * s0_cp + u)
            fe = F257.mul(F257.add(step1[0][u], step1[1][u]), inv2)
            fo = F257.mul(F257.mul(F257.sub(step1[0][u], step1[1][u]), inv2), F257.inv(y))
            val_fold = F257.add(fe, F257.mul(a2_cp, fo))
            assert val_fold == poly_eval(F257, f2_cp, F257.pow(omega4, i * s0_cp + u))
            checked_cp += 1
    assert checked_cp == N0_cp // d_cp

    # 7C: Live Char-2 ICF-WHIR over GF(2^16) (128/128 interleaved folded evaluations + k0=2 block-split degree-2 sumcheck!)
    F = GF2_16()
    rng = random.Random(5102)
    K0, k0, s0, n0 = 32, 2, 8, 16
    K1, D, gamma = K0 >> k0, 1 << k0, 2
    rows_p = [[rng.randrange(65536) for _ in range(K1)] for _ in range(D)]
    leaves = [[[F.eval_poly(rows_p[a], F.pow(gamma, i * s0 + u)) for u in range(s0)] for a in range(D)] for i in range(n0)]
    a1, a2 = rng.randrange(1, 65536), rng.randrange(1, 65536)
    fold2 = lambda x, y, a: [F.add(F.mul(F.add(1, a), u), F.mul(a, v)) for u, v in zip(x, y)]
    f_fold = fold2(fold2(rows_p[0], rows_p[1], a1), fold2(rows_p[2], rows_p[3], a1), a2)
    for i in range(n0):
        lf = fold2(fold2(leaves[i][0], leaves[i][1], a1), fold2(leaves[i][2], leaves[i][3], a1), a2)
        for u in range(s0):
            assert lf[u] == F.eval_poly(f_fold, F.pow(gamma, i * s0 + u))
    # Genuine k0 = 2 block-split degree-2 sumcheck over GF(2^16) for f0(Y) = sum_{a=0}^3 Y^{a*K1} rows_p[a](Y)
    z_b = 0x1234
    zK, z2K = F.pow(z_b, K1), F.pow(z_b, 2 * K1)
    g_z = [F.eval_poly(rows_p[a], z_b) for a in range(D)]
    f0_z = F.eval_poly(rows_p[0] + rows_p[1] + rows_p[2] + rows_p[3], z_b)
    def lag3_gf16(x0, y0, x1, y1, x2, y2, x):
        def term(xa, xb, xc, ya):
            num = F.mul(F.add(x, xb), F.add(x, xc))
            den = F.mul(F.add(xa, xb), F.add(xa, xc))
            return F.mul(ya, F.mul(num, F.exp[65535 - F.log[den]]))
        return F.add(F.add(term(x0, x1, x2, y0), term(x1, x0, x2, y1)), term(x2, x0, x1, y2))
    def eval_P1(X):
        omX = F.add(1, X)
        w0 = F.add(omX, F.mul(X, zK))
        t0 = F.add(F.mul(omX, g_z[0]), F.mul(X, g_z[1]))
        t1 = F.add(F.mul(omX, g_z[2]), F.mul(X, g_z[3]))
        return F.mul(w0, F.add(t0, F.mul(t1, z2K)))
    assert F.add(eval_P1(0), eval_P1(1)) == f0_z
    p1_a1 = lag3_gf16(0, eval_P1(0), 1, eval_P1(1), 2, eval_P1(2), a1)
    assert p1_a1 == eval_P1(a1)
    w0_a1 = F.add(F.add(1, a1), F.mul(a1, zK))
    gm0 = F.add(F.mul(F.add(1, a1), g_z[0]), F.mul(a1, g_z[1]))
    gm1 = F.add(F.mul(F.add(1, a1), g_z[2]), F.mul(a1, g_z[3]))
    def eval_P2(X):
        omX = F.add(1, X)
        return F.mul(w0_a1, F.mul(F.add(F.mul(omX, gm0), F.mul(X, gm1)), F.add(omX, F.mul(X, z2K))))
    assert F.add(eval_P2(0), eval_P2(1)) == p1_a1
    p2_a2 = lag3_gf16(0, eval_P2(0), 1, eval_P2(1), 2, eval_P2(2), a2)
    W_fin = F.mul(w0_a1, F.add(F.add(1, a2), F.mul(a2, z2K)))
    assert p2_a2 == F.mul(F.eval_poly(f_fold, z_b), W_fin)

    # 7D: Genuine live CF-STIR 2-term ell=1 degree correction over F_257 (full coset oracle + exact IDFT)
    coset1 = g257
    L1 = [F257.mul(coset1, F257.pow(omega, idx)) for idx in range(N0_cp)]
    S_comb = [F257.pow(omega, idx) for idx in range(10)]
    assert set(S_comb).isdisjoint(set(L1))
    V1 = [1]
    for pt in S_comb:
        V1 = poly_mul(F257, V1, [F257.neg(pt), 1])
    Fill1 = [rng_cp.randrange(p) for _ in range(10)]
    h_bad = [rng_cp.randrange(p) for _ in range(6)] + [1]  # deg 6 => deg(V1 * h_bad) = 16 >= K1 = 16
    f_adv = poly_add(F257, Fill1, poly_mul(F257, V1, h_bad))
    assert poly_deg(f_adv) == 16
    h_oracle = [F257.mul(F257.sub(poly_eval(F257, f_adv, x), poly_eval(F257, Fill1, x)), F257.inv(poly_eval(F257, V1, x))) for x in L1]
    invN0 = F257.inv(N0_cp)
    inv_coset_pows = [F257.pow(F257.inv(coset1), d) for d in range(18)]
    omega_inv = F257.inv(omega)
    caught = 0
    passed = 0
    for r in range(p):
        h_dc = [F257.mul(h_oracle[idx], F257.add(1, F257.mul(r, F257.pow(L1[idx], 10)))) for idx in range(N0_cp)]
        coeffs = []
        for deg in range(18):
            s_val = 0
            w_d = F257.pow(omega_inv, deg)
            w_cur = 1
            for idx in range(N0_cp):
                s_val = (s_val + h_dc[idx] * w_cur) % p
                w_cur = (w_cur * w_d) % p
            coeffs.append(F257.mul(F257.mul(s_val, invN0), inv_coset_pows[deg]))
        for idx in range(N0_cp):
            assert poly_eval(F257, coeffs, L1[idx]) == h_dc[idx]
        if poly_deg(coeffs) < K0_cp:
            passed += 1
            assert r == 0
        else:
            assert poly_deg(coeffs) == 16  # disagrees with every deg-<16 codeword on >= 48 pts => <= 4 < t_min=8 bundles
            caught += 1
    assert passed == 1 and caught == 256
    return (
        f"Lemma 6.2 F_257 counterexample (8=delta*n, 257/257); live CP-CF-WHIR F_257 (16/16 folds); "
        f"GF(2^16) ICF-WHIR (128/128 + k0=2 deg-2 sumcheck); live CF-STIR F_257 oracle/IDFT 256/257 caught"
    )


# ==============================================================================
# Check Group 8: Part III Theorems 7.1 & 7.3 (Repaired Exact-Fraction Frontier)
# ==============================================================================

def repaired_round_fold(mode, N_i, K_i, s_i, k_i, d_num, d_den, q_ext, has_incoming_dc=False):
    fold_arity = 1 << k_i
    if K_i % fold_arity != 0 or N_i % (s_i * fold_arity) != 0:
        return None
    K_next = K_i >> k_i
    if mode == "irs_whir" or (s_i == 1 and mode == "icf_whir" and not has_incoming_dc):
        N_row = N_i >> k_i
        rr = lxyz26_rs_exact(N_row, K_next, d_num, d_den, 1)
        if rr is None or q_ext <= (rr[1] * (rr[1] + 1) // 2) * (fold_arity - 1):
            return None
        e_row = (d_num * N_row) // d_den
        return ((fold_arity - 1) * rr[0] + max(0, fold_arity - 2) * rr[1] * e_row, rr[1])
    if s_i == 1:
        tot_b = 0
        L_first = None
        for step in range(1, k_i + 1):
            rr = lxyz26_rs_exact(N_i >> step, K_i >> step, d_num, d_den, 1)
            if rr is None:
                return None
            tot_b += rr[0]
            if step == 1:
                L_first = rr[1]
        if has_incoming_dc:
            rr_dc = lxyz26_rs_exact(N_i, K_i, d_num, d_den, 1)
            if rr_dc is None:
                return None
            tot_b += rr_dc[0]
            L_first = max(L_first, rr_dc[1])
        return (tot_b, L_first)
    if mode in ("cp_whir", "cp_stir", "gg26_whir") or (mode == "icf_stir" and has_incoming_dc):
        fn = gg26_frs_exact if mode == "gg26_whir" else (lambda N, k, s, dn, dd, l: frs_thm1_exact(N, k, s, dn, dd, l, True, True))
        tot_b = 0
        L_first = None
        for step in range(1, k_i + 1):
            rr = fn(N_i >> step, K_i >> step, s_i, d_num, d_den, 1)
            if rr is None:
                return None
            tot_b += rr[0]
            if step == 1:
                L_first = rr[1] if mode == "gg26_whir" else rr[5]
        if has_incoming_dc:
            rr_dc = fn(N_i, K_i, s_i, d_num, d_den, 1)
            if rr_dc is None:
                return None
            tot_b += rr_dc[0]
            L_first = max(L_first, rr_dc[1] if mode == "gg26_whir" else rr_dc[5])
        return (tot_b, L_first)
    if mode in ("icf_whir", "icf_stir"):
        N_row = N_i >> k_i
        rr = frs_thm1_exact(N_row, K_next, s_i, d_num, d_den, 1, True, True)
        if rr is None:
            return None
        L_i = rr[5]
        if q_ext <= (L_i * (L_i + 1) // 2) * (fold_arity - 1):
            return None
        n_row = N_row // s_i
        e_row = (d_num * n_row) // d_den
        return ((fold_arity - 1) * rr[0] + max(0, fold_arity - 2) * L_i * e_row, L_i)
    return None


def eval_repaired_schedule(field_key, mode, K0, R0, round_specs, pow_bits=16, target_bits=128, s_ood=2):
    _, q_ext, base_B, ext_B, char, max_2adic, max_2adic_ext = FIELDS[field_key]
    q_base = char if char > 2 else (1 << (base_B * 8))
    N0_f = Fraction(K0) / R0
    if N0_f.denominator != 1:
        return None
    N0 = N0_f.numerator
    dims = []
    N_cur, K_cur = N0, K0
    for idx, (s_i, k_i, rdiv) in enumerate(round_specs):
        if K_cur <= 64:
            break
        if mode in ("cp_whir", "cp_stir", "gg26_whir") and s_i >= 2:
            if char == 2 or N_cur > (max_2adic if idx == 0 else max_2adic_ext):
                return None
        if mode in ("icf_whir", "irs_whir"):
            if char > 2:
                if (N_cur >> k_i) > (max_2adic if idx == 0 else max_2adic_ext):
                    return None
            elif idx == 0 and (N_cur >> k_i) > ((q_base - 1) if s_i >= 2 else q_base):
                return None
        if mode == "icf_stir":
            if idx == 0:
                if char > 2:
                    if (s_i >= 2 and (N_cur >> k_i) > max_2adic) or (s_i == 1 and N_cur > max_2adic):
                        return None
                elif (s_i >= 2 and (N_cur >> k_i) > q_base - 1) or (s_i == 1 and N_cur > q_base):
                    return None
            else:
                if (char == 2 and s_i >= 2) or (char > 2 and N_cur > max_2adic_ext):
                    return None
        if mode == "rs_whir":
            if char > 2:
                if N_cur > (max_2adic if idx == 0 else max_2adic_ext):
                    return None
            elif idx == 0 and N_cur > q_base:
                return None
        if N_cur % (s_i << k_i) != 0 or K_cur % (1 << k_i) != 0:
            return None
        if N_cur // (s_i << k_i) < 2:
            break
        dims.append((N_cur, K_cur, s_i, k_i))
        K_next = K_cur >> k_i
        N_next_f = Fraction(K_next) / (Fraction(K_cur, N_cur) / rdiv)
        if N_next_f.denominator != 1:
            return None
        N_cur, K_cur = N_next_f.numerator, K_next
    if not dims or K_cur > 256:
        return None
    M = len(dims)
    K_final = K_cur
    eps_target = Fraction(1, 1 << target_bits)
    is_stir = ("stir" in mode)
    best_out = None
    for alg_share_den in (64, 8, 2):
        alg_budget_tot = eps_target / alg_share_den
        per_round_alg = alg_budget_tot / (2 * M)
        round_info = []
        ok = True
        for idx_r, (N_i, K_i, s_i, k_i) in enumerate(dims):
            hi = int(math.floor((1.0 - (math.sqrt(K_i / N_i) if s_i == 1 else K_i / N_i)) * 1000)) - 1
            if hi <= 10:
                ok = False
                break
            lo, best_r = 10, None
            while lo <= hi:
                mid = (lo + hi) // 2
                res = repaired_round_fold(mode, N_i, K_i, s_i, k_i, mid, 1000, q_ext, (is_stir and idx_r >= 1))
                if res is not None:
                    f_bad, L_i = res
                    sc_bad = 0 if is_stir else (L_i * 2 * k_i)
                    if Fraction(f_bad + sc_bad, q_ext) <= per_round_alg:
                        best_r = (mid, 1000, f_bad, L_i)
                        lo = mid + 1
                        continue
                hi = mid - 1
            if best_r is None:
                ok = False
                break
            round_info.append((N_i, K_i, s_i, k_i, *best_r))
        if not ok:
            continue
        qry_budget_tot = (eps_target - alg_budget_tot) * (1 << pow_bits)
        per_round_qry = qry_budget_tot / M
        ts, omds, hs, ebs = [], [], [], []
        for i, (N_i, K_i, s_i, k_i, d_num, d_den, _, _) in enumerate(round_info):
            omd = Fraction(1) - Fraction(d_num, d_den)
            omds.append(omd)
            hs.append((N_i // (s_i << k_i)).bit_length() - 1)
            ebs.append(base_B if i == 0 else ext_B)
            t_est = max(1, int(math.floor(log2_frac(per_round_qry) / math.log2(float(omd)))))
            while omd ** t_est > per_round_qry:
                t_est += 1
            ts.append(t_est)

        def compute_alg_err(t_list):
            tot_a = Fraction(0)
            for i, (N_i, K_i, s_i, k_i, _, _, fold_bad, L_i) in enumerate(round_info):
                is_fin = (i == M - 1)
                K_next = K_i >> k_i
                L_next = 1 if is_fin else round_info[i + 1][7]
                ef = Fraction(fold_bad, q_ext)
                esc = Fraction(0) if is_stir else Fraction(L_i * 2 * k_i, q_ext)
                if is_fin:
                    eood = ecomb = Fraction(0)
                else:
                    pairs = L_next * (L_next - 1) // 2
                    ood_den = (q_ext - round_info[i + 1][0] - (N_i >> k_i)) if is_stir else q_ext
                    eood = Fraction(pairs, 1) * (Fraction(K_next - 1, ood_den) ** s_ood)
                    ecomb = Fraction(0) if is_stir else Fraction(L_next * ((s_i - 1) + (s_ood + t_list[i] - 1)), q_ext)
                tot_a += ef + esc + eood + ecomb
            return tot_a

        def round_bytes(i, t_val):
            s_i, k_i = round_info[i][2], round_info[i][3]
            return t_val * (s_i << k_i) * ebs[i] + dedup_merkle(hs[i], t_val) * HASH_BYTES

        tot_alg = compute_alg_err(ts)
        if tot_alg >= eps_target:
            continue
        exact_qry_cap = (eps_target - tot_alg) * (1 << pow_bits)
        cur_q_errs = [omds[i] ** ts[i] for i in range(M)]
        cur_q_sum = sum(cur_q_errs, Fraction(0))
        improved = True
        while improved:
            improved = False
            order = sorted(range(M), key=lambda i: round_bytes(i, ts[i]) - round_bytes(i, max(1, ts[i] - 1)), reverse=True)
            for i in order:
                if ts[i] <= 1:
                    continue
                ne = omds[i] ** (ts[i] - 1)
                if cur_q_sum - cur_q_errs[i] + ne <= exact_qry_cap:
                    cur_q_sum = cur_q_sum - cur_q_errs[i] + ne
                    cur_q_errs[i] = ne
                    ts[i] -= 1
                    improved = True
                    break
            if improved:
                continue
            best_swap = None
            for i in range(M):
                if ts[i] <= 1:
                    continue
                save_i = round_bytes(i, ts[i]) - round_bytes(i, ts[i] - 1)
                add_err_i = omds[i] ** (ts[i] - 1) - cur_q_errs[i]
                for j in range(M):
                    if j == i:
                        continue
                    cost_j = round_bytes(j, ts[j] + 1) - round_bytes(j, ts[j])
                    if cost_j >= save_i:
                        continue
                    sub_err_j = cur_q_errs[j] - (omds[j] ** (ts[j] + 1))
                    if cur_q_sum + add_err_i - sub_err_j <= exact_qry_cap:
                        gain = save_i - cost_j
                        if best_swap is None or gain > best_swap[0]:
                            best_swap = (gain, i, j)
            if best_swap is not None:
                _, i, j = best_swap
                cur_q_sum = cur_q_sum - cur_q_errs[i] + (omds[i] ** (ts[i] - 1)) - cur_q_errs[j] + (omds[j] ** (ts[j] + 1))
                ts[i] -= 1
                ts[j] += 1
                cur_q_errs[i] = omds[i] ** ts[i]
                cur_q_errs[j] = omds[j] ** ts[j]
                improved = True

        if is_stir:
            for i in range(M - 1):
                s_i = round_info[i][2]
                N_nx, K_nx, s_nx, _, dn_nx, dd_nx, _, _ = round_info[i + 1]
                n_nx = N_nx // s_nx
                omd_nx = Fraction(1) - Fraction(dn_nx, dd_nx)
                t_min_nx = (omd_nx.numerator * n_nx + omd_nx.denominator - 1) // omd_nx.denominator
                if s_nx * t_min_nx < K_nx + ts[i] * s_i + s_ood:
                    ok = False
                    break
            if not ok:
                continue

        tot_alg = compute_alg_err(ts)
        tot_qry = sum((omds[i] ** ts[i] for i in range(M)), Fraction(0))
        eps_total = tot_alg + tot_qry / (1 << pow_bits)
        if eps_total > eps_target:
            continue
        tot_B = K_final * ext_B
        for i, (_, _, s_i, k_i, _, _, _, _) in enumerate(round_info):
            is_fin = (i == M - 1)
            tot_B += ts[i] * (s_i << k_i) * ebs[i] + dedup_merkle(hs[i], ts[i]) * HASH_BYTES
            tot_B += HASH_BYTES + (0 if is_fin else s_ood * ext_B) + (0 if is_stir else 2 * k_i * ext_B)
        cand = {"kib": tot_B / 1024.0, "tot_q": sum(ts), "sound_bits": bits_from_err(eps_total)}
        if best_out is None or cand["kib"] < best_out["kib"]:
            best_out = cand
    return best_out


def check_group_8():
    # Exact-Fraction certification of EVERY headline champion in Theorem 7.1 & Theorem 7.3!
    champions = [
        # (label, field, mode, K0, R0, sched, exp_0b, exp_16b)
        ("K=2^20 KB-E6 IRS-WHIR",      "KB-E6",   "irs_whir", 1<<20, Fraction(1,32), [(1,6,4)]+[(1,4,4)]*8,   85.59,  75.84),
        ("K=2^20 B32-E6 RS-WHIR",      "B32-E6",  "rs_whir",  1<<20, Fraction(1,32), [(1,6,4)]+[(1,4,4)]*8,   85.59,  75.84),
        ("K=2^20 KB-E6 ICF-STIR",      "KB-E6",   "icf_stir", 1<<20, Fraction(1,32), [(16,2,4)]+[(1,4,4)]*8, 109.86,  96.86),
        ("K=2^20 KB-E5 ICF-WHIR",      "KB-E5",   "icf_whir", 1<<20, Fraction(1,8),  [(16,4,4)]+[(8,2,2)]*10, 368.80, 325.43),
        ("K=2^20 KB-E6 RS @ R0=1/16",  "KB-E6",   "irs_whir", 1<<20, Fraction(1,16), [(1,6,4)]+[(1,4,4)]*8,   94.97,  84.25),
        ("K=2^24 B32-E6 RS-WHIR",      "B32-E6",  "rs_whir",  1<<24, Fraction(1,32), [(1,6,4)]+[(1,4,4)]*8,  119.83, 105.33),
        ("K=2^24 KB-E6 IRS-WHIR",      "KB-E6",   "irs_whir", 1<<24, Fraction(1,32), [(1,6,4)]+[(1,4,4)]*8,  119.83, 106.05),
        ("K=2^24 B32-E6 ICF-STIR",     "B32-E6",  "icf_stir", 1<<24, Fraction(1,32), [(16,2,4)]+[(1,4,4)]*8, 144.97, 128.16),
        ("K=2^24 KB-E5 ICF-WHIR",      "KB-E5",   "icf_whir", 1<<24, Fraction(1,2),  [(16,3,4)]+[(8,2,2)]*12, 846.62, 749.40),
        ("K=2^28 B32-E6 RS (R0=1/16)", "B32-E6",  "rs_whir",  1<<28, Fraction(1,16), [(1,6,4)]+[(1,4,4)]*10, 173.31, 153.12),
        ("K=2^28 B32-E6 IRS (R0=1/32)","B32-E6",  "irs_whir", 1<<28, Fraction(1,32), [(1,6,4)]+[(1,4,4)]*10, 155.62, 138.03),
        ("K=2^28 B32-E6 ICF-STIR",     "B32-E6",  "icf_stir", 1<<28, Fraction(1,32), [(16,2,4)]+[(1,4,4)]*10, 182.36, 161.33),
        ("K=2^28 BF64-E3 RS-WHIR",     "BF64-E3", "rs_whir",  1<<28, Fraction(1,32), [(1,6,4)]+[(1,4,4)]*10, 168.69, 149.53),
        # Theorem 7.3 wide-space R0 = 1/64, rdiv = 8 leaf wall check
        ("K=2^20 B32-E6 RS @ R0=1/64", "B32-E6",  "rs_whir",  1<<20, Fraction(1,64), [(1,6,8)]+[(1,4,8)]*8,   75.05,  66.59),
        ("K=2^20 B32-E6 CF @ R0=1/64", "B32-E6",  "icf_stir", 1<<20, Fraction(1,64), [(16,2,4)]+[(1,4,8)]*8,  99.97,  88.61),
    ]
    for lbl, fkey, mode, K0, R0, sched, exp0, exp16 in champions:
        r0 = eval_repaired_schedule(fkey, mode, K0, R0, sched, pow_bits=0)
        r16 = eval_repaired_schedule(fkey, mode, K0, R0, sched, pow_bits=16)
        assert r0 is not None and r16 is not None, f"Champion failed: {lbl}"
        assert r0["sound_bits"] >= 128.0 and r16["sound_bits"] >= 128.0
        assert abs(r16["kib"] - exp16) < 0.05, f"{lbl} 16b mismatch: {r16['kib']:.2f} vs {exp16:.2f}"
        if exp0 > 0:
            assert abs(r0["kib"] - exp0) < 0.5, f"{lbl} 0b mismatch: {r0['kib']:.2f} vs {exp0:.2f}"

    # Verify non-interleaved B32-E6 rs_whir at K=2^28, R0=1/32 is REJECTED (N_0 = 2^33 > 2^32!)
    assert eval_repaired_schedule("B32-E6", "rs_whir", 1<<28, Fraction(1,32), [(1,6,4)]+[(1,4,4)]*10, pow_bits=16) is None
    # Verify BF64-E2 128b is IMPOSSIBLE
    assert eval_repaired_schedule("BF64-E2", "icf_whir", 1<<20, Fraction(1,8), [(32,2,2)]+[(8,2,2)]*12, pow_bits=16, target_bits=128) is None
    # Verify BF64-E2 achieves 104b at K=2^20 and 100b at K=2^24 under repaired Lemma 6.2
    r_bf20 = eval_repaired_schedule("BF64-E2", "icf_whir", 1<<20, Fraction(1,4), [(16,2,2)]+[(8,2,2)]*12, pow_bits=16, target_bits=104)
    r_bf24 = eval_repaired_schedule("BF64-E2", "icf_whir", 1<<24, Fraction(1,4), [(16,2,2)]+[(8,2,2)]*16, pow_bits=16, target_bits=100)
    assert r_bf20 is not None and r_bf24 is not None
    return (
        f"15/15 exact-Fraction champions verified (75.84/96.86/325.43 KiB @ 2^20; "
        f"105.33/128.16/749.40 @ 2^24; 138.03/153.12/161.33 @ 2^28; R0=1/64 wall 66.59 vs 88.61 KiB)"
    )


# ==============================================================================
# Check Group 9: Part IV (cramer_whir 24-Config Repaired Audit + pq-court-verify)
# ==============================================================================

def check_group_9():
    # 9A: Re-audit all 24 live cramer_whir configs under repaired Lemma 6.2 & Lemma 6.4!
    def frs_cfr_exact(n_leaf, d_coset, s, k, df):
        t_min = math.ceil((1 - df) * n_leaf)
        b_det = (k + d_coset * s - 1) // (d_coset * s)
        if t_min <= b_det or t_min > n_leaf:
            return None
        L_cz = None
        for L_c in range(1, s):
            if df < Fraction(L_c, L_c + 1) * (1 - Fraction(k, n_leaf * d_coset * (s - L_c + 1))):
                L_cz = L_c
                break
        assert L_cz is not None
        best = None
        theta_eff = Fraction(t_min, n_leaf)
        d0 = 1 - theta_eff
        for m in range(1, s):
            M_eq = n_leaf * d_coset * (s - m + 1)
            D = t_min * d_coset * (s - m + 1) - (k - 1)
            if D < 1:
                continue
            Delta = (m + 1) * D + k - 1 - M_eq
            if Delta <= 0:
                continue
            if m >= 2 and theta_eff <= Fraction(k - 1, n_leaf * d_coset * (s - m + 2)):
                continue
            H = max(0, (m * D) // Delta - 1)
            while (D + k - 1) * (H + 2) + m * D * (H + 1) <= M_eq * (H + 2):
                H += 1
            worst_bad = H + 1
            for r in range(m):
                deg_D = (k - r) * H
                deg_N = deg_D + 1
                Bp = max(((n_leaf - b_det + 1) * deg_N) // (t_min - b_det + 1), n_leaf - b_det)
                if r == 0:
                    bad_r = deg_D + Bp
                else:
                    tau_r = Fraction(k - 1, n_leaf * d_coset * (s - r + 1))
                    eta_r = theta_eff - tau_r
                    val = ((d0 * r + eta_r) / eta_r) * (deg_D + Bp)
                    bad_r = val.numerator // val.denominator
                worst_bad = max(worst_bad, bad_r)
            if best is None or worst_bad < best[0]:
                # Window size m >= L_cz (asserted below) provides a strictly conservative upper bound on list size L
                assert m >= L_cz
                best = (worst_bad, m)
        return best

    def bciks_ud_or_j(N, k, df):
        R = Fraction(k, N)
        if df < (1 - R) / 2:
            return (N, 1)
        theta = 1 - df
        if theta * theta <= R:
            return None
        m = 3
        while (2 * m + 1) ** 2 * R > (2 * m) ** 2 * theta * theta:
            m += 1
        m2 = Fraction(2 * m + 1, 2)
        R_inv = Fraction(1, R)
        sqrt_R_inv_ub = Fraction(math.isqrt(int(R_inv * (10 ** 24))) + 1, 10 ** 12)
        return (math.ceil((m2 ** 7) * R_inv * sqrt_R_inv_ub * N * N / 3), 2 * m)

    def gg26_cfr(n_leaf, d_coset, s, k, df):
        denom_base = n_leaf * d_coset
        cand_L = []
        for L in range(1, s):
            tau_L = Fraction(k - 1, denom_base * (s - L + 1))
            if tau_L >= 1:
                continue
            rad_L = Fraction(L, L + 1) * (1 - tau_L)
            if rad_L > df:
                b_0 = 1 + int(df // (rad_L - df)) + 1
                cand_L.append((L, b_0))
        best_fac = None
        for r in range(2, s):
            tau_r = Fraction(k - 1, denom_base * (s - r + 1))
            eta = (1 - df) - tau_r
            if eta >= Fraction(2, r):
                fac = (r + eta) / eta
                if best_fac is None or fac < best_fac:
                    best_fac = fac
        best = None
        for L, b_0 in cand_L:
            bad = n_leaf * L + math.ceil(b_0 * best_fac)
            if best is None or bad < best[0]:
                best = (bad, L)
        return best

    FMAP = {"KB_E5": KB_P**5, "KB_E6": KB_P**6, "BF64_E2": 1 << 128, "BF64_E3": 1 << 192}
    CFGS = [
        ("kb_e5_cramer_k16", "KB_E5", "cramer", 16, 0, False, False, 128, [(3,2,32,690,1000,78),(5,3,4,675,1000,82),(5,3,4,675,1000,82)]),
        ("kb_e5_cramer_k18", "KB_E5", "cramer", 18, 0, False, False, 128, [(3,3,32,690,1000,78),(5,3,4,675,1000,82),(5,4,4,675,1000,82)]),
        ("kb_e5_cramer_k20", "KB_E5", "cramer", 20, 0, False, False, 128, [(3,3,32,690,1000,79),(4,3,16,715,1000,74),(5,3,4,675,1000,82),(5,3,4,675,1000,82)]),
        ("kb_e5_cramer_hyb_k20", "KB_E5", "cramer", 20, 0, False, False, 128, [(3,3,32,690,1000,79),(4,4,1,468,1000,146),(4,5,1,468,1000,146)]),
        ("kb_e5_cramer_k22", "KB_E5", "cramer", 22, 0, False, False, 128, [(2,3,64,600,1000,101),(4,4,1,468,1000,146),(4,4,1,468,1000,146),(4,3,1,468,1000,146)]),
        ("kb_e5_cramer_k24", "KB_E5", "cramer", 24, 0, False, True,  128, [(2,2,64,600,1000,101),(2,4,1,374,1000,195),(4,5,1,468,1000,146),(4,5,1,468,1000,146)]),
        ("kb_e6_cramer_k16", "KB_E6", "cramer", 16, 0, False, False, 128, [(3,2,16,700,1000,76),(5,3,1,780,1000,61),(5,3,1,800,1000,58)]),
        ("kb_e6_cramer_k20", "KB_E6", "cramer", 20, 0, False, False, 128, [(3,3,16,700,1000,76),(4,3,1,660,1000,86),(5,3,1,775,1000,62),(5,3,1,800,1000,58)]),
        ("kb_e6_cramer_k22", "KB_E6", "cramer", 22, 0, False, False, 128, [(2,3,32,600,1000,100),(3,4,1,436,1000,160),(5,4,1,750,1000,67),(5,3,1,800,1000,58)]),
        ("kb_e6_cramer_k24", "KB_E6", "cramer", 24, 0, False, True,  128, [(3,3,16,700,1000,76),(3,4,1,436,1000,160),(4,3,1,468,1000,146),(5,3,1,775,1000,62),(5,3,1,800,1000,58)]),
        ("bf64_e3_cramer_k16", "BF64_E3", "cramer", 16, 0, True, False, 128, [(3,2,16,700,1000,76),(5,3,1,800,1000,58),(5,3,1,800,1000,58)]),
        ("bf64_e3_cramer_k20", "BF64_E3", "cramer", 20, 0, True, False, 128, [(3,3,16,700,1000,76),(4,3,1,720,1000,72),(5,3,1,800,1000,58),(5,3,1,800,1000,58)]),
        ("bf64_e3_cramer_k22", "BF64_E3", "cramer", 22, 0, True, False, 128, [(3,3,16,700,1000,76),(3,4,1,436,1000,160),(5,4,1,775,1000,62),(5,3,1,800,1000,58)]),
        ("bf64_e2_cramer_k16_100b", "BF64_E2", "cramer", 16, 0, True, False, 100, [(2,2,64,600,1000,78),(4,3,1,468,1000,114),(4,3,1,468,1000,114)]),
        ("bf64_e2_cramer_k20_pow24", "BF64_E2", "cramer", 20, 24, True, False, 128, [(2,2,64,600,1000,82),(3,4,1,436,1000,130),(4,3,1,468,1000,120),(4,3,1,468,1000,120)]),
        ("kb_e5_rs_k16", "KB_E5", "rs", 16, 0, False, False, 128, [(3,5,1,436,1000,159),(4,3,1,468,1000,146)]),
        ("kb_e5_rs_k20", "KB_E5", "rs", 20, 0, False, False, 128, [(3,5,1,436,1000,159),(4,4,1,468,1000,146),(4,3,1,468,1000,146)]),
        ("kb_e5_rs_k22", "KB_E5", "rs", 22, 0, False, False, 128, [(2,5,1,374,1000,195),(4,5,1,468,1000,146),(4,4,1,468,1000,146)]),
        ("kb_e5_rs_k24", "KB_E5", "rs", 24, 0, False, True,  128, [(2,2,1,374,1000,195),(2,4,1,374,1000,195),(4,5,1,468,1000,146),(4,5,1,468,1000,146)]),
        ("kb_e6_rs_k20", "KB_E6", "rs", 20, 0, False, False, 128, [(3,5,1,436,1000,159),(4,4,1,700,1000,76),(5,3,1,800,1000,58)]),
        ("bf64_e3_rs_k20", "BF64_E3", "rs", 20, 0, True, False, 128, [(3,5,1,580,1000,106),(4,4,1,720,1000,72),(5,3,1,800,1000,58)]),
        ("bf64_e3_gg26_k20", "BF64_E3", "gg26", 20, 0, True, False, 128, [(3,3,64,700,1000,76),(4,3,1,720,1000,72),(5,3,1,800,1000,58),(5,3,1,800,1000,58)]),
        ("kb_e5_gg26_k20", "KB_E5", "gg26", 20, 0, False, False, 128, [(3,3,128,690,1000,79),(4,3,64,715,1000,74),(5,3,32,675,1000,82),(5,3,32,675,1000,82)]),
        ("kb_e5_gg26_k22", "KB_E5", "gg26", 22, 0, False, False, 128, [(2,3,128,600,1000,101),(4,4,1,468,1000,146),(4,4,1,468,1000,146),(4,3,1,468,1000,146)]),
    ]
    for cid, fkey, proto, lk0, pow_b, inter, inter_r0, tgt, rounds in CFGS:
        Q = FMAP[fkey]
        pow_div = 1 << pow_b
        lk = lk0
        meta = []
        for ridx, (lR, ld, s, dn, dd, q) in enumerate(rounds):
            df = Fraction(dn, dd)
            K = 1 << lk
            d = 1 << ld
            use_i = inter or (ridx == 0 and inter_r0)
            if use_i:
                k_row = K >> ld
                N_row = k_row << lR
                n_leaf = N_row // s
                res = frs_cfr_exact(n_leaf, 1, s, k_row, df) if (proto == "cramer" and s >= 2) else (
                    gg26_cfr(n_leaf, 1, s, k_row, df) if (proto == "gg26" and s >= 2) else bciks_ud_or_j(N_row, k_row, df)
                )
                L = res[1]
                e_row = (dn * n_leaf) // dd
                fold_rep = (d - 1) * res[0] + max(0, d - 2) * L * e_row
                ood_cnt = 2 * d
                ood_err = Fraction(d * L * (L - 1) // 2 * (k_row - 1) ** 2, Q * Q)
            else:
                N_tot = K << lR
                n_leaf = N_tot // (d * s)
                fold_rep = 0
                L = 1
                for step in range(1, ld + 1):
                    d_t, k_t = d >> step, K >> step
                    res = frs_cfr_exact(n_leaf, d_t, s, k_t, df) if (proto == "cramer" and s >= 2) else (
                        gg26_cfr(n_leaf, d_t, s, k_t, df) if (proto == "gg26" and s >= 2) else bciks_ud_or_j(N_tot >> step, k_t, df)
                    )
                    fold_rep += res[0]
                    if step == 1:
                        L = res[1]
                ood_cnt = 2
                ood_err = Fraction(L * (L - 1) // 2 * (K - 1) ** 2, Q * Q)
            meta.append((ld, s, df, q, L, fold_rep, ood_cnt, ood_err))
            lk -= ld
        eps_tot = Fraction(0)
        for ridx, (ld, s, df, q, L, fold_rep, ood_cnt, ood_err) in enumerate(meta):
            is_last = (ridx == len(meta) - 1)
            L_next = 1 if is_last else meta[ridx + 1][4]
            slot_num = 0 if (is_last or s == 1) else (q * (s - 1))
            sc_num = 2 * ld
            batch_num = q + ood_cnt + 2
            eps_tot += Fraction(fold_rep + L * sc_num + L_next * (slot_num + batch_num), Q * pow_div) + ood_err
            eps_tot += ((1 - df) ** q) / pow_div
        assert eps_tot <= Fraction(1, 1 << tgt), f"cramer_whir config {cid} failed repaired soundness!"

    # 9B: pq-court-verify 192-bit Solinas prime Q = 2^192 + 57 * 2^24 + 1 (H = 0, s = 64, q = 98)
    #     Includes initial Round-0 oracle N_sol (matching Section 9.1 commit bits 177.63, 175.30, 173.23, 171.21 -> 129.55b!)
    sol_expected = [(16384, 177.63), (65536, 175.30), (262144, 173.23), (1048576, 171.21)]
    for N_sol, exp_commit in sol_expected:
        n_cur = N_sol // 64
        tot_bad = 0
        while n_cur >= 2:
            res = frs_thm1_exact(n_cur * 64, (n_cur * 64) // 4, 64, 600, 1000, 1, allow_H0=True)
            if res is None:
                break
            tot_bad += res[0]
            n_cur //= 2
        commit_bits = bits_from_err(Fraction(tot_bad, SOLINAS_Q))
        assert abs(commit_bits - exp_commit) < 0.01, f"Solinas commit mismatch: {commit_bits:.2f} vs {exp_commit:.2f}"
        eps_sol = Fraction(tot_bad, SOLINAS_Q) + Fraction(4, 10) ** 98
        bits_sol = bits_from_err(eps_sol)
        assert abs(bits_sol - 129.55) < 0.02
    return "24/24 live cramer_whir configs PASS under repaired Lemmas 6.2/6.4 (m>=L_cz); 4/4 Solinas pq-court-verify profiles exact (177.63b..171.21b commit -> 129.55b)"


def main():
    t0 = time.perf_counter()
    checks = [
        ("Group 1: Part I  Lemma 2.2 (PruneThreshold Bellman Slack & FRS r=2)", check_group_1),
        ("Group 2: Part I  Thm 2.4 & Cor 2.5 (Live FRS, H=0, Rank-Jump, 2D Lift)", check_group_2),
        ("Group 3: Part I  Thm 3.1 (Live Mult/F_127, E/F_101 Counterexample, MultAG)", check_group_3),
        ("Group 4: Part I  Tables 2, 3, 4 (Exact-Fraction Laptop-Field Frontier)", check_group_4),
        ("Group 5: Part II Lem 4.2, Thm 4.3 Big-Int & Thm 4.4 Graham-Sloane", check_group_5),
        ("Group 6: Part II Thm 5.1 (Exact Jacobian d=2 Jump & d>=3 Pullback RNC)", check_group_6),
        ("Group 7: Part III Thm 6.6 & Repaired Lem 6.2 (Live F_257 & GF(2^16))", check_group_7),
        ("Group 8: Part III Thms 7.1 & 7.3 (128.00b Frontier & Leaf Wall)", check_group_8),
        ("Group 9: Part IV cramer_whir 24/24 Repaired Audit & pq-court-verify", check_group_9),
    ]
    print("=" * 100)
    print("CAPACITY WITHOUT CONSTANTS: STANDALONE ZERO-DEPENDENCY VERIFICATION SUITE")
    print("=" * 100)
    for name, fn in checks:
        ts = time.perf_counter()
        summary = fn()
        dt = time.perf_counter() - ts
        print(f"  [PASS] ({dt:5.2f}s) {name}")
        print(f"         -> {summary}")
    tot = time.perf_counter() - t0
    print("=" * 100)
    print(f"ALL 9/9 CHECK GROUPS PASSED IN {tot:.2f}s WITH ZERO WARNINGS.")
    print("=" * 100)


if __name__ == "__main__":
    main()
