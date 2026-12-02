"""Turn the raw per-sphere rows into the tables the paper needs.

Reads the CSV written by `fractionation_experiment.py` and prints, in order:

1. the answer to the central question (fractionated vs single dose of the
   same total), for both removal regimes and both estimators;
2. E vs number of fractions at fixed total dose;
3. the mechanism decomposition (reoxygenation / reactivation / regrowth off);
4. the Q and Ps sweeps;
5. the mandatory controls C2 (null model) and C4 (consistency bounds).

Three estimators are reported, because they answer different questions:

E_exp    expected-survival enrichment over the PRE-TREATMENT cohort. Noise
         free (no Monte Carlo in the scoring), and it already contains every
         dynamic feedback -- reoxygenation, reactivation, the changing
         geometry -- because those change each cell's survival probability.
         What it does NOT contain is the newly born cells.
E_pre    realized CSC fraction after treatment, over the realized CSC
         fraction before. This is `E_exp` plus repopulation, and it is what
         "enrichment" means if the experiment has no untreated control.
E_sham   realized CSC fraction in the treated sphere over the realized CSC
         fraction in the SAME sphere grown untreated for the same number of
         days. This is what flow cytometry actually compares, and it is the
         one to quote, because the untreated sphere also changes its CSC
         fraction as it grows.

Usage:
    python3 -I experiments/analyze_fractionation.py <csv> [<csv> ...]
"""

import sys

import numpy as np
import pandas as pd

N_BOOT = 4000
RNG = np.random.default_rng(20261201)


# --------------------------------------------------------------------------
def boot_ci(values, stat=np.mean):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    idx = RNG.integers(0, v.size, size=(N_BOOT, v.size))
    draws = stat(v[idx], axis=1)
    return float(stat(v)), *np.percentile(draws, [2.5, 97.5])


def boot_ratio_ci(num, den):
    """Bootstrap CI of a pooled ratio sum(num)/sum(den) over realizations."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    idx = RNG.integers(0, num.size, size=(N_BOOT, num.size))
    draws = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return float(num.sum() / den.sum()), *np.percentile(draws, [2.5, 97.5])


def pooled_E(g, when, ref):
    """Pooled enrichment: (sum CSC / sum N)_treated / (same)_reference."""
    f_t_num, f_t_den = g[f"n_csc_{when}"], g[f"n_{when}"]
    if ref == "pre":
        f_r_num, f_r_den = g["n_csc_pre"], g["n_pre"]
    else:
        f_r_num, f_r_den = g[f"n_csc_sham_{when}"], g[f"n_sham_{when}"]
    num = (f_t_num.values / f_t_den.values) * 0 + f_t_num.values
    # ratio of two pooled fractions, bootstrapped jointly over realizations
    n = len(g)
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    ft = f_t_num.values[idx].sum(axis=1) / f_t_den.values[idx].sum(axis=1)
    fr = f_r_num.values[idx].sum(axis=1) / f_r_den.values[idx].sum(axis=1)
    draws = ft / fr
    point = (f_t_num.sum() / f_t_den.sum()) / (f_r_num.sum() / f_r_den.sum())
    del num
    return float(point), *np.percentile(draws, [2.5, 97.5])


def fmt(t):
    m, lo, hi = t
    return f"{m:6.4f} [{lo:6.4f}, {hi:6.4f}]"


def summarize(g):
    return dict(
        n=len(g),
        E_exp=boot_ci(g.E_expected),
        E_pre_post=pooled_E(g, "post", "pre"),
        E_sham_post=pooled_E(g, "post", "sham"),
        E_sham_late=pooled_E(g, "late", "sham"),
        SF=boot_ci(g.SF_post),
        N_post=g.n_post.mean(),
        NCSC_post=g.n_csc_post.mean(),
    )


def table(df, keys, title):
    print(f"\n### {title}")
    print(
        f"{'variante':38s} {'n':>3s} {'E_exp':>24s} {'E_pre (post)':>24s} "
        f"{'E_sham (post)':>24s} {'E_sham (48 h)':>24s} {'SF':>10s} "
        f"{'N_post':>8s} {'CSC_post':>8s}"
    )
    rows = []
    for k, g in df.groupby(keys, dropna=False, sort=False):
        s = summarize(g)
        name = " | ".join(str(x) for x in (k if isinstance(k, tuple) else (k,)))
        print(
            f"{name:38s} {s['n']:3d} {fmt(s['E_exp']):>24s} "
            f"{fmt(s['E_pre_post']):>24s} {fmt(s['E_sham_post']):>24s} "
            f"{fmt(s['E_sham_late']):>24s} {s['SF'][0]:10.4f} "
            f"{s['N_post']:8.0f} {s['NCSC_post']:8.1f}"
        )
        rows.append((name, s))
    return rows


# --------------------------------------------------------------------------
def central_question(df):
    """Fractionated vs single dose of the same total."""
    print("\n" + "=" * 110)
    print("1. PREGUNTA CENTRAL: fraccionado vs dosis unica del mismo total")
    print("=" * 110)
    core = df[df.suite == "core"]
    if core.empty:
        return
    pairs = [
        ("5x2 Gy", "1x10 Gy", 10.0),
        ("3x4 Gy", "1x12 Gy", 12.0),
        ("5x1.7 Gy", "1x8.5 Gy", 8.5),
    ]
    for removal in sorted(core.removal.unique()):
        sub = core[core.removal == removal]
        print(f"\n--- remocion: {removal} ---")
        table(sub, ["schedule"], f"esquemas ({removal})")
        print(f"\n  Delta = E(fraccionado) - E(dosis unica), {removal}:")
        for frac, single, total in pairs:
            a = sub[sub.schedule == frac]
            b = sub[sub.schedule == single]
            if a.empty or b.empty:
                continue
            for lab, est in (
                ("E_exp", lambda g: boot_ci(g.E_expected)[0]),
                ("E_sham(post)", lambda g: pooled_E(g, "post", "sham")[0]),
                ("E_sham(48h)", lambda g: pooled_E(g, "late", "sham")[0]),
            ):
                ea, eb = est(a), est(b)
                sign = "MAS" if ea > eb else "MENOS"
                print(
                    f"    {total:5.1f} Gy  {frac:9s} vs {single:9s}  "
                    f"{lab:13s}: {ea:7.4f} vs {eb:7.4f}  "
                    f"Delta = {ea - eb:+7.4f}  -> fraccionar da {sign}"
                )


def main():
    frames = []
    for path in sys.argv[1:]:
        d = pd.read_csv(path, keep_default_na=False, na_values=[""])
        d["source"] = path
        frames.append(d)
    if not frames:
        raise SystemExit(__doc__)
    df = pd.concat(frames, ignore_index=True)

    for (ps, steps), block in df.groupby(["ps", "steps"]):
        print("\n" + "#" * 110)
        print(f"# t = {steps} dias, ps = {ps}   ({block.realization.nunique()} esferas)")
        print(f"# N_pre medio = {block.n_pre.mean():.0f}, "
              f"CSC_pre medio = {block.n_csc_pre.mean():.0f}, "
              f"f_CSC_pre = {block.n_csc_pre.sum() / block.n_pre.sum():.4f}, "
              f"techo absoluto 1/f_CSC = "
              f"{block.n_pre.sum() / block.n_csc_pre.sum():.1f}")
        print("#" * 110)

        central_question(block)

        curve = block[block.suite == "curve"]
        if not curve.empty:
            print("\n" + "=" * 110)
            print("2. CURVA: E vs numero de fracciones a dosis total fija (10 Gy)")
            print("=" * 110)
            for removal in sorted(curve.removal.unique()):
                table(
                    curve[curve.removal == removal].sort_values("n_fractions"),
                    ["n_fractions"],
                    f"10 Gy en n fracciones ({removal})",
                )

        mech = block[block.suite == "mech"]
        if not mech.empty:
            print("\n" + "=" * 110)
            print("3. DESCOMPOSICION POR MECANISMO (5x2 Gy)")
            print("=" * 110)
            mech = mech.copy()
            mech["mecanismo"] = mech.variant.str.split("|").str[2]
            for removal in sorted(mech.removal.unique()):
                table(
                    mech[mech.removal == removal],
                    ["mecanismo"],
                    f"5x2 Gy, mecanismos ({removal})",
                )

        for suite, title, key in (
            ("sweepQ", "4a. BARRIDO DE Q", "q_factor"),
            ("sweepPs", "4b. BARRIDO DE Ps", "surface_po2"),
        ):
            s = block[block.suite == suite]
            if s.empty:
                continue
            print("\n" + "=" * 110)
            print(title)
            print("=" * 110)
            for removal in sorted(s.removal.unique()):
                table(
                    s[s.removal == removal].sort_values([key, "n_fractions"]),
                    [key, "schedule"],
                    f"{title} ({removal})",
                )

        # ---- controls ----
        print("\n" + "=" * 110)
        print("5. CONTROLES")
        print("=" * 110)
        null = block[block.suite == "nulo"]
        if not null.empty:
            print("\nC2 -- modelo nulo (OMF = 1, Q = 1): E debe dar 1")
            for k, g in null.groupby(["schedule", "removal"]):
                e = boot_ci(g.E_expected)
                esham = pooled_E(g, "post", "sham")
                ok_exp = abs(e[0] - 1) < 1e-10
                ok_mc = esham[1] <= 1.0 <= esham[2]
                print(
                    f"  {str(k):28s} E_exp = {e[0]:.12f} "
                    f"{'OK' if ok_exp else 'FALLA'};  "
                    f"E_sham (MC) = {fmt(esham)} "
                    f"{'contiene 1: OK' if ok_mc else 'NO contiene 1: revisar'}"
                )

        print("\nC4 -- cotas de consistencia")
        bad_s = (block.E_expected > 1.0 / block.S_all_expected + 1e-9).sum()
        bad_f = (block.E_expected > 1.0 / block.f_csc_pre + 1e-9).sum()
        print(
            f"  E_exp <= 1/<S>_todas : {len(block) - bad_s}/{len(block)} "
            f"cumplen ({bad_s} violaciones)"
        )
        print(
            f"  E_exp <= 1/f_CSC     : {len(block) - bad_f}/{len(block)} "
            f"cumplen ({bad_f} violaciones)"
        )
        mx = block.E_expected.max()
        print(
            f"  E_exp maximo observado = {mx:.4f}; techo absoluto 1/f_CSC = "
            f"{block.n_pre.sum() / block.n_csc_pre.sum():.1f}"
        )


if __name__ == "__main__":
    main()
