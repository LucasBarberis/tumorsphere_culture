"""Fractionated radiotherapy on simulated tumorspheres: the experiment driver.

Grows a pool of tumorspheres, then applies several fractionation schedules to
each of them inside the simulator (cells die, space is freed, quiescent cells
reactivate, the sphere regrows and is reoxygenated between fractions), and
writes one CSV row per (sphere, schedule, variant).

Central question: does fractionating produce MORE CSC enrichment than the
single dose of the same total? That is the asymmetry reported by Lagadec 2010
and Schwarz 2022.

Everything is sigma = 1: CSC and DCC are identical in radiosensitivity, in O2
consumption and in their reaction to hypoxia. What is computed is E_pos.

Usage
-----
    python3 -I experiments/fractionation_experiment.py \\
        --suite core --realizations 64 --steps 28 --ps 0.7 \\
        --out resultados/core_t28_ps0.7 --processes 64

Suites
------
core         the schedules and their single-dose controls, both removal regimes
curve        10 Gy delivered in 1, 2, 5 and 10 fractions (E vs n_fractions)
mechanisms   5x2 Gy with reoxygenation / reactivation / regrowth off in turn
sweepq       Q in {0.5, 0.7, 0.9, 1.0}
sweepps      surface pO2 in {100, 20} mmHg
main         core + curve + mechanisms + null (everything except the sweeps)
all          everything above
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tumorsphere.core.radiotherapy import (  # noqa: E402
    Protocol,
    RTPhysics,
    grow_culture,
    sham_trajectory,
    treat,
)

REMOVALS = ("instant", "debris")


def variant_seed(variant: str) -> int:
    """Stable 16-bit offset derived from the variant name."""
    return int.from_bytes(
        hashlib.blake2b(variant.encode(), digest_size=2).digest(), "big"
    )


# --------------------------------------------------------------------------
# the schedules
# --------------------------------------------------------------------------
def schedules(suite):
    """Yield (variant_name, Protocol, RTPhysics) triples."""
    base = RTPhysics()  # Ps=100, Q=0.7, both channels on

    def P(doses, **kw):
        return Protocol(doses=list(doses), days_between=1, days_after=2, **kw)

    out = []

    if suite in ("core", "main", "all"):
        core = [
            ("5x2 Gy", [2.0] * 5),
            ("3x4 Gy", [4.0] * 3),
            ("1x10 Gy", [10.0]),
            ("1x12 Gy", [12.0]),
            ("1x8.5 Gy", [8.5]),  # Lagadec's equivalent single dose
            ("5x1.7 Gy", [1.7] * 5),  # same total as 1x8.5
        ]
        for label, doses in core:
            for rem in REMOVALS:
                out.append(
                    (f"core|{label}|{rem}", P(doses, removal=rem,
                                              label=label), base)
                )

    if suite in ("curve", "main", "all"):
        for n in (1, 2, 5, 10):
            doses = [10.0 / n] * n
            for rem in REMOVALS:
                out.append(
                    (
                        f"curve|10Gy/{n}fx|{rem}",
                        P(doses, removal=rem, label=f"10 Gy / {n} fx"),
                        base,
                    )
                )

    if suite in ("mechanisms", "main", "all"):
        variants = [
            ("todo activo", dict()),
            ("sin reoxigenacion", dict(reoxygenate=False)),
            ("sin reactivacion", dict(reactivation=False)),
            ("sin recrecimiento", dict(regrowth=False)),
        ]
        for name, kw in variants:
            for rem in REMOVALS:
                out.append(
                    (
                        f"mech|5x2 Gy|{name}|{rem}",
                        P([2.0] * 5, removal=rem, label="5x2 Gy", **kw),
                        base,
                    )
                )

    if suite in ("sweepq", "all"):
        for q in (0.5, 0.7, 0.9, 1.0):
            phys = RTPhysics(q_factor=q)
            for label, doses in (("5x2 Gy", [2.0] * 5),
                                 ("1x10 Gy", [10.0])):
                for rem in REMOVALS:
                    out.append(
                        (
                            f"sweepQ|{label}|Q={q}|{rem}",
                            P(doses, removal=rem, label=label),
                            phys,
                        )
                    )

    if suite in ("sweepps", "all"):
        for ps_o2 in (100.0, 20.0):
            phys = RTPhysics(surface_po2=ps_o2)
            for label, doses in (("5x2 Gy", [2.0] * 5),
                                 ("1x10 Gy", [10.0])):
                for rem in REMOVALS:
                    out.append(
                        (
                            f"sweepPs|{label}|Ps={ps_o2:g}|{rem}",
                            P(doses, removal=rem, label=label),
                            phys,
                        )
                    )

    if suite in ("null", "main", "all"):
        # control C2: OMF == 1 and Q == 1 must give E == 1
        phys = RTPhysics(use_o2=False, use_quiescence=False)
        for label, doses in (("5x2 Gy", [2.0] * 5), ("1x10 Gy", [10.0])):
            for rem in REMOVALS:
                out.append(
                    (
                        f"nulo|{label}|{rem}",
                        P(doses, removal=rem, label=label),
                        phys,
                    )
                )

    if not out:
        raise SystemExit(f"unknown suite {suite!r}")
    return out


# --------------------------------------------------------------------------
# one sphere, all schedules
# --------------------------------------------------------------------------
def run_one_sphere(args):
    k, cfg = args
    seed = cfg["seed0"] + 7919 * k
    t0 = time.time()
    culture = grow_culture(
        prob_stem=cfg["ps"], prob_diff=0.0, steps=cfg["steps"], rng_seed=seed
    )
    t_grow = time.time() - t0

    jobs = schedules(cfg["suite"])
    max_days = max(
        p.days_between * (len(p.doses) - 1) + p.days_after for _, p, _ in jobs
    )
    t0 = time.time()
    sham = sham_trajectory(culture, max_days, RTPhysics(), seed + 1)
    t_sham = time.time() - t0

    rows = []
    for variant, protocol, physics in jobs:
        res = treat(
            culture,
            protocol,
            physics,
            # deterministic per-variant therapy seed: Python's hash() is
            # salted per process, which would make runs irreproducible
            rng_seed=seed + 1000 + variant_seed(variant),
            sham_by_day=sham,
        )
        suite_tag = variant.split("|")[0]
        row = dict(
            realization=k,
            seed=seed,
            ps=cfg["ps"],
            steps=cfg["steps"],
            suite=suite_tag,
            variant=variant,
            schedule=protocol.label,
            removal=protocol.removal,
            n_fractions=res.n_fractions,
            dose_per_fraction=protocol.doses[0],
            total_dose=res.total_dose,
            reoxygenate=protocol.reoxygenate,
            reactivation=protocol.reactivation,
            regrowth=protocol.regrowth,
            q_factor=physics.q_factor,
            surface_po2=physics.surface_po2,
            use_o2=physics.use_o2,
            use_quiescence=physics.use_quiescence,
            n_pre=res.n_pre,
            n_csc_pre=res.n_csc_pre,
            f_csc_pre=res.f_csc_pre,
            S_csc_expected=res.S_csc_expected,
            S_dcc_expected=res.S_dcc_expected,
            S_all_expected=res.S_all_expected,
            E_expected=res.E_expected,
            days_to_post=res.days_to_post,
            days_to_late=res.days_to_late,
        )
        for when in ("post", "late"):
            s = res.snapshots[when]
            row[f"n_{when}"] = s.n_total
            row[f"n_csc_{when}"] = s.n_csc
            row[f"f_csc_{when}"] = s.f_csc
            row[f"n_active_{when}"] = s.n_active
            row[f"E_vs_pre_{when}"] = res.E_vs_pre(when)
            row[f"SF_{when}"] = res.survival_fraction(when)
            if res.sham_snapshots:
                sh = res.sham_snapshots[when]
                row[f"n_sham_{when}"] = sh.n_total
                row[f"n_csc_sham_{when}"] = sh.n_csc
                row[f"f_csc_sham_{when}"] = sh.f_csc
                row[f"E_vs_sham_{when}"] = res.E_vs_sham(when)
        rows.append(row)

    print(
        f"[sphere {k:3d}] N={len(culture.cells)} "
        f"CSC={sum(c.is_stem for c in culture.cells)} "
        f"grow={t_grow:.0f}s sham={t_sham:.0f}s "
        f"treat={time.time() - t0 - t_sham:.0f}s",
        flush=True,
    )
    return rows


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="core")
    ap.add_argument("--realizations", type=int, default=8)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--ps", type=float, default=0.7)
    ap.add_argument("--seed0", type=int, default=1_000_003)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        ps=a.ps, steps=a.steps, seed0=a.seed0, suite=a.suite
    )
    nproc = a.processes or min(mp.cpu_count(), a.realizations)

    print(
        f"suite={a.suite} realizations={a.realizations} t={a.steps} "
        f"ps={a.ps} processes={nproc} "
        f"schedules={len(schedules(a.suite))}",
        flush=True,
    )

    t0 = time.time()
    tasks = [(k, cfg) for k in range(a.realizations)]

    # Rows are written as each sphere finishes, not at the end: these runs
    # take hours and a run that is interrupted must leave usable data behind.
    n_rows = 0
    writer = None
    with open(out, "w", newline="", buffering=1) as f:
        def emit(rows):
            nonlocal writer, n_rows
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
            n_rows += len(rows)

        if nproc == 1:
            for t in tasks:
                emit(run_one_sphere(t))
        else:
            with mp.Pool(nproc) as p:
                for rows in p.imap_unordered(run_one_sphere, tasks,
                                             chunksize=1):
                    emit(rows)

    print(f"{n_rows} rows -> {out}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
