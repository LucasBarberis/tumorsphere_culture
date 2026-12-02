"""The four mandatory controls for the fractionated-radiotherapy code.

C1  With a single fraction, the physics must reproduce the already-verified
    numbers: E_pos = 1.0942 at 4 Gy, t=28, ps=0.7, Ps=100, Q=0.7, and the
    verified quiescent fractions.
C2  With OMF == 1 and Q == 1 the enrichment must be exactly 1 in any scheme.
C3  Untreated growth must reproduce +13.6 % total cells and +3.5 % CSC over
    the 24 h of day 28 (ps = 0.7), with 8.3 % of the CSC active.
C4  In any scheme, E <= 1 / <S>_all, and the absolute ceiling is 1 / f_CSC.

C1 and C3 compare against data produced elsewhere (the 64 realizations run on
serafin in October 2026). The path is taken from TUMORSPHERE_RT_DATA or the
default below; those tests skip if it is absent.

C3 grows fresh spheres to t = 28 and is slow; run it with
``pytest -m slow`` (or ``RT_RUN_SLOW=1``).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from tumorsphere.core.culture import Culture
from tumorsphere.core.output import create_output_demux
from tumorsphere.core.radiotherapy import (
    CELL_RADIUS_UM,
    Protocol,
    RTPhysics,
    RadiotherapyRun,
    grow_culture,
    treat,
)
from tumorsphere.core.spatial_hash_grid import SpatialHashGrid

DEFAULT_DATA = Path(
    "/home/lucas/proyectos/tumoresferas/publicaciones/"
    "2026 BMB - Raditherapy/analisis_radioterapia/datos_serafin_2026-10"
)
DATA_DIR = Path(os.environ.get("TUMORSPHERE_RT_DATA", DEFAULT_DATA))

SLOW = pytest.mark.skipif(
    not os.environ.get("RT_RUN_SLOW"),
    reason="slow: grows spheres to t=28; set RT_RUN_SLOW=1 to run",
)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def load_frozen_states(t, ps):
    """Load the frozen final states produced by the October 2026 runs."""
    import pandas as pd

    d = DATA_DIR / f"t{t}"
    files = sorted(d.glob(f"final_state_t={t}_culture_pd=0.0_ps={ps}_*.csv"))
    out = []
    for f in files:
        df = pd.read_csv(f, usecols=["position_norm", "stemness", "active"])
        out.append(
            dict(
                r=df.position_norm.to_numpy() * CELL_RADIUS_UM,
                stem=df.stemness.to_numpy(bool),
                active=df.active.to_numpy(bool),
            )
        )
    return out


def E_single_dose(state, dose, physics):
    """Expected-survival enrichment of one frozen sphere, one fraction."""
    R = state["r"].max()  # paper's convention
    S = physics.survival(dose, state["r"], R, ~state["active"])
    return S[state["stem"]].mean() / S.mean()


def new_culture(ps, seed, steps=0, mode="vector"):
    culture = Culture(
        output=create_output_demux("t", []),
        grid=SpatialHashGrid(None, None, 2, True),
        adjacency_threshold=4,
        cell_radius=1,
        cell_max_repro_attempts=1000,
        first_cell_is_stem=True,
        prob_stem=ps,
        prob_diff=0.0,
        rng_seed=seed,
        swap_probability=0.5,
    )
    culture.reproduction_mode = mode
    culture.simulate(steps)
    return culture


# --------------------------------------------------------------------------
# C0 -- the refactor of `reproduce` did not change the model
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [11, 22, 33])
def test_block_mode_is_bit_identical_to_original(seed):
    """The block fast path must give exactly the original realization."""
    a = new_culture(0.7, seed, steps=9, mode="block")
    b = new_culture(0.7, seed, steps=9, mode="original")
    assert len(a.cells) == len(b.cells)
    assert np.allclose(a.cell_positions, b.cell_positions)
    assert [c.is_stem for c in a.cells] == [c.is_stem for c in b.cells]
    assert sorted(a.active_cell_indexes) == sorted(b.active_cell_indexes)


# --------------------------------------------------------------------------
# C1 -- a single fraction reproduces the verified values
# --------------------------------------------------------------------------
@pytest.mark.skipif(not DATA_DIR.exists(), reason="serafin data not available")
def test_c1a_single_dose_reproduces_E_pos_1_0942():
    """E_pos = 1.0942 at 4 Gy, t=28, ps=0.7, Ps=100 mmHg, Q=0.7."""
    states = load_frozen_states(28, 0.7)
    assert len(states) == 64, f"expected 64 realizations, got {len(states)}"
    phys = RTPhysics(surface_po2=100.0, q_factor=0.7)
    E = np.mean([E_single_dose(s, 4.0, phys) for s in states])
    assert E == pytest.approx(1.0942, abs=5e-5), f"got {E:.6f}"


@pytest.mark.skipif(not DATA_DIR.exists(), reason="serafin data not available")
@pytest.mark.parametrize(
    "t, ps, f_csc, f_dcc",
    [(28, 0.7, 0.9220, 0.7548), (28, 0.4, 0.9948, 0.7611)],
)
def test_c1b_quiescent_fractions(t, ps, f_csc, f_dcc):
    """The verified quiescent fractions, as a check on the data loader."""
    states = load_frozen_states(t, ps)
    q_csc = np.mean(
        [(~s["active"][s["stem"]]).mean() for s in states]
    )
    q_dcc = np.mean(
        [(~s["active"][~s["stem"]]).mean() for s in states]
    )
    assert q_csc == pytest.approx(f_csc, abs=5e-5)
    assert q_dcc == pytest.approx(f_dcc, abs=5e-5)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="serafin data not available")
def test_c1c_simulator_path_matches_physics_path():
    """One fraction through `RadiotherapyRun` == the closed-form E.

    Grown spheres are small here, but the point is that the pipeline
    (modifier assembly, quiescence detection, R convention, expected-survival
    bookkeeping) agrees with the direct physics call on the same geometry.
    """
    culture = new_culture(0.7, 5150, steps=10)
    phys = RTPhysics()
    run = RadiotherapyRun(culture, phys, rng_seed=1)
    r = run.radii_um()
    R = run.sphere_radius_um()
    quiescent = ~run._active_mask()
    S = phys.survival(4.0, r, R, quiescent)
    stem = np.array([c.is_stem for c in culture.cells])
    expected = S[stem].mean() / S.mean()

    res = run.run(Protocol(doses=[4.0], days_after=0, regrowth=False))
    assert res.E_expected == pytest.approx(expected, rel=1e-12)


# --------------------------------------------------------------------------
# C2 -- the null model gives exactly 1
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "doses, removal, regrowth",
    [
        ([4.0], "instant", False),
        ([2.0] * 5, "instant", True),
        ([2.0] * 5, "debris", True),
        ([4.0] * 3, "instant", True),
        ([1.0] * 10, "debris", True),
    ],
)
def test_c2_null_model_gives_exactly_one(doses, removal, regrowth):
    """OMF == 1 and Q == 1: CSC and DCC are identical, so E must be 1."""
    culture = new_culture(0.7, 777, steps=9)
    phys = RTPhysics(use_o2=False, use_quiescence=True, q_factor=1.0)
    res = treat(
        culture,
        Protocol(doses=doses, removal=removal, regrowth=regrowth),
        phys,
        rng_seed=4,
        with_sham=False,
    )
    assert res.E_expected == pytest.approx(1.0, abs=1e-12)
    assert res.S_csc_expected == pytest.approx(res.S_dcc_expected, abs=1e-12)


def test_c2b_quiescence_switch_is_inert_at_q_one():
    """Q = 1 must be the same as switching the quiescence channel off."""
    culture = new_culture(0.7, 888, steps=9)
    p = Protocol(doses=[2.0] * 3, regrowth=False, days_after=0)
    a = treat(culture, p, RTPhysics(q_factor=1.0), 3, with_sham=False)
    b = treat(culture, p, RTPhysics(use_quiescence=False), 3, with_sham=False)
    assert a.E_expected == pytest.approx(b.E_expected, rel=1e-12)


# --------------------------------------------------------------------------
# C4 -- consistency bounds
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "doses, removal",
    [([4.0], "instant"), ([2.0] * 5, "instant"), ([4.0] * 3, "debris")],
)
def test_c4_consistency_bounds(doses, removal):
    """E <= 1/<S>_all always, and E <= 1/f_CSC absolutely."""
    for seed in (101, 202, 303):
        culture = new_culture(0.7, seed, steps=9)
        res = treat(
            culture,
            Protocol(doses=doses, removal=removal, regrowth=False,
                     days_after=0),
            RTPhysics(),
            rng_seed=seed,
            with_sham=False,
        )
        assert res.E_expected <= 1.0 / res.S_all_expected + 1e-12
        assert res.E_expected <= 1.0 / res.f_csc_pre + 1e-12


# --------------------------------------------------------------------------
# mechanics of the between-fraction machinery
# --------------------------------------------------------------------------
def test_dead_cells_never_divide_again():
    culture = new_culture(0.7, 1234, steps=10)
    run = RadiotherapyRun(culture, RTPhysics(), rng_seed=9)
    p = Protocol(doses=[6.0], removal="instant")
    dead = run.irradiate(6.0, p)
    assert dead.size > 0
    # the active list must contain only survivors
    assert all(run.alive[i] for i in run.culture.active_cell_indexes)
    n_before = len(run.culture.cells)
    run.grow_one_day(1)
    # every cell born afterwards must be a child of a surviving cell
    for cell in run.culture.cells[n_before:]:
        assert run.alive[cell.parent_index]


def test_debris_frees_no_space_and_instant_removal_does():
    """The two extremes must bracket the amount of reactivation."""
    culture = new_culture(0.7, 2468, steps=11)
    phys = RTPhysics()

    import copy

    revived = {}
    for removal in ("debris", "instant"):
        run = RadiotherapyRun(copy.deepcopy(culture), phys, rng_seed=5)
        inactive_before = {
            i for i, c in enumerate(run.culture.cells) if not c.available_space
        }
        run.irradiate(4.0, Protocol(doses=[4.0], removal=removal))
        # count only among the survivors: a cell that died is not "revived"
        revived[removal] = sum(
            1
            for i in inactive_before
            if run.alive[i] and run.culture.cells[i].available_space
        )

    assert revived["debris"] == 0
    assert revived["instant"] > 0


def test_reactivated_cells_are_retested_by_the_model_rule():
    """A revived cell that is still boxed in must deactivate again."""
    culture = new_culture(0.7, 1357, steps=11)
    run = RadiotherapyRun(culture, RTPhysics(), rng_seed=6)
    run.irradiate(2.0, Protocol(doses=[2.0], removal="instant"))
    n_active = len(run.culture.active_cell_indexes)
    run.grow_one_day(1)
    # after one step, some revived cells found no space and left again
    assert len(run.culture.active_cell_indexes) != n_active
    for i in run.culture.active_cell_indexes:
        assert run.culture.cells[i].available_space


def test_reoxygenation_changes_the_profile():
    """Switching reoxygenation on and off must not be a no-op."""
    culture = new_culture(0.7, 9753, steps=11)
    phys = RTPhysics()
    a = treat(
        culture,
        Protocol(doses=[3.0] * 3, reoxygenate=True, days_after=0),
        phys,
        rng_seed=8,
        with_sham=False,
    )
    b = treat(
        culture,
        Protocol(doses=[3.0] * 3, reoxygenate=False, days_after=0),
        phys,
        rng_seed=8,
        with_sham=False,
    )
    assert a.E_expected != b.E_expected


# --------------------------------------------------------------------------
# C3 -- untreated growth (slow)
# --------------------------------------------------------------------------
@SLOW
def test_c3_untreated_growth_over_day_28():
    """Untreated growth over the 24 h of day 28 (ps = 0.7).

    Reference, recomputed from the 64 `.dat` time series of the October 2026
    serafin runs (t27 -> t28):

        total cells   +13.58 %   (pooled and per-realization agree)
        CSC           + 3.53 %   pooled   (+3.33 % per realization)
        active/total   23.91 %
        active/CSC      8.28 %   pooled   (7.80 % per realization)

    The CSC figures quoted in the task brief (+3.5 %, 8.3 %) are the pooled
    ones, so pooled estimators are what this test compares against. The CSC
    count per sphere has a huge spread (787 +- 347 over the 64 reference
    spheres), hence the loose tolerance on a handful of realizations.
    """
    n_real = int(os.environ.get("RT_C3_REALIZATIONS", 16))
    tot27 = tot28 = csc27 = csc28 = 0
    act_tot = act_n = act_csc = act_csc_n = 0
    for k in range(n_real):
        c = grow_culture(0.7, 0.0, 27, 1_000_003 + 7919 * k)
        stem = np.array([x.is_stem for x in c.cells])
        tot27 += len(c.cells)
        csc27 += int(stem.sum())

        run = RadiotherapyRun(c, RTPhysics(), rng_seed=k)
        run.grow_one_day(28)
        stem = np.array([x.is_stem for x in c.cells])
        active = np.zeros(len(c.cells), bool)
        active[list(c.active_cell_indexes)] = True
        tot28 += len(c.cells)
        csc28 += int(stem.sum())
        act_tot += int(active.sum())
        act_n += len(c.cells)
        act_csc += int(active[stem].sum())
        act_csc_n += int(stem.sum())

    g_tot = tot28 / tot27 - 1
    g_csc = csc28 / csc27 - 1
    f_act = act_tot / act_n
    f_act_csc = act_csc / act_csc_n

    print(
        f"\nC3 ({n_real} esferas, pooled): "
        f"crecimiento total {g_tot * 100:.2f} % (ref 13.58), "
        f"CSC {g_csc * 100:.2f} % (ref 3.53), "
        f"activas/total {f_act * 100:.2f} % (ref 23.91), "
        f"activas/CSC {f_act_csc * 100:.2f} % (ref 8.28)"
    )

    assert g_tot == pytest.approx(0.1358, abs=0.010), f"total {g_tot:.4f}"
    assert g_csc == pytest.approx(0.0353, abs=0.015), f"CSC {g_csc:.4f}"
    assert f_act == pytest.approx(0.2391, abs=0.010), f"active {f_act:.4f}"
    assert f_act_csc == pytest.approx(
        0.0828, abs=0.030
    ), f"active CSC {f_act_csc:.4f}"
