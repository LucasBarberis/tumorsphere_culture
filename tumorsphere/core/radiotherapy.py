"""Fractionated radiotherapy acting on a live `Culture`.

Unlike the post-processing in `analisis_radioterapia/radio_analysis.py`, which
applies a single dose to a frozen final state, this module applies radiation
*inside* the simulator, so that between fractions the culture can

- lose cells (they die and, optionally, free their place),
- reactivate quiescent cells whose neighbourhood just opened up,
- regrow with the model's own division rules (``prob_stem``, ``prob_diff``,
  ``swap_probability``),
- and be reoxygenated (the O2 profile is recomputed on the surviving
  geometry).

Nothing here invents new biology: the only new rules are (i) a cell can die,
and (ii) a cell that was deactivated for lack of space is given another chance
to divide when a neighbour disappears. Everything else is the model as it was.

Physics (identical to `radio_analysis.py`, verified against it):

    D_eff(cell) = D * OMF(pO2(r)) * Q^[quiescent]
    S           = exp(-alpha * D_eff - beta * D_eff^2)
    OMF(p)      = (m*p + K) / (m*(p + K))
    pO2(r)      = Ps * (R/L) * sinh(r/L) / ((r/L) * sinh(R/L))
    R           = max distance to the centre (paper's convention)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from tumorsphere.core.culture import Culture

CELL_RADIUS_UM = 8.0  # MCF-7 cell radius; `cell_positions` is in cell radii


# --------------------------------------------------------------------------
# Physics
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RTPhysics:
    """Linear-quadratic model with multiplicative dose modifiers."""

    alpha: float = 0.3  # 1/Gy
    beta: float = 0.03  # 1/Gy^2  (alpha/beta = 10 Gy)
    oer_m: float = 3.0  # maximum OER (Alper-Howard-Flanders)
    oer_k: float = 3.0  # mmHg, pO2 at half effect
    diffusion_length_um: float = 100.0  # L
    surface_po2: float = 100.0  # Ps, mmHg
    q_factor: float = 0.7  # dose factor for quiescent (G0) cells
    cell_radius_um: float = CELL_RADIUS_UM
    use_o2: bool = True
    use_quiescence: bool = True

    # --- O2 ---------------------------------------------------------------
    def c_first_order(self, r_um, R_um):
        """Analytic solution of L^2 lap(c) = c with c(R)=1, c'(0)=0."""
        L = self.diffusion_length_um
        x = np.maximum(np.asarray(r_um, dtype=float), 1e-9) / L
        return (R_um / L) * np.sinh(x) / (x * np.sinh(R_um / L))

    def po2(self, r_um, R_um):
        return self.surface_po2 * self.c_first_order(r_um, R_um)

    def omf(self, po2):
        """Oxygen modification factor, in [1/m, 1]."""
        return (self.oer_m * po2 + self.oer_k) / (
            self.oer_m * (po2 + self.oer_k)
        )

    # --- LQ ---------------------------------------------------------------
    def modifier(self, r_um, R_um, quiescent):
        """Multiplicative dose modifier per cell."""
        mod = np.ones(np.shape(r_um), dtype=float)
        if self.use_o2:
            mod = mod * self.omf(self.po2(r_um, R_um))
        if self.use_quiescence:
            mod = mod * np.where(quiescent, self.q_factor, 1.0)
        return mod

    def survival(self, dose, r_um, R_um, quiescent):
        d_eff = dose * self.modifier(r_um, R_um, quiescent)
        return np.exp(-self.alpha * d_eff - self.beta * d_eff**2)


# --------------------------------------------------------------------------
# Treatment protocol
# --------------------------------------------------------------------------
@dataclass
class Protocol:
    """A fractionation schedule and the switches of the four R's.

    Parameters
    ----------
    doses
        Dose per fraction, in Gy, one entry per fraction.
    days_between
        Simulation steps elapsed between consecutive fractions. One step is
        one day in this model.
    days_after
        Steps between the last fraction and the late measurement (48 h = 2).
    removal
        ``"instant"``: a dead cell is removed from the spatial hash grid and
        frees its place at once (upper bound on reactivation).
        ``"debris"``: a dead cell keeps occupying its place and frees nothing
        (lower bound; this is what real spheroids do, hence necrotic cores).
    reoxygenate
        Recompute the O2 profile on the surviving geometry at every fraction.
        If False, the profile measured before the first fraction is frozen
        and reused (per-cell modifier frozen as well).
    reactivation
        Allow cells deactivated for lack of space to try again when a
        neighbour disappears. Irrelevant under ``"debris"`` (nothing frees).
    regrowth
        Allow the culture to divide between fractions.
    """

    doses: List[float]
    days_between: int = 1
    days_after: int = 2
    removal: str = "instant"
    reoxygenate: bool = True
    reactivation: bool = True
    regrowth: bool = True
    label: str = ""

    def __post_init__(self):
        if self.removal not in ("instant", "debris"):
            raise ValueError(f"unknown removal regime {self.removal!r}")
        if not self.label:
            n = len(self.doses)
            d = self.doses[0] if n else 0.0
            self.label = f"{n}x{d:g} Gy"

    @property
    def total_dose(self):
        return float(sum(self.doses))


# --------------------------------------------------------------------------
# Running a treatment on a culture
# --------------------------------------------------------------------------
@dataclass
class Snapshot:
    """Population composition at a point in time."""

    when: str
    n_total: int
    n_csc: int
    n_active: int
    n_csc_active: int

    @property
    def f_csc(self):
        return self.n_csc / self.n_total if self.n_total else float("nan")


@dataclass
class TreatmentResult:
    """Everything one treated realization yields."""

    protocol_label: str
    removal: str
    total_dose: float
    n_fractions: int
    seed: int
    # cohort present before the first fraction
    n_pre: int
    n_csc_pre: int
    f_csc_pre: float
    # expected-survival bookkeeping over the pre-treatment cohort only
    S_csc_expected: float
    S_dcc_expected: float
    S_all_expected: float
    E_expected: float
    # realized (Monte Carlo) composition
    days_to_post: int = 0
    days_to_late: int = 0
    snapshots: dict = field(default_factory=dict)
    sham_snapshots: dict = field(default_factory=dict)

    # --- enrichment -------------------------------------------------------
    def E_vs_pre(self, when):
        return self.snapshots[when].f_csc / self.f_csc_pre

    def E_vs_sham(self, when):
        return self.snapshots[when].f_csc / self.sham_snapshots[when].f_csc

    def survival_fraction(self, when):
        return self.snapshots[when].n_total / self.n_pre


def _snapshot(culture, alive, when):
    stem = np.fromiter(
        (c.is_stem for c in culture.cells), dtype=bool, count=len(culture.cells)
    )
    active = np.zeros(len(culture.cells), dtype=bool)
    active[list(culture.active_cell_indexes)] = True
    live_stem = stem & alive
    return Snapshot(
        when=when,
        n_total=int(alive.sum()),
        n_csc=int(live_stem.sum()),
        n_active=int((active & alive).sum()),
        n_csc_active=int((active & live_stem).sum()),
    )


class RadiotherapyRun:
    """Applies a `Protocol` to a live `Culture`, in place."""

    def __init__(
        self,
        culture: Culture,
        physics: RTPhysics,
        rng_seed: int,
        freeze_quiescence_at_death: bool = True,
    ):
        self.culture = culture
        self.physics = physics
        # See `last_quiescent`. Set to False only to measure the size of the
        # bias this correction removes; the correct value is True.
        self.freeze_quiescence_at_death = freeze_quiescence_at_death
        self.rng = np.random.default_rng(rng_seed)
        n = len(culture.cells)
        # `alive` grows with the culture; cells born later start alive
        self.alive = np.ones(n, dtype=bool)
        # expected cumulative survival of the pre-treatment cohort
        self.weight = np.ones(n, dtype=float)
        # quiescence of each pre-treatment cell, as last seen while alive.
        # A cell that has died is no longer in `active_cell_indexes`, so it
        # would otherwise be scored as quiescent -- and therefore protected
        # -- in every later fraction. Since 25 % of DCC but only 8 % of CSC
        # are active, that would inflate the DCC survival weight and bias
        # `E_expected` DOWNWARDS in multi-fraction schedules. Freezing the
        # value at the moment of death removes that bias.
        self.last_quiescent = np.zeros(n, dtype=bool)
        self.n_pre = n
        self._frozen_R: Optional[float] = None

    # --- helpers ----------------------------------------------------------
    def _sync(self):
        """Extend the per-cell arrays to cover newly born cells."""
        n = len(self.culture.cells)
        if n > len(self.alive):
            extra = n - len(self.alive)
            self.alive = np.concatenate(
                [self.alive, np.ones(extra, dtype=bool)]
            )

    def _active_mask(self):
        active = np.zeros(len(self.culture.cells), dtype=bool)
        idx = list(self.culture.active_cell_indexes)
        if idx:
            active[idx] = True
        return active

    def radii_um(self):
        pos = self.culture.cell_positions[: len(self.culture.cells)]
        return np.linalg.norm(pos, axis=1) * self.physics.cell_radius_um

    # --- the three things that happen at a fraction -----------------------
    def sphere_radius_um(self):
        """R = largest distance to the centre, over LIVE cells only.

        Dead debris no longer consumes oxygen, so it does not set the scale
        of the profile; this is the paper's R convention applied to the
        surviving sphere.
        """
        r = self.radii_um()[self.alive]
        return float(r.max()) if r.size else 1.0

    def modifiers(self, protocol: Protocol):
        """Per-cell dose modifier, reoxygenating between fractions or not.

        Switching reoxygenation off freezes `R` at its pre-treatment value,
        i.e. the O2 profile is not updated as the sphere is thinned out.
        Quiescence is never frozen: it is a different R of the four.
        """
        self._sync()
        r = self.radii_um()
        quiescent = ~self._active_mask()
        if protocol.reoxygenate:
            R = self.sphere_radius_um()
        else:
            if self._frozen_R is None:
                self._frozen_R = self.sphere_radius_um()
            R = self._frozen_R
        return self.physics.modifier(r, R, quiescent)

    def irradiate(self, dose: float, protocol: Protocol):
        """One fraction: compute S, kill by Monte Carlo, free space."""
        self._sync()
        mod = self.modifiers(protocol)
        d_eff = dose * mod
        S = np.exp(
            -self.physics.alpha * d_eff - self.physics.beta * d_eff**2
        )

        # Expected-survival bookkeeping over the pre-treatment cohort.
        # `weight[i]` is the probability that cell i survives every fraction
        # delivered so far, scored along the realized trajectory. For a cell
        # that is already dead there is no realized environment, so we score
        # it with the one it had when it died (see `last_quiescent`); without
        # that, dead cells would count as quiescent and be spuriously
        # protected.
        m = min(self.n_pre, len(S))
        quiescent_now = ~self._active_mask()
        dead_pre = ~self.alive[:m] & self.freeze_quiescence_at_death
        if np.any(dead_pre):
            frozen_mod = self.physics.modifier(
                self.radii_um()[:m],
                self.sphere_radius_um()
                if protocol.reoxygenate
                else self._frozen_R,
                self.last_quiescent[:m],
            )
            d_frozen = dose * frozen_mod
            S_frozen = np.exp(
                -self.physics.alpha * d_frozen
                - self.physics.beta * d_frozen**2
            )
            S_pre = np.where(dead_pre, S_frozen, S[:m])
        else:
            S_pre = S[:m]
        self.weight[:m] *= S_pre
        # remember the environment of the cells that are still alive
        self.last_quiescent[:m] = np.where(
            self.alive[:m], quiescent_now[:m], self.last_quiescent[:m]
        )

        u = self.rng.random(len(S))
        newly_dead = np.flatnonzero(self.alive & (u > S))
        if newly_dead.size == 0:
            return newly_dead

        # neighbours of the dying cells, collected BEFORE they leave the grid
        candidates = set()
        if protocol.removal == "instant" and protocol.reactivation:
            for i in newly_dead:
                candidates.update(
                    self.culture.grid.find_neighbors(
                        self.culture.cell_positions[i]
                    )
                )

        self.alive[newly_dead] = False
        # a dead cell never divides again
        still_active = [
            i
            for i in self.culture.active_cell_indexes
            if self.alive[i]
        ]
        self.culture.active_cell_indexes = still_active

        if protocol.removal == "instant":
            for i in newly_dead:
                self.culture.grid.remove_cell_from_hash_table(
                    int(i), self.culture.cell_positions[i]
                )
            if protocol.reactivation:
                self._reactivate(candidates)
        return newly_dead

    def _reactivate(self, candidates):
        """Give back a chance to divide to cells whose neighbourhood opened.

        The cell is simply put back in the active list with
        ``available_space = True``; the model's own `reproduce` will test for
        real space on the next step and deactivate it again if it is still
        boxed in. No new rule is introduced.
        """
        active = set(self.culture.active_cell_indexes)
        revived = []
        for i in candidates:
            i = int(i)
            if i >= len(self.alive) or not self.alive[i] or i in active:
                continue
            cell = self.culture.cells[i]
            if not cell.available_space:
                cell.available_space = True
                revived.append(i)
        if revived:
            self.culture.active_cell_indexes = list(active | set(revived))
        return revived

    def grow_one_day(self, tic: int):
        """One simulation step with the model's own rules."""
        order = self.culture.rng.permutation(self.culture.active_cell_indexes)
        for index in order:
            if self.alive[int(index)]:
                self.culture.reproduce(cell_index=int(index), tic=tic)
        self._sync()

    # --- the whole treatment ---------------------------------------------
    def run(self, protocol: Protocol, sham_by_day: dict = None):
        """Deliver the whole schedule and measure.

        `sham_by_day` maps elapsed days to a `Snapshot` of the same sphere
        grown without therapy; it is computed once per sphere by
        `sham_trajectory` and shared by every protocol run on it.
        """
        pre = _snapshot(self.culture, self.alive, "pre")
        tic = 10_000  # tics only label DB records; the null output ignores it
        day = 0

        for k, dose in enumerate(protocol.doses):
            self.irradiate(dose, protocol)
            if k < len(protocol.doses) - 1:
                for _ in range(protocol.days_between):
                    tic += 1
                    day += 1
                    if protocol.regrowth:
                        self.grow_one_day(tic)

        days_to_post = day
        snaps = {"post": _snapshot(self.culture, self.alive, "post")}
        for _ in range(protocol.days_after):
            tic += 1
            day += 1
            if protocol.regrowth:
                self.grow_one_day(tic)
        days_to_late = day
        snaps["late"] = _snapshot(self.culture, self.alive, "late")

        sham_snaps = {}
        if sham_by_day is not None:
            # with regrowth off, the sham does not grow either
            d_post = days_to_post if protocol.regrowth else 0
            d_late = days_to_late if protocol.regrowth else 0
            sham_snaps = {
                "post": sham_by_day[d_post],
                "late": sham_by_day[d_late],
            }

        stem_pre = np.fromiter(
            (c.is_stem for c in self.culture.cells[: self.n_pre]),
            dtype=bool,
            count=self.n_pre,
        )
        w = self.weight[: self.n_pre]
        s_csc = float(w[stem_pre].mean())
        s_dcc = float(w[~stem_pre].mean())
        s_all = float(w.mean())

        return TreatmentResult(
            protocol_label=protocol.label,
            removal=protocol.removal,
            total_dose=protocol.total_dose,
            n_fractions=len(protocol.doses),
            seed=int(self.culture.rng_seed),
            n_pre=pre.n_total,
            n_csc_pre=pre.n_csc,
            f_csc_pre=pre.f_csc,
            S_csc_expected=s_csc,
            S_dcc_expected=s_dcc,
            S_all_expected=s_all,
            E_expected=s_csc / s_all,
            days_to_post=days_to_post,
            days_to_late=days_to_late,
            snapshots=snaps,
            sham_snapshots=sham_snaps,
        )


# --------------------------------------------------------------------------
# Convenience: grow a culture and treat it
# --------------------------------------------------------------------------
def grow_culture(
    prob_stem: float,
    prob_diff: float,
    steps: int,
    rng_seed: int,
    swap_probability: float = 0.5,
    cell_max_repro_attempts: int = 1000,
) -> Culture:
    """Grow a fresh tumorsphere for `steps` days, with no output at all."""
    from tumorsphere.core.output import create_output_demux
    from tumorsphere.core.spatial_hash_grid import SpatialHashGrid

    output = create_output_demux(f"rt_seed={rng_seed}", [])
    grid = SpatialHashGrid(culture=None, bounds=None, cube_size=2, torus=True)
    culture = Culture(
        output=output,
        grid=grid,
        adjacency_threshold=4,
        cell_radius=1,
        cell_max_repro_attempts=cell_max_repro_attempts,
        first_cell_is_stem=True,
        prob_stem=prob_stem,
        prob_diff=prob_diff,
        rng_seed=rng_seed,
        swap_probability=swap_probability,
    )
    culture.simulate(steps)
    return culture


def sham_trajectory(
    culture: Culture, n_days: int, physics: RTPhysics, rng_seed: int
) -> dict:
    """Snapshots of the same sphere grown for `n_days` without any therapy.

    This is the control the experiments actually use: enrichment measured
    against an untreated sphere of the same age, which is what flow cytometry
    compares to. Growing it once per sphere and sharing it across protocols
    keeps it affordable.
    """
    run = RadiotherapyRun(copy.deepcopy(culture), physics, rng_seed)
    out = {0: _snapshot(run.culture, run.alive, "sham")}
    t = 20_000
    for day in range(1, n_days + 1):
        t += 1
        run.grow_one_day(t)
        out[day] = _snapshot(run.culture, run.alive, "sham")
    return out


def treat(
    culture: Culture,
    protocol: Protocol,
    physics: RTPhysics,
    rng_seed: int,
    with_sham: bool = True,
    sham_by_day: dict = None,
) -> TreatmentResult:
    """Apply `protocol` to a *copy* of `culture`, leaving the original intact."""
    if sham_by_day is None and with_sham:
        n_days = (
            protocol.days_between * (len(protocol.doses) - 1)
            + protocol.days_after
        )
        sham_by_day = sham_trajectory(culture, n_days, physics, rng_seed + 1)
    treated = RadiotherapyRun(copy.deepcopy(culture), physics, rng_seed)
    return treated.run(protocol, sham_by_day=sham_by_day)
