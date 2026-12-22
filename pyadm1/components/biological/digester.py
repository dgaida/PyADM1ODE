# pyadm1/components/biological/digester.py
"""
ADM1da digester component.

Wraps :class:`pyadm1.core.adm1.ADM1` (41-state ADM1da model) in the component
framework.  The ODE is integrated directly via
:func:`scipy.integrate.solve_ivp` per simulation step; pH, VFA and TAC are
computed natively from the state vector (no DLL dependency).

Example
-------
    >>> from pyadm1 import Feedstock
    >>> from pyadm1.components.biological import Digester
    >>> fs = Feedstock(["maize_silage_milk_ripeness", "swine_manure"], feeding_freq=24)
    >>> dig = Digester("dig1", fs, V_liq=1200, V_gas=216, T_ad=315.15)
    >>> dig.initialize({"Q_substrates": [11.4, 6.1, 0, 0, 0, 0, 0, 0, 0, 0]})
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from ...core.adm1 import (
    _IDX_P_CH4,
    _IDX_P_CO2,
    _IDX_P_H2,
    _IDX_P_TOTAL,
    _IDX_S_AC,
    _IDX_S_AC_ION,
    _IDX_S_ANION,
    _IDX_S_BU,
    _IDX_S_BU_ION,
    _IDX_S_CATION,
    _IDX_S_CO2,
    _IDX_S_HCO3,
    _IDX_S_NH3,
    _IDX_S_NH4,
    _IDX_S_PRO,
    _IDX_S_PRO_ION,
    _IDX_S_VA,
    _IDX_S_VA_ION,
    _IDX_X_AA,
    _IDX_X_AC,
    _IDX_X_C4,
    _IDX_X_FA,
    _IDX_X_H2,
    _IDX_X_PRO,
    _IDX_X_SU,
    ADM1,
    calc_total_solids,
)
from ...core.adm1 import (
    STATE_SIZE as _ADM1_STATE_SIZE,
)
from ...core.adm_params import ADMParams
from ...core.reaction_heat import reaction_heat_kw
from ..base import Component, ComponentType

# The 37 liquid-state columns the influent vector carries (Q lives separately on
# ``ADM1._Q`` because ``_state_input`` indexes 0..36 are the dissolved /
# particulate concentrations the ODE reads).
_N_LIQUID_STATE = 37

#: Ammonium of the ADM1da / SIMBA# reference inoculum [kmol N/m3]. Used to seed
#: tanks that have no substrate feed of their own, so their charge balance is
#: carried by ammonium as in real digestate instead of by strong ions.
_ADM1DA_INOCULUM_S_NH4 = 0.13223400394857032

#: Height-to-diameter ratio used to estimate the tank diameter when none is
#: given. Agricultural digesters are wide and low (wall height 6-10 m at
#: 15-30 m diameter), so the enclosed volume ``V_liq + V_gas`` is treated as a
#: cylinder with ``H = 0.4 * D``.
_DEFAULT_ASPECT_RATIO = 0.4

#: Supported roof constructions. ``membrane`` is a gas-tight (double) membrane
#: dome that holds the headspace above the wall; ``concrete`` and ``steel`` are
#: rigid flat covers with the headspace inside the cylinder; ``open`` is an
#: uncovered tank (digestate store).
ROOF_TYPES = ("membrane", "concrete", "steel", "open")


class Digester(Component):
    """
    ADM1da digester component (41-state).

    Encapsulates a digester's geometry and the
    underlying :class:`pyadm1.core.adm1.ADM1` instance.  The same component
    class is used for hydrolysis pre-tanks, main fermenters and post-digesters
    — the operating temperature and HRT determine the dominant biochemistry.

    Parameters
    ----------
    component_id : str
        Unique identifier for this component.
    feedstock : Feedstock or None
        Feedstock used to derive the influent.  May be ``None`` if you intend
        to drive the digester exclusively via ``set_influent_dataframe`` on
        the underlying :class:`ADM1` instance.
    V_liq, V_gas, T_ad : float
        Reactor liquid volume [m³], gas headspace [m³], temperature [K]. When
        ``dynamic_volume=True``, ``V_liq`` is interpreted as the geometric
        maximum (the overflow-weir setpoint) and the actual sludge volume
        evolves with the mass balance.
    name : str, optional
    diameter : float, optional
        Inner tank diameter [m]. When omitted it is estimated from
        ``V_liq + V_gas`` assuming a cylinder with ``H = 0.4 * D``; the
        ``diameter_estimated`` attribute records which of the two applies.
        The heights (``height``, ``liquid_height``, ``roof_height``) are
        always derived from the diameter and the volumes.
    roof_type : str, default "membrane"
        Roof construction, one of :data:`ROOF_TYPES`. Decides where the gas
        headspace sits: above the wall in a dome (``membrane``) or inside the
        cylinder under a flat cover (``concrete``, ``steel``). ``open`` tanks
        have no headspace.
    k_wall, k_roof, k_ground : float, optional
        Heat transfer coefficients (U-values) of wall, roof and floor slab
        [W/(m²·K)]. Together with the surface areas they give
        :attr:`heat_loss_coefficient`, which a connected
        :class:`HeatingSystem` uses instead of its flat default. A surface
        without a value contributes nothing; with all three omitted no
        coefficient is derived.
    dynamic_volume : bool, default False
        Enable a dynamic sludge-volume balance
        ``dV/dt = Q_in − Q_out − q_S,loss``, with ``Q_out`` from an overflow
        weir at ``V_liq``. When False, sludge volume stays constant and
        ``Q_out = Q_in − q_S,loss`` enforces volume conservation.
    initial_fill_fraction : float, default 1.0
        Starting sludge fill as a fraction of the geometric maximum. Only
        used when ``dynamic_volume=True``. Set below 1.0 to simulate a
        partially-filled startup transient.
    outflow_time_constant : float, default 1.0
        Overflow-weir time constant ``τ_out`` [d]: ``Q_out = max(0, (V −
        V_max) / τ_out)``. Only used when ``dynamic_volume=True``. Steady-
        state sludge volume sits slightly above ``V_max`` at
        ``V_max + (Q_in − q_S,loss)·τ_out``.
    backend : str, optional
            ADM1 right-hand-side backend, ``"numpy"`` (default) or ``"torch"``
            (differentiable, same values). ``None`` uses the process-wide
            default (see :func:`pyadm1.set_default_adm1_backend`).
    """

    #: Set once the TAC guard has fired, so a long simulation warns a single
    #: time instead of on every step.
    _tac_warned: bool = False

    def __init__(
        self,
        component_id: str,
        feedstock,
        V_liq: float = 1977.0,
        V_gas: float = 304.0,
        T_ad: float = 315.15,
        name: str | None = None,
        dynamic_volume: bool = False,
        initial_fill_fraction: float = 1.0,
        outflow_time_constant: float = 1.0,
        backend: str | None = None,
        diameter: float | None = None,
        roof_type: str = "membrane",
        k_wall: float | None = None,
        k_roof: float | None = None,
        k_ground: float | None = None,
    ):
        super().__init__(component_id, ComponentType.DIGESTER, name)

        self.V_liq = V_liq
        self.V_gas = V_gas

        roof_type = str(roof_type).lower()
        if roof_type not in ROOF_TYPES:
            raise ValueError(f"Digester '{component_id}': unknown roof_type '{roof_type}', expected one of {ROOF_TYPES}")
        self.roof_type = roof_type

        if diameter is not None and float(diameter) <= 0.0:
            raise ValueError(f"Digester '{component_id}': diameter must be positive, got {diameter}")
        self.diameter_estimated = diameter is None
        # An open tank encloses no headspace, so only the sludge counts.
        V_enclosed = float(V_liq) + (0.0 if roof_type == "open" else float(V_gas))
        self.diameter = self._estimate_diameter(V_enclosed) if diameter is None else float(diameter)

        for label, k in (("k_wall", k_wall), ("k_roof", k_roof), ("k_ground", k_ground)):
            if k is not None and float(k) < 0.0:
                raise ValueError(f"Digester '{component_id}': {label} must not be negative, got {k}")
        self.k_wall = None if k_wall is None else float(k_wall)
        self.k_roof = None if k_roof is None else float(k_roof)
        self.k_ground = None if k_ground is None else float(k_ground)
        # An open tank has no roof, so its k_roof is never expected.
        expected = [self.k_wall, self.k_ground] + ([] if roof_type == "open" else [self.k_roof])
        if any(k is not None for k in expected) and any(k is None for k in expected):
            warnings.warn(
                f"Digester '{component_id}': only some of k_wall/k_roof/k_ground are set; "
                "surfaces without a value are treated as loss-free, so the derived "
                "heat_loss_coefficient is too low.",
                UserWarning,
                stacklevel=2,
            )

        # Built first: ``feedstock`` and ``T_ad`` are properties that read
        # through to the ADM1 instance, so it has to exist before they are set.
        self.adm1 = ADM1(feedstock=feedstock, V_liq=V_liq, V_gas=V_gas, T_ad=T_ad, backend=backend)

        # Dynamic sludge volume with overflow-weir effluent.
        self._dynamic_volume = bool(dynamic_volume)
        self._V_liq_max = float(V_liq)
        self._initial_fill_fraction = float(initial_fill_fraction)
        self._tau_out = float(outflow_time_constant)
        #: ODE solver options of :meth:`step`: ``method``, ``rtol``, ``atol`` and
        #: ``max_step_fraction``. A key that is missing falls back to the
        #: ``ADM1_SOLVE_*`` environment variables, then to the defaults.
        self.solver_options: dict[str, Any] = {}

        self.adm1_state: list[float] = []
        self.Q_substrates: list[float] = [0.0] * 10

    #: Quality of each substrate slot relative to its analysis; ``None``
    #: for the analysed substrates. A class-level default, so that a digester
    #: unpickled from an older release behaves as before.
    substrate_quality: list[float] | None = None

    def set_substrate_quality(self, quality: Mapping[Any, float] | Sequence[float] | None) -> None:
        """
        Set the quality of the substrates this digester is fed with.

        The quality of a substrate is the share of its degradable organic
        matter that is still there, relative to its analysis: 1 is the
        analysed substrate, 0.9 a silage that lost a tenth of it in storage.
        It lowers the degradable pools of that substrate in the influent, see
        :meth:`pyadm1.substrates.Feedstock.blended_concentrations`. A
        substrate storage in the feed chain sets it every step; use this
        method when the quality is known from elsewhere, e.g. a laboratory.

        Args:
            quality: A mapping ``{substrate id or slot index: factor}`` that
                changes only the named substrates, a sequence with one factor
                per slot that replaces all of them, or ``None`` for the
                analysed substrates.

        Raises:
            ValueError: For an unknown substrate, a slot outside the feed or
                a factor that is negative or not finite.
        """
        n_slots = len(self.Q_substrates)
        if quality is None:
            factors: list[float] | None = None
        elif isinstance(quality, Mapping):
            factors = list(self.substrate_quality) if self.substrate_quality is not None else [1.0] * n_slots
            factors += [1.0] * (n_slots - len(factors))
            ids = list(getattr(self.feedstock, "substrate_ids", None) or [])
            for key, value in quality.items():
                if isinstance(key, str):
                    if key not in ids:
                        raise ValueError(f"Substrate '{key}' is not part of the feedstock {ids}.")
                    index = ids.index(key)
                else:
                    index = int(key)
                if not 0 <= index < n_slots:
                    raise ValueError(f"Substrate slot {index} is outside the {n_slots} slots of the feed.")
                factors[index] = float(value)
        else:
            values = [float(value) for value in quality]
            if any(value != 1.0 for value in values[n_slots:]):
                raise ValueError(f"{len(values)} quality factors for {n_slots} substrate slots.")
            factors = (values + [1.0] * n_slots)[:n_slots]

        if factors is not None:
            if not all(np.isfinite(factors)) or any(value < 0.0 for value in factors):
                raise ValueError(f"Substrate quality must be finite and not negative, got {factors}")
            if all(value == 1.0 for value in factors):
                factors = None
        self.substrate_quality = factors
        self.adm1.set_substrate_quality(factors)

    # ------------------------------------------------------------------
    # Geometry: diameter is given or estimated, every height is derived
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_diameter(V_enclosed: float) -> float:
        """Diameter [m] of a cylinder of volume *V_enclosed* with ``H = 0.4 * D``."""
        return (4.0 * max(V_enclosed, 0.0) / (np.pi * _DEFAULT_ASPECT_RATIO)) ** (1.0 / 3.0)

    @property
    def base_area(self) -> float:
        """Tank floor area [m²]."""
        return np.pi / 4.0 * self.diameter**2

    @property
    def liquid_height(self) -> float:
        """Sludge level at the geometric maximum ``V_liq`` [m]."""
        return self._V_liq_max / self.base_area if self.base_area > 0.0 else 0.0

    @property
    def height(self) -> float:
        """
        Wall (cylinder) height [m].

        Flat covers (``concrete``, ``steel``) keep the headspace inside the
        cylinder, so the wall spans ``V_liq + V_gas``. Under a ``membrane``
        dome and in ``open`` tanks the wall ends at the sludge level.
        """
        if self.roof_type in ("concrete", "steel") and self.base_area > 0.0:
            return (self._V_liq_max + float(self.V_gas)) / self.base_area
        return self.liquid_height

    @property
    def roof_height(self) -> float:
        """
        Rise of the roof above the wall [m]; zero for flat and open tanks.

        A membrane dome is treated as a spherical cap over the full tank
        width that holds ``V_gas``: ``V = π·h/6 · (3·a² + h²)``.
        """
        if self.roof_type != "membrane" or self.V_gas <= 0.0 or self.diameter <= 0.0:
            return 0.0
        a = self.diameter / 2.0
        roots = np.roots([np.pi / 6.0, 0.0, np.pi / 2.0 * a**2, -float(self.V_gas)])
        return float(next(r.real for r in roots if abs(r.imag) < 1.0e-9 and r.real > 0.0))

    @property
    def total_height(self) -> float:
        """Wall height plus roof rise [m]."""
        return self.height + self.roof_height

    @property
    def wall_area(self) -> float:
        """Cylinder wall area [m²]."""
        return np.pi * self.diameter * self.height

    @property
    def roof_area(self) -> float:
        """Roof surface [m²]: spherical cap for ``membrane``, else the tank cross-section."""
        a = self.diameter / 2.0
        return np.pi * (a**2 + self.roof_height**2)

    @property
    def heat_loss_coefficient(self) -> float | None:
        """
        Overall heat loss coefficient ``UA = Σ k_i · A_i`` [kW/K].

        Sums wall, roof and floor slab over the surfaces that have a
        k-value; ``None`` when none is set. An ``open`` tank has no roof term.
        """
        terms = [(self.k_wall, self.wall_area), (self.k_ground, self.base_area)]
        if self.roof_type != "open":
            terms.append((self.k_roof, self.roof_area))
        given = [k * area for k, area in terms if k is not None]
        if not given:
            return None
        return float(sum(given)) / 1000.0

    @property
    def heat_loss_coefficient_ground(self) -> float | None:
        """
        Floor-slab share of :attr:`heat_loss_coefficient` [kW/K].

        The slab loses heat to the soil, not to the outside air, so a heating
        system applies this share against ``T_ground`` instead of ``T_ambient``.
        ``None`` without ``k_ground``.
        """
        if self.k_ground is None:
            return None
        return float(self.k_ground * self.base_area) / 1000.0

    # ------------------------------------------------------------------
    # Operating point: temperature and feedstock
    # ------------------------------------------------------------------

    @property
    def T_ad(self) -> float:
        """Operating temperature [K]. Writable -- see :meth:`set_temperature`."""
        return self.adm1.T_ad

    @T_ad.setter
    def T_ad(self, value: float) -> None:
        self.adm1.T_ad = value

    @property
    def feedstock(self):
        """Attached :class:`Feedstock`, or ``None``. Set via :meth:`set_feedstock`."""
        return self.adm1.feedstock

    @feedstock.setter
    def feedstock(self, value) -> None:
        self.adm1.feedstock = value

    def set_temperature(self, T_ad: float, rebuild_state: bool = False) -> None:
        """
        Change the operating temperature.

        All temperature-dependent ADM1 constants (kinetics, inhibition, Henry
        coefficients, gas pressures) are recomputed, and any calibration
        overrides are re-applied on top.

        Parameters
        ----------
        T_ad : float
            New operating temperature [K].
        rebuild_state : bool, default False
            When False the current biological state is kept and the reactor
            simply runs on at the new temperature -- the biology follows as a
            transient, which is what happens in a real plant. Set True to
            re-derive the pre-inoculated steady state at the new temperature
            instead; this discards the current state and needs a feedstock.
        """
        self.adm1.T_ad = T_ad
        if rebuild_state:
            if self.feedstock is None:
                raise RuntimeError(
                    f"Digester '{self.component_id}': rebuild_state=True needs a feedstock; "
                    "call set_feedstock() first or use rebuild_state=False."
                )
            self.adm1_state = self._build_pre_inoculated_state(self.Q_substrates)
            self.state["adm1_state"] = self.adm1_state

    def set_feedstock(self, feedstock, Q_substrates: list | None = None, rebuild_state: bool = True) -> None:
        """
        Attach or replace the feedstock and wire the influent through.

        The influent composition is always the blend of the attached
        feedstock at the current ``Q_substrates``; it is recomputed on every
        step, so a later change of the substrate mix reaches the model. This
        method additionally drops an external influent DataFrame, updates the
        feed rates and re-derives the initial state from the blend, so a
        digester may be created without a feedstock and completed later.

        Parameters
        ----------
        feedstock : Feedstock
            The feedstock to attach.
        Q_substrates : list of float, optional
            New substrate feed rates [t FM/d]. Keeps the current rates when omitted.
        rebuild_state : bool, default True
            Re-derive the pre-inoculated steady state from the new blend.
            Set False to keep the current biological state.
        """
        self.feedstock = feedstock
        if Q_substrates is not None:
            self.Q_substrates = list(Q_substrates)

        from ...substrates.feedstock import Feedstock as _Feedstock

        if isinstance(feedstock, _Feedstock):
            # The blend itself is not cached: ``ADM1.create_influent`` derives
            # it from the current feed rates on every step.
            self.adm1.clear_influent_dataframe()
            self.adm1.set_influent_density(feedstock.blended_density(self.Q_substrates))
            if rebuild_state:
                self.adm1_state = self._build_pre_inoculated_state(self.Q_substrates)

        if self._initialized:
            self.state["adm1_state"] = self.adm1_state
            self.state["Q_substrates"] = self.Q_substrates

    # ------------------------------------------------------------------
    # Component lifecycle
    # ------------------------------------------------------------------

    def initialize(self, initial_state: dict[str, Any] | None = None) -> None:
        """
        Initialize the digester state.

        Accepted keys in *initial_state*:

        * ``adm1_state`` : list of 41 floats (full ADM1 state vector).
          When omitted and ``Q_substrates`` is supplied with a
          :class:`Feedstock`, a pre-inoculated steady-state vector at pH 7
          is computed automatically from the blended influent.
        * ``Q_substrates`` : list of substrate feed rates [t FM/d].  These are
          the starting rates only: the influent composition is blended from
          the feed rates of each step, so rates passed to :meth:`step` later
          change both flow and composition.
        * ``HRT`` : filtered hydraulic retention time [d] to continue from.
        """
        if initial_state is None:
            initial_state = {}

        # --- Substrate feed ---
        # Only the rates are stored. The influent composition is deliberately
        # not cached: ``ADM1.create_influent`` blends it from the feed rates of
        # every step, otherwise a later change of the mix would change only
        # the flow.
        Q_substrates = initial_state.get("Q_substrates")
        if Q_substrates is not None:
            self.Q_substrates = list(Q_substrates)

            from ...substrates.feedstock import Feedstock as _Feedstock

            if isinstance(self.feedstock, _Feedstock):
                self.adm1.set_influent_density(self.feedstock.blended_density(self.Q_substrates))

        # --- Biological state vector ---
        if "adm1_state" in initial_state and initial_state["adm1_state"] is not None:
            self.adm1_state = list(initial_state["adm1_state"])
        elif Q_substrates is not None:
            from ...substrates.feedstock import Feedstock as _Feedstock

            if isinstance(self.feedstock, _Feedstock):
                self.adm1_state = self._build_pre_inoculated_state(self.Q_substrates)
            else:
                self.adm1_state = [0.01] * _ADM1_STATE_SIZE
        else:
            self.adm1_state = [0.01] * _ADM1_STATE_SIZE

        # When dynamic volume is enabled, initialise V_liq below the
        # geometric maximum so the digester fills up over the first transient.
        if self._dynamic_volume:
            V_liq_init = max(1.0e-6, self._V_liq_max * self._initial_fill_fraction)
            self.V_liq = V_liq_init
            self.adm1.V_liq = V_liq_init

        self.state = {
            "adm1_state": self.adm1_state,
            "Q_substrates": self.Q_substrates,
            "Q_gas": 0.0,
            "Q_ch4": 0.0,
            "Q_co2": 0.0,
            "pH": 7.0,
            "VFA": 0.0,
            "TAC": 0.0,
            "TS": 0.0,
            # Filtered hydraulic retention time tracked via the first-order
            # lag dHRT/dt + HRT*(Q_in/V_S) = 1, so the reported value rises
            # from start-up toward V_S/Q_in with time constant HRT_ss itself.
            "HRT": float(initial_state.get("HRT", 0.0)),
            # Current sludge volume [m³]. Equals self.V_liq; kept in
            # self.state so it round-trips through to_dict / from_dict.
            "V_liq": self.V_liq,
        }

        self._initialized = True

    def _build_pre_inoculated_state(self, Q_substrates) -> list:
        """
        Build a pre-inoculated initial state from the feedstock blend.

        Particulate pools at retention-factor steady state; dissolved species
        for a healthy digester at pH 7; biomass concentrations above the
        bistability washout threshold so methanogenesis is active from t = 0.
        """
        fs = self.feedstock
        conc = fs.blended_concentrations(Q_substrates)
        Q_total = float(np.sum(fs.actual_Q(Q_substrates))) if hasattr(fs, "actual_Q") else float(np.sum(Q_substrates))
        V_liq = float(self.V_liq)
        T_ad = float(self.T_ad)

        # --- Acid-base constants (temperature-corrected to T_ad) ---
        R_gas = 0.08314
        T_base = 298.15
        K_a_va = 10.0**-4.86
        K_a_bu = 10.0**-4.82
        K_a_pro = 10.0**-4.88
        K_a_ac = 10.0**-4.76
        K_a_co2 = 10.0**-6.35
        K_a_IN = 10.0**-9.25
        K_w = 1.0e-14 * np.exp((55900.0 / (100.0 * R_gas)) * (1.0 / T_base - 1.0 / T_ad))

        # --- Target pH 7 and typical healthy-digester dissolved concentrations ---
        S_H_0 = 10.0**-7.0
        S_ac_0, S_pro_0, S_bu_0, S_va_0 = 0.10, 0.02, 0.01, 0.01
        S_co2_0 = 0.18
        S_nh4_0 = conc.get("S_nh4", 0.0) * 1.5
        if S_nh4_0 <= 0.0:
            # A tank without its own substrate feed (post-digester, digestate
            # store) gets an all-zero blend, so the inoculum would start with
            # zero ammonium — and the charge balance at pH 7 would have to be
            # closed with strong ions alone: 0.149 kmol/m3, 8.5x the ADM1da
            # reference state. Real digestate carries its ammonium along, and
            # the TAC formula subtracts exactly that strong-ion difference, so
            # such a tank reported almost no acid capacity (negative in stores).
            # Seed the ADM1da/SIMBA# reference inoculum instead.
            S_nh4_0 = _ADM1DA_INOCULUM_S_NH4

        S_ac_ion_0 = K_a_ac / (K_a_ac + S_H_0) * S_ac_0
        S_pro_ion_0 = K_a_pro / (K_a_pro + S_H_0) * S_pro_0
        S_bu_ion_0 = K_a_bu / (K_a_bu + S_H_0) * S_bu_0
        S_va_ion_0 = K_a_va / (K_a_va + S_H_0) * S_va_0
        S_nh3_0 = K_a_IN / (K_a_IN + S_H_0) * S_nh4_0
        S_hco3_0 = K_a_co2 * S_co2_0 / (S_H_0 + K_a_co2)

        vfa_kmol_0 = S_ac_ion_0 / 64.0 + S_pro_ion_0 / 112.0 + S_bu_ion_0 / 160.0 + S_va_ion_0 / 208.0

        # Charge balance, closed by the strong ions exactly as the influent
        # characterisation does it (``Feedstock._calc_concentrations``): the
        # closure is split by sign, a net-anionic state carries the excess as
        # strong-acid anions, a net-cationic one as strong-base cations, and
        # both pools stay non-negative. Only the DIFFERENCE
        # ``S_cation - S_anion`` enters pH, speciation and the TAC formula, so
        # the chemistry of the initial state is the same as with the ADM1da
        # closure (Schlattmann 2011: S_cation = 0, S_anion signed). A closure
        # that solved for S_cation on top of a non-zero S_anion once left tanks
        # without their own feed with strong cations but no ammonium; the
        # ammonium seeding below takes care of that case.
        closure_0 = S_nh4_0 - S_nh3_0 + S_H_0 - S_hco3_0 - vfa_kmol_0 - K_w / S_H_0
        S_anion_0 = max(closure_0, 0.0)
        S_cation_0 = max(-closure_0, 0.0)

        # --- Particulate pools at retention-factor steady state ---
        D = Q_total / V_liq if V_liq > 0.0 else 0.0
        dT = T_ad - 308.15
        k_dis_PF = 0.4 * (1.035**dT)
        k_dis_PS = 0.04 * (1.035**dT)
        k_hyd = 4.0 * (1.07**dT)

        ret_PF = D / (D + k_dis_PF) if (D + k_dis_PF) > 0.0 else 0.0
        ret_PS = D / (D + k_dis_PS) if (D + k_dis_PS) > 0.0 else 0.0

        X_PF_ch_ss = conc.get("X_PF_ch", 0.0) * ret_PF
        X_PF_pr_ss = conc.get("X_PF_pr", 0.0) * ret_PF
        X_PF_li_ss = conc.get("X_PF_li", 0.0) * ret_PF
        X_PS_ch_ss = conc.get("X_PS_ch", 0.0) * ret_PS
        X_PS_pr_ss = conc.get("X_PS_pr", 0.0) * ret_PS
        X_PS_li_ss = conc.get("X_PS_li", 0.0) * ret_PS

        # Hydrolysable pools: fed by disintegration and, for substrates with a
        # measured filtrate COD, directly by the influent.
        denom_hyd = D + k_hyd
        X_S_ch_0 = (k_dis_PF * X_PF_ch_ss + k_dis_PS * X_PS_ch_ss + D * conc.get("X_S_ch", 0.0)) / denom_hyd
        X_S_pr_0 = (k_dis_PF * X_PF_pr_ss + k_dis_PS * X_PS_pr_ss + D * conc.get("X_S_pr", 0.0)) / denom_hyd
        X_S_li_0 = (k_dis_PF * X_PF_li_ss + k_dis_PS * X_PS_li_ss + D * conc.get("X_S_li", 0.0)) / denom_hyd

        X_I_0 = conc.get("X_I", 0.0)

        p_h2_0, p_ch4_0, p_co2_0 = 1.02e-5, 0.65, 0.33
        p_tot_0 = p_h2_0 + p_ch4_0 + p_co2_0

        return [
            0.01,
            0.001,
            0.05,
            S_va_0,
            S_bu_0,
            S_pro_0,
            S_ac_0,
            1.0e-7,
            1.0e-4,
            S_co2_0,
            S_nh4_0,
            0.0,
            X_PS_ch_ss,
            X_PS_pr_ss,
            X_PS_li_ss,
            X_PF_ch_ss,
            X_PF_pr_ss,
            X_PF_li_ss,
            X_S_ch_0,
            X_S_pr_0,
            X_S_li_0,
            X_I_0,
            0.50,
            0.50,
            0.30,
            0.40,
            0.30,
            1.20,
            0.30,
            S_cation_0,
            S_anion_0,
            S_va_ion_0,
            S_bu_ion_0,
            S_pro_ion_0,
            S_ac_ion_0,
            S_hco3_0,
            S_nh3_0,
            p_h2_0,
            p_ch4_0,
            p_co2_0,
            p_tot_0,
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _has_valid_state_input(self) -> bool:
        """Return True if the ADM1 model has both a state input and a non-empty Q array."""
        state_input = getattr(self.adm1, "_state_input", None)
        q_array = getattr(self.adm1, "_Q", None)
        return state_input is not None and q_array is not None and len(q_array) > 0

    def _compute_indicators(self) -> dict[str, float]:
        """Compute pH, VFA, TAC and the indicators derived from them (Schlattmann 2011).

        Returns:
            Dict with ``pH``, ``VFA`` [g HAc-eq/L], ``TAC`` [g CaCO3/L],
            ``FOS_TAC`` [-], ``TS`` [% FM], the single acids ``acetic_acid``,
            ``propionic_acid``, ``butyric_acid`` and ``valeric_acid`` [g/L] and
            ``acetic_propionic_ratio`` [mol/mol]. ``FOS_TAC`` is NaN whenever
            ``TAC`` is, the ratio when there is no propionic acid.
        """
        st = self.adm1_state
        inhib = ADMParams.get_inhibition_params(self.adm1._R, self.adm1._T_base, self.adm1._T_ad)
        try:
            S_H = ADM1._calc_ph(
                st[_IDX_S_NH4],
                st[_IDX_S_NH3],
                st[_IDX_S_HCO3],
                st[_IDX_S_AC_ION],
                st[_IDX_S_PRO_ION],
                st[_IDX_S_BU_ION],
                st[_IDX_S_VA_ION],
                st[_IDX_S_CATION],
                st[_IDX_S_ANION],
                inhib["K_w"],
            )
            pH = -np.log10(max(float(S_H), 1.0e-14))
        except Exception:  # noqa: BLE001 - numeric fallback to neutral pH if the acid-base solve fails
            pH = 7.0

        # VFA [kg HAc-eq/m³] (Schlattmann 2011)
        M_HAc = 60.0
        COD_AC, COD_PRO, COD_BU, COD_VA = 64.0, 112.0, 160.0, 208.0
        vfa = M_HAc * (
            float(st[_IDX_S_AC]) / COD_AC
            + float(st[_IDX_S_PRO]) / COD_PRO
            + float(st[_IDX_S_BU]) / COD_BU
            + float(st[_IDX_S_VA]) / COD_VA
        )

        # TAC [kg CaCO3/m³] (titration endpoint pH 5; Schlattmann 2011)
        H_pH5 = 1.0e-5
        a_nh4 = inhib["K_a_IN"] / (H_pH5 + inhib["K_a_IN"])
        a_co2 = inhib["K_a_co2"] / (H_pH5 + inhib["K_a_co2"])
        a_ac = inhib["K_a_ac"] / (H_pH5 + inhib["K_a_ac"])
        a_pro = inhib["K_a_pro"] / (H_pH5 + inhib["K_a_pro"])
        a_bu = inhib["K_a_bu"] / (H_pH5 + inhib["K_a_bu"])
        a_va = inhib["K_a_va"] / (H_pH5 + inhib["K_a_va"])

        total_N = float(st[_IDX_S_NH4])
        total_IC = float(st[_IDX_S_CO2])
        total_ac_mol = float(st[_IDX_S_AC]) / COD_AC
        total_pro_mol = float(st[_IDX_S_PRO]) / COD_PRO
        total_bu_mol = float(st[_IDX_S_BU]) / COD_BU
        total_va_mol = float(st[_IDX_S_VA]) / COD_VA
        ion_ac_mol = float(st[_IDX_S_AC_ION]) / COD_AC
        ion_pro_mol = float(st[_IDX_S_PRO_ION]) / COD_PRO
        ion_bu_mol = float(st[_IDX_S_BU_ION]) / COD_BU
        ion_va_mol = float(st[_IDX_S_VA_ION]) / COD_VA

        tac_mol = (
            (float(st[_IDX_S_NH3]) - a_nh4 * total_N)
            + (float(st[_IDX_S_HCO3]) - a_co2 * total_IC)
            + (ion_ac_mol - a_ac * total_ac_mol)
            + (ion_pro_mol - a_pro * total_pro_mol)
            + (ion_bu_mol - a_bu * total_bu_mol)
            + (ion_va_mol - a_va * total_va_mol)
            + float(st[_IDX_S_ANION])
            - float(st[_IDX_S_CATION])
        )
        tac = 50.0 * tac_mol

        if tac <= 0.0:
            # An acid capacity of zero or less is chemically impossible for a
            # digestate at neutral pH: it means the state's strong-ion
            # difference does not match its weak-acid buffer (a state not built
            # by this library), so the ion term of the TAC formula
            # over-subtracts. Reporting NaN keeps
            # the artefact out of FOS/TAC ratios — dividing by a value drifting
            # through zero produced numbers in the 1e9 range — and makes the
            # broken state visible instead of silently plausible.
            if not Digester._tac_warned:
                Digester._tac_warned = True
                warnings.warn(
                    f"Digester '{self.component_id}': TAC <= 0 "
                    f"({tac:.3g} kg CaCO3/m3). The strong-ion difference "
                    f"S_cation-S_anion={float(st[_IDX_S_CATION]) - float(st[_IDX_S_ANION]):.4g} "
                    "kmol/m3 exceeds the carbonate buffer, which the ADM1da TAC "
                    "formula subtracts — usually a sign that the state carries "
                    "too little ammonium. TAC/FOS-TAC reported as NaN.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            tac = float("nan")

        ts = calc_total_solids(st)  # % TS (Proline Teqwave MW 300 surrogate)
        return {
            "pH": pH,
            "VFA": vfa,
            "TAC": tac,
            # FOS/TAC as titrated on site: volatile acids as acetic acid over
            # the carbonate buffer as lime, both in g/L.
            "FOS_TAC": vfa / tac,
            "TS": ts,
            # Single acids as acid mass [g/L] (molar mass over COD per kmol).
            "acetic_acid": total_ac_mol * 60.05,
            "propionic_acid": total_pro_mol * 74.08,
            "butyric_acid": total_bu_mol * 88.11,
            "valeric_acid": total_va_mol * 102.13,
            "acetic_propionic_ratio": total_ac_mol / total_pro_mol if total_pro_mol > 1.0e-12 else float("nan"),
        }

    def _vs_feed(self) -> float:
        """Volatile solids of the fresh substrate fed [kg VS/d].

        Returns:
            The VS load of ``Q_substrates``; 0 without feed, and NaN when the
            feedstock cannot give it (no feedstock, or an influent table that
            replaces the substrate composition). Liquid arriving from an
            upstream digester is not fresh substrate and is not counted.
        """
        feedstock = self.feedstock
        if (
            feedstock is None
            or not hasattr(feedstock, "blended_vs_content")
            or getattr(self.adm1, "_influent_df", None) is not None
        ):
            return float("nan")
        q_vol = float(np.sum(feedstock.actual_Q(self.Q_substrates)))
        if q_vol <= 0.0:
            return 0.0
        return float(feedstock.blended_vs_content(self.Q_substrates)) * q_vol

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, t: float, dt: float, inputs: dict[str, Any]) -> dict[str, Any]:
        """
        Integrate the ADM1 ODE by *dt* days and return outputs.

        Inputs may include:
          - ``Q_substrates`` : fresh substrate feed rates [t FM/d]; flow and
            composition of the influent both follow these rates
          - ``Q_in``         : liquid arriving from other tanks [m³/d],
            effluent of an upstream digester and recirculate alike
          - ``state_in``     : 41-element state of that liquid
          - ``Q_recirculation``: share of ``Q_in`` that is recirculate [m³/d]
          - ``T_in``         : temperature of that liquid [K]

        Returns a dict with ``Q_out``, ``state_out``, ``Q_gas``, ``Q_ch4``,
        ``Q_co2``, ``pH``, ``VFA``, ``TAC``, ``TS``, ``HRT`` and the process
        indicators:

          - ``FOS_TAC`` [-], ``acetic_acid``, ``propionic_acid``,
            ``butyric_acid``, ``valeric_acid`` [g/L],
            ``acetic_propionic_ratio`` [mol/mol]
          - ``TAN`` [g N/L], ``NH4_N`` and ``NH3_N`` [mg N/L]
          - ``OLR`` [kg VS/(m³·d)], ``CH4_yield`` [Nm³ CH4/t VS fed] and
            ``CH4_productivity`` [Nm³ CH4/(m³·d)]; the first two refer to
            the fresh substrate fed to this digester and are NaN where that
            is undefined
          - ``X_acidogens``, ``X_acetogens``, ``X_methanogens`` [kg COD/m³]
          - ``inhibition``: dict of the inhibition factors (1 = none), see
            :meth:`pyadm1.core.adm1.ADM1.process_diagnostics`
          - ``P_reaction_heat`` [kW]: heat released by the conversion, see
            :mod:`pyadm1.core.reaction_heat`
          - ``Q_liquid_in`` and ``Q_recirculation`` [m³/d]: liquid received
            from other tanks and the recirculated share of it;
            ``recirculation_ratio`` [-] relates the latter to the fresh feed
          - ``T_liquid_in`` [K] and ``TS_liquid_in`` [% FM]: temperature and
            total solids of that liquid (NaN when unknown), from which a
            connected heating system derives the heat to warm it;
            ``T_out`` [K] is the temperature of the effluent

        ``HRT`` follows the total inflow, recirculate included: it is the
        time the liquid spends in this tank per pass.
        """
        if "Q_substrates" in inputs:
            self.Q_substrates = inputs["Q_substrates"]
        if inputs.get("substrate_quality") is not None:
            self.set_substrate_quality(inputs["substrate_quality"])

        q_liquid_in = 0.0
        q_fresh = 0.0
        t_liquid_in = float("nan")
        ts_liquid_in = float("nan")
        if "state_in" in inputs and "Q_in" in inputs:
            Q_in = float(inputs["Q_in"])
            state_in = inputs["state_in"]

            self.adm1.create_influent(self.Q_substrates, round(t / dt))
            Q_sub = float(np.sum(self.adm1._Q)) if self.adm1._Q is not None else 0.0
            Q_total = Q_in + Q_sub
            q_liquid_in = max(Q_in, 0.0)
            q_fresh = Q_sub
            if inputs.get("T_in") is not None:
                t_liquid_in = float(inputs["T_in"])
            if len(state_in) >= _N_LIQUID_STATE:
                ts_liquid_in = float(calc_total_solids(state_in))

            if Q_total > 0 and len(state_in) >= _N_LIQUID_STATE:
                for idx in range(_N_LIQUID_STATE):
                    c_sub = float(self.adm1._state_input[idx])
                    c_in = float(state_in[idx])
                    self.adm1._state_input[idx] = (c_sub * Q_sub + c_in * Q_in) / Q_total
                # The ODE reads the total volumetric flow from ``_Q`` (sum), so
                # collapse the per-substrate breakdown into a single mixed flow.
                self.adm1._Q = [Q_total]
        else:
            self.adm1.create_influent(self.Q_substrates, round(t / dt))
            q_fresh = float(np.sum(self.adm1._Q)) if self.adm1._Q is not None else 0.0
        q_recirculation = min(max(float(inputs.get("Q_recirculation", 0.0)), 0.0), q_liquid_in)

        # When dynamic volume is enabled, drive Q_out from an overflow weir
        # at V_max instead of letting the ODE enforce volume conservation.
        # V_liq is treated as constant within one ODE step and advanced
        # explicitly afterwards using the cached q_S_loss.
        if self._dynamic_volume:
            V_prev = float(self.adm1.V_liq)
            Q_out_weir = max(0.0, (V_prev - self._V_liq_max) / self._tau_out)
            self.adm1._Q_out_override = Q_out_weir
        else:
            Q_out_weir = None
            self.adm1._Q_out_override = None

        # ODE tolerances default to the accurate truth-generation settings; they can
        # be loosened via env vars (ADM1_SOLVE_RTOL / _ATOL / _MAXSTEP_FRAC) for a
        # faster, slightly-less-accurate integration — e.g. the expensive UKF
        # sigma-point propagation on stiff trajectories (see run_ukf_references.py).
        # ``solver_options`` (see ``pyadm1.settings``) takes precedence over both.
        options = self.solver_options
        rtol = float(options.get("rtol", os.environ.get("ADM1_SOLVE_RTOL", "1e-6")))
        atol = float(options.get("atol", os.environ.get("ADM1_SOLVE_ATOL", "1e-8")))
        max_step_frac = float(options.get("max_step_fraction", os.environ.get("ADM1_SOLVE_MAXSTEP_FRAC", "0.1")))
        result = solve_ivp(
            fun=self.adm1.rhs_callable(),
            t_span=(t, t + dt),
            y0=self.adm1_state,
            method=str(options.get("method", "BDF")),
            rtol=rtol,
            atol=atol,
            max_step=max(max_step_frac * dt, 1.0e-3),
        )
        if not result.success:
            raise RuntimeError(f"ADM1 integration failed in '{self.component_id}': {result.message}")
        self.adm1_state = list(result.y[:, -1])

        # Advance the sludge-volume mass balance now that the ODE has
        # settled and q_S_loss has been cached on the model.
        if self._dynamic_volume:
            Q_in_for_V = float(np.sum(self.adm1._Q)) if self.adm1._Q is not None else 0.0
            q_loss = float(self.adm1._q_S_loss_last)
            V_prev = float(self.adm1.V_liq)
            V_new = max(1.0e-6, V_prev + (Q_in_for_V - Q_out_weir - q_loss) * dt)
            self.adm1.V_liq = V_new
            self.V_liq = V_new
            self.state["V_liq"] = V_new

        q_gas, q_ch4, q_co2, _, _ = self.adm1.calc_gas(
            self.adm1_state[_IDX_P_H2],
            self.adm1_state[_IDX_P_CH4],
            self.adm1_state[_IDX_P_CO2],
            self.adm1_state[_IDX_P_TOTAL],
        )

        indicators = self._compute_indicators()
        diagnostics = self.adm1.process_diagnostics(self.adm1_state)
        vs_feed = self._vs_feed()
        v_liq = float(self.V_liq)
        self.state["adm1_state"] = self.adm1_state
        self.state["Q_gas"] = q_gas
        self.state["Q_ch4"] = q_ch4
        self.state["Q_co2"] = q_co2
        self.state.update(indicators)

        if self._dynamic_volume:
            # Effluent leaving the reactor over this step (overflow weir).
            Q_out = float(Q_out_weir)
        else:
            # Legacy: Q_out tracks Q_in (volume-conservation enforced by the ODE).
            Q_out = float(np.sum(self.adm1._Q)) if self._has_valid_state_input() else float(np.sum(self.Q_substrates))

        # First-order lag for the reported HRT: dHRT/dt + HRT*(Q_in/V_S) = 1.
        # Exact discrete update over dt with piecewise-constant a = Q_in/V_S.
        Q_in_total = float(np.sum(self.adm1._Q)) if self.adm1._Q is not None else 0.0
        hrt_prev = float(self.state.get("HRT", 0.0))
        if Q_in_total > 0.0 and self.V_liq > 0.0:
            a = Q_in_total / self.V_liq
            decay = float(np.exp(-a * dt))
            hrt_new = hrt_prev * decay + (1.0 / a) * (1.0 - decay)
        else:
            hrt_new = hrt_prev + dt
        self.state["HRT"] = hrt_new

        self.outputs_data = {
            "Q_out": Q_out,
            "state_out": self.adm1_state,
            "Q_gas": float(q_gas),
            "Q_ch4": float(q_ch4),
            "Q_co2": float(q_co2),
            "pH": indicators["pH"],
            "VFA": indicators["VFA"],
            "TAC": indicators["TAC"],
            "TS": indicators["TS"],
            "FOS_TAC": indicators["FOS_TAC"],
            "acetic_acid": indicators["acetic_acid"],
            "propionic_acid": indicators["propionic_acid"],
            "butyric_acid": indicators["butyric_acid"],
            "valeric_acid": indicators["valeric_acid"],
            "acetic_propionic_ratio": indicators["acetic_propionic_ratio"],
            # Loading and yield, referred to the fresh substrate fed here.
            "OLR": vs_feed / v_liq if v_liq > 0.0 else float("nan"),
            "CH4_yield": float(q_ch4) / (vs_feed / 1000.0) if vs_feed > 0.0 else float("nan"),
            "CH4_productivity": float(q_ch4) / v_liq if v_liq > 0.0 else float("nan"),
            # Biomass groups [kg COD/m³] and inhibition factors (1 = none).
            "X_acidogens": float(sum(self.adm1_state[i] for i in (_IDX_X_SU, _IDX_X_AA, _IDX_X_FA))),
            "X_acetogens": float(sum(self.adm1_state[i] for i in (_IDX_X_C4, _IDX_X_PRO))),
            "X_methanogens": float(sum(self.adm1_state[i] for i in (_IDX_X_AC, _IDX_X_H2))),
            "inhibition": diagnostics["inhibition"],
            # Heat the conversion releases in the liquid [kW], counted by a
            # connected HeatingSystem against its demand.
            "P_reaction_heat": reaction_heat_kw(diagnostics["rates"], self.adm1._kinetic, self.adm1._fractions, v_liq),
            # Liquid received from other tanks and the recirculated share of
            # it. Temperature and solids let a HeatingSystem warm it up.
            "Q_liquid_in": q_liquid_in,
            "Q_recirculation": q_recirculation,
            "recirculation_ratio": q_recirculation / q_fresh if q_fresh > 0.0 else float("nan"),
            "T_liquid_in": t_liquid_in,
            "TS_liquid_in": ts_liquid_in,
            "T_out": float(self.T_ad),
            "HRT": float(hrt_new),
            "V_liq": float(self.V_liq),
            "Q_gas_to_storage_m3_per_day": float(q_gas),
            # Signals for a connected HeatingSystem. The feed is published as
            # ``Q_substrates_fed`` because a plain ``Q_substrates`` would
            # overwrite the feed of any downstream digester that reads it.
            "T_digester": float(self.T_ad),
            "Q_substrates_fed": list(self.Q_substrates),
            # Named ``..._fed`` for the same reason. 1 is the analysed substrate.
            "substrate_quality_fed": (
                list(self.substrate_quality) if self.substrate_quality is not None else [1.0] * len(self.Q_substrates)
            ),
            # Signals for connected sensors.
            "CH4_fraction": float(q_ch4 / q_gas) if q_gas > 0.0 else 0.0,
            "CO2_fraction": float(q_co2 / q_gas) if q_gas > 0.0 else 0.0,
            # Total ammonia nitrogen and its ammonium share [g N/L]
            "TAN": float(self.adm1_state[_IDX_S_NH4]) * 14.0,
            "NH4_N": float(self.adm1_state[_IDX_S_NH4] - self.adm1_state[_IDX_S_NH3]) * 14.0e3,  # mg N/L
            # Free ammonia, the inhibiting share of the TAN [mg N/L]
            "NH3_N": float(self.adm1_state[_IDX_S_NH3]) * 14.0e3,
            # Headspace pressure including water vapour [bar]
            "pressure_bar": float(self.adm1_state[_IDX_P_TOTAL]) + float(self.adm1._p_gas_h2o),
        }
        if self.heat_loss_coefficient is not None:
            self.outputs_data["heat_loss_coefficient"] = self.heat_loss_coefficient
            self.outputs_data["heat_loss_coefficient_ground"] = self.heat_loss_coefficient_ground or 0.0
        return self.outputs_data

    # ------------------------------------------------------------------
    # Calibration parameter API (delegates to the underlying ADM1 instance)
    # ------------------------------------------------------------------

    def apply_calibration_parameters(self, parameters: dict) -> None:
        """Apply calibration overrides to the underlying ADM1 model."""
        self.adm1.set_calibration_parameters(parameters)

    def get_calibration_parameters(self) -> dict:
        """Return currently applied calibration parameters."""
        return self.adm1.get_calibration_parameters()

    def clear_calibration_parameters(self) -> None:
        """Clear all calibration overrides."""
        self.adm1.clear_calibration_parameters()

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the digester to a configuration dictionary."""
        return {
            "component_id": self.component_id,
            "component_type": self.component_type.value,
            "name": self.name,
            "V_liq": self._V_liq_max,
            "V_gas": self.V_gas,
            "T_ad": self.T_ad,
            # An estimated diameter is stored as None so it is re-estimated on
            # load instead of being frozen as if it had been measured.
            "diameter": None if self.diameter_estimated else self.diameter,
            "roof_type": self.roof_type,
            "k_wall": self.k_wall,
            "k_roof": self.k_roof,
            "k_ground": self.k_ground,
            "dynamic_volume": self._dynamic_volume,
            "initial_fill_fraction": self._initial_fill_fraction,
            "outflow_time_constant": self._tau_out,
            "adm1_backend": self.adm1.backend,
            "calibration_parameters": self.get_calibration_parameters(),
            "solver_options": dict(self.solver_options),
            "substrate_quality": None if self.substrate_quality is None else list(self.substrate_quality),
            "inputs": self.inputs,
            "outputs": self.outputs,
            "state": self.state,
        }

    @classmethod
    def from_dict(cls, config: dict[str, Any], feedstock=None) -> Digester:
        """Reconstruct a Digester from a configuration dictionary."""
        digester = cls(
            component_id=config["component_id"],
            feedstock=feedstock,
            V_liq=config.get("V_liq", 1977.0),
            V_gas=config.get("V_gas", 304.0),
            T_ad=config.get("T_ad", 315.15),
            name=config.get("name"),
            dynamic_volume=config.get("dynamic_volume", False),
            initial_fill_fraction=config.get("initial_fill_fraction", 1.0),
            outflow_time_constant=config.get("outflow_time_constant", 1.0),
            backend=config.get("adm1_backend"),
            diameter=config.get("diameter"),
            roof_type=config.get("roof_type", "membrane"),
            k_wall=config.get("k_wall"),
            k_roof=config.get("k_roof"),
            k_ground=config.get("k_ground"),
        )
        digester.inputs = config.get("inputs", [])
        digester.outputs = config.get("outputs", [])
        if config.get("calibration_parameters"):
            digester.apply_calibration_parameters(config["calibration_parameters"])
        digester.solver_options = dict(config.get("solver_options") or {})
        if "state" in config:
            digester.initialize(config["state"])
            # Restore the live sludge volume after initialize() applied the
            # nominal initial_fill_fraction.
            if digester._dynamic_volume and "V_liq" in config["state"]:
                V_curr = float(config["state"]["V_liq"])
                digester.V_liq = V_curr
                digester.adm1.V_liq = V_curr
                digester.state["V_liq"] = V_curr
        if config.get("substrate_quality") is not None:
            digester.set_substrate_quality(config["substrate_quality"])
        return digester
