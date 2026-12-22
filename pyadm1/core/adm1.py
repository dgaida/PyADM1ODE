# pyadm1/core/adm1.py
"""
ADM1da model implementation.

This module implements **ADM1da** (Schlattmann 2011), an agricultural-biogas
extension of ADM1 (Batstone et al. 2002) that replaces the single composite
disintegration variable (X_xc) with a two-pool sub-fraction approach and adds
temperature-dependent kinetics plus modified inhibition.

Independent re-implementation; published parameter values are cited from
Schlattmann (2011) / SIMBA# biogas 4.2 Tutorial.

State vector (41 variables)
----------------------------
Dissolved (0–11):
    0  S_su       monosaccharides              [kg COD m⁻³]
    1  S_aa       amino acids                  [kg COD m⁻³]
    2  S_fa       long-chain fatty acids        [kg COD m⁻³]
    3  S_va       total valerate               [kg COD m⁻³]
    4  S_bu       total butyrate               [kg COD m⁻³]
    5  S_pro      total propionate             [kg COD m⁻³]
    6  S_ac       total acetate                [kg COD m⁻³]
    7  S_h2       dissolved hydrogen           [kg COD m⁻³]
    8  S_ch4      dissolved methane            [kg COD m⁻³]
    9  S_co2      inorganic carbon (S_IC)      [kmol C m⁻³]
   10  S_nh4      inorganic nitrogen (S_IN)    [kmol N m⁻³]
   11  S_I        soluble inerts               [kg COD m⁻³]

Particulate sub-fractions (12–21):
   12  X_PS_ch    slow-disint. carbohydrates   [kg COD m⁻³]
   13  X_PS_pr    slow-disint. proteins        [kg COD m⁻³]
   14  X_PS_li    slow-disint. lipids          [kg COD m⁻³]
   15  X_PF_ch    fast-disint. carbohydrates   [kg COD m⁻³]
   16  X_PF_pr    fast-disint. proteins        [kg COD m⁻³]
   17  X_PF_li    fast-disint. lipids          [kg COD m⁻³]
   18  X_S_ch     hydrolysable carbohydrates   [kg COD m⁻³]
   19  X_S_pr     hydrolysable proteins        [kg COD m⁻³]
   20  X_S_li     hydrolysable lipids          [kg COD m⁻³]
   21  X_I        particulate inerts           [kg COD m⁻³]

Biomass (22–28):
   22  X_su       sugar degraders              [kg COD m⁻³]
   23  X_aa       amino-acid degraders         [kg COD m⁻³]
   24  X_fa       LCFA degraders               [kg COD m⁻³]
   25  X_c4       valerate/butyrate degraders  [kg COD m⁻³]
   26  X_pro      propionate degraders         [kg COD m⁻³]
   27  X_ac       acetate degraders            [kg COD m⁻³]
   28  X_h2       hydrogen degraders           [kg COD m⁻³]

Charge balance (29–36):
   29  S_cation   strong-base cations          [kmol m⁻³]
   30  S_anion    strong-acid anions           [kmol m⁻³]
   31  S_va_ion   valerate ion                 [kg COD m⁻³]
   32  S_bu_ion   butyrate ion                 [kg COD m⁻³]
   33  S_pro_ion  propionate ion               [kg COD m⁻³]
   34  S_ac_ion   acetate ion                  [kg COD m⁻³]
   35  S_hco3_ion bicarbonate                  [kmol C m⁻³]
   36  S_nh3      free ammonia                 [kmol N m⁻³]

Gas phase (37–40):
   37  p_gas_h2   H₂ partial pressure         [bar]
   38  p_gas_ch4  CH₄ partial pressure        [bar]
   39  p_gas_co2  CO₂ partial pressure        [bar]
   40  pTOTAL     total gas pressure          [bar]

Influent format (set via set_influent_dataframe)
------------------------------------------------
DataFrame with columns:
    S_su … S_nh3 (indices 0–36), Q [m³ d⁻¹]
    → 38 columns total (no gas-phase states in influent).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from pyadm1.core.adm_params import ADMParams

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Influent column names — defined here (not in feedstock) so that ADM1 can be
# imported without touching the substrates package, avoiding circular imports.
# --------------------------------------------------------------------------
INFLUENT_COLUMNS = [
    "S_su",
    "S_aa",
    "S_fa",
    "S_va",
    "S_bu",
    "S_pro",
    "S_ac",
    "S_h2",
    "S_ch4",
    "S_co2",
    "S_nh4",
    "S_I",
    "X_PS_ch",
    "X_PS_pr",
    "X_PS_li",
    "X_PF_ch",
    "X_PF_pr",
    "X_PF_li",
    "X_S_ch",
    "X_S_pr",
    "X_S_li",
    "X_I",
    "X_su",
    "X_aa",
    "X_fa",
    "X_c4",
    "X_pro",
    "X_ac",
    "X_h2",
    "S_cation",
    "S_anion",
    "S_va_ion",
    "S_bu_ion",
    "S_pro_ion",
    "S_ac_ion",
    "S_hco3_ion",
    "S_nh3",
    "Q",
]

# --------------------------------------------------------------------------
# State-vector index constants
# --------------------------------------------------------------------------
_IDX_S_SU = 0
_IDX_S_AA = 1
_IDX_S_FA = 2
_IDX_S_VA = 3
_IDX_S_BU = 4
_IDX_S_PRO = 5
_IDX_S_AC = 6
_IDX_S_H2 = 7
_IDX_S_CH4 = 8
_IDX_S_CO2 = 9
_IDX_S_NH4 = 10
_IDX_S_I = 11
_IDX_X_PS_CH = 12
_IDX_X_PS_PR = 13
_IDX_X_PS_LI = 14
_IDX_X_PF_CH = 15
_IDX_X_PF_PR = 16
_IDX_X_PF_LI = 17
_IDX_X_S_CH = 18
_IDX_X_S_PR = 19
_IDX_X_S_LI = 20
_IDX_X_I = 21
_IDX_X_SU = 22
_IDX_X_AA = 23
_IDX_X_FA = 24
_IDX_X_C4 = 25
_IDX_X_PRO = 26
_IDX_X_AC = 27
_IDX_X_H2 = 28
_IDX_S_CATION = 29
_IDX_S_ANION = 30
_IDX_S_VA_ION = 31
_IDX_S_BU_ION = 32
_IDX_S_PRO_ION = 33
_IDX_S_AC_ION = 34
_IDX_S_HCO3 = 35
_IDX_S_NH3 = 36
_IDX_P_H2 = 37
_IDX_P_CH4 = 38
_IDX_P_CO2 = 39
_IDX_P_TOTAL = 40

STATE_SIZE = 41

# --------------------------------------------------------------------------
# Total-solids (TS) surrogate — Proline Teqwave MW 300 (microwave, % TS)
# --------------------------------------------------------------------------
# COD-to-volatile-solids conversion per organic class [g COD / g VS] and the
# volatile/total-solids ratio (mineral/ash fraction). Digestate density ~ water,
# so a dry-matter concentration in g/L maps to % TS via 1 % = 10 g/L.
_CODVS_CH, _CODVS_PR, _CODVS_LI, _CODVS_BIO = 1.03, 1.5, 2.9, 1.42
_VS_TS_RATIO = 0.80  # oTS/TS (adds ~20 % mineral/ash)
_TS_PCT_PER_GL = 0.1  # g/L -> % TS at ~ water density


#: Order of the process rates returned by :meth:`ADM1._process_rates` [kg COD/(m³·d)].
PROCESS_RATE_NAMES: tuple[str, ...] = (
    "dis_PS_ch",
    "dis_PS_pr",
    "dis_PS_li",
    "dis_PF_ch",
    "dis_PF_pr",
    "dis_PF_li",
    "hyd_ch",
    "hyd_pr",
    "hyd_li",
    "su",
    "aa",
    "fa",
    "c4_va",
    "c4_bu",
    "pro",
    "ac",
    "h2",
    "dec_su",
    "dec_aa",
    "dec_fa",
    "dec_c4",
    "dec_pro",
    "dec_ac",
    "dec_h2",
)

#: Order of the inhibition factors returned by :meth:`ADM1._process_rates`.
INHIBITION_NAMES: tuple[str, ...] = (
    "I_IN",
    "I_pH_aa",
    "I_pH_ac",
    "I_pH_h2",
    "I_h2_fa",
    "I_h2_c4",
    "I_h2_pro",
    "I_nh3",
    "I_nh3_pro",
    "I_co2_h2",
    "I_HPr",
    "I_HAc",
    "I_su",
    "I_aa",
    "I_fa",
    "I_c4",
    "I_pro",
    "I_ac",
    "I_h2",
)


def calc_total_solids(state) -> float:
    """Total solids [% mass] from an ADM1da state — Proline Teqwave MW 300 surrogate.

    Sums the particulate + non-volatile soluble COD pools, converts COD -> VS per
    organic class, adds the mineral/ash fraction (VS/TS ratio) and expresses the
    dry-matter concentration as a mass percent. Volatile acids and dissolved gases
    are excluded (they escape at 105 °C drying).
    """
    s = state
    ch = float(s[_IDX_X_PS_CH] + s[_IDX_X_PF_CH] + s[_IDX_X_S_CH])
    pr = float(s[_IDX_X_PS_PR] + s[_IDX_X_PF_PR] + s[_IDX_X_S_PR])
    li = float(s[_IDX_X_PS_LI] + s[_IDX_X_PF_LI] + s[_IDX_X_S_LI])
    bio = float(
        s[_IDX_X_I] + s[_IDX_X_SU] + s[_IDX_X_AA] + s[_IDX_X_FA] + s[_IDX_X_C4] + s[_IDX_X_PRO] + s[_IDX_X_AC] + s[_IDX_X_H2]
    )
    sol = float(s[_IDX_S_SU] + s[_IDX_S_AA] + s[_IDX_S_FA] + s[_IDX_S_I])
    vs = ch / _CODVS_CH + pr / _CODVS_PR + li / _CODVS_LI + (bio + sol) / _CODVS_BIO
    return vs / _VS_TS_RATIO * _TS_PCT_PER_GL


# --------------------------------------------------------------------------
# Right-hand-side backend selection
# --------------------------------------------------------------------------
_VALID_BACKENDS = ("numpy", "torch")

# Process-wide default backend. ADM1 instances that don't pass ``backend``
# explicitly fall back to this. Flip it once (``set_default_adm1_backend(
# "torch")``) to route a whole run through the differentiable PyTorch backend
# without touching every construction site.
_DEFAULT_BACKEND = "numpy"


def set_default_adm1_backend(backend: str) -> None:
    """Set the process-wide default ADM1 right-hand-side backend.

    Args:
        backend: ``"numpy"`` (default) or ``"torch"``.
    """
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"Unknown ADM1 backend: {backend!r} (expected 'numpy' or 'torch').")
    global _DEFAULT_BACKEND  # noqa: PLW0603 - process-wide backend selector
    _DEFAULT_BACKEND = backend


def get_default_adm1_backend() -> str:
    """Return the process-wide default ADM1 backend."""
    return _DEFAULT_BACKEND


def get_state_zero_from_csv(csv_file: str) -> list[float]:
    """
    Load an ADM1 initial state vector from a CSV file.

    The CSV must have columns matching ``INFLUENT_COLUMNS`` (without ``Q``)
    plus the four gas-phase columns (p_gas_h2, p_gas_ch4, p_gas_co2, pTOTAL).
    """
    df = pd.read_csv(csv_file)
    state = []
    liquid_cols = INFLUENT_COLUMNS[:-1]  # drop Q
    for col in liquid_cols:
        state.append(float(df[col].iloc[0]))
    for col in ("p_gas_h2", "p_gas_ch4", "p_gas_co2", "pTOTAL"):
        state.append(float(df[col].iloc[0]))
    return state


#: Rate families a :attr:`ADM1.rate_hook` can scale, in the order of the factor
#: vector it returns. Each entry multiplies every process rate of that family:
#: the two disintegration constants (all three ch/pr/li fractions each), the
#: three hydrolysis constants, the seven uptake rates and all seven decay rates.
RATE_FAMILIES: tuple[str, ...] = (
    "dis_PS",
    "dis_PF",
    "hyd_ch",
    "hyd_pr",
    "hyd_li",
    "su",
    "aa",
    "fa",
    "c4",
    "pro",
    "ac",
    "h2",
    "dec",
)


class ADM1:
    """
    ADM1da – 41-state ODE system.

    Implements the sub-fraction disintegration/hydrolysis approach,
    temperature-dependent kinetics, and modified inhibition kinetics
    described in Schlattmann (2011); SIMBA# biogas 4.2 Tutorial.

    Usage
    -----
    >>> from pyadm1 import Feedstock
    >>> fs = Feedstock([...], feeding_freq=24)
    >>> adm = ADM1(fs, V_liq=1200, V_gas=216, T_ad=315.15)
    >>> adm.create_influent(Q=[11.4, 6.1], i=0)
    >>> state0 = [0.01] * STATE_SIZE
    >>> dydt = adm.ADM_ODE(0.0, state0)
    """

    def __init__(
        self,
        feedstock,
        V_liq: float = 1977.0,
        V_gas: float = 304.0,
        T_ad: float = 315.15,
        backend: str | None = None,
    ) -> None:
        """
        Initialize the ADM1 model.

        Parameters
        ----------
        feedstock : Feedstock
            Feedstock object (used by ``create_influent`` when no external
            influent DataFrame has been provided via ``set_influent_dataframe``).
        V_liq : float
            Liquid digester volume [m³].
        V_gas : float
            Gas headspace volume [m³].
        T_ad : float
            Operating temperature [K] (default 315.15 K = 42 °C, matching
            :meth:`PlantConfigurator.add_digester` and :class:`Digester`).
        backend : str, optional
            Right-hand-side backend used for integration: ``"numpy"``
            evaluates :meth:`ADM_ODE`; ``"torch"`` evaluates the equivalent
            differentiable PyTorch implementation
            (:func:`pyadm1.core.adm1_torch.adm1da_rhs_torch`). Both produce the
            same values; ``"torch"`` requires PyTorch to be installed. When
            ``None`` (default) the process-wide default is used (see
            :func:`set_default_adm1_backend`). Select the callable via
            :meth:`rhs_callable`.
        """
        resolved_backend = backend if backend is not None else _DEFAULT_BACKEND
        if resolved_backend not in _VALID_BACKENDS:
            raise ValueError(f"Unknown ADM1 backend: {resolved_backend!r} (expected 'numpy' or 'torch').")
        self.backend = resolved_backend
        # --- Reactor volumes ---
        self.V_liq = V_liq
        self._V_gas = V_gas
        self._V_ad = V_liq + V_gas

        # --- Physical constants ---
        self._R = 0.08314  # bar·m³·kmol⁻¹·K⁻¹
        self._T_base = 298.15  # 25 °C reference
        self._p_atm = 1.013
        # Pressure the headspace vents against [bar]. The wet headspace (dry
        # gas plus water vapour) settles at this value.
        self._p_ext = self._p_atm

        # --- Feedstock / influent ---
        self._feedstock = feedstock
        self._Q: list[float] | None = None
        self._state_input: list[float] | None = None

        # --- Calibration overrides ---
        # Must exist before _apply_temperature: that method re-applies the
        # overrides on top of the freshly temperature-corrected defaults.
        self._calibration_params: dict = {}

        # --- Result-tracking lists ---
        self._Q_GAS: list[float] = []
        self._Q_CH4: list[float] = []
        self._Q_CO2: list[float] = []
        self._Q_H2O: list[float] = []
        self._P_GAS: list[float] = []
        self._pH_l: list[float] = []
        self._FOSTAC: list[float] = []
        self._AcvsPro: list[float] = []
        self._VFA: list[float] = []
        self._TAC: list[float] = []

        # --- Stoichiometric / fraction parameters (temperature-independent) ---
        self._stoich = ADMParams.get_stoichiometric_params()
        self._fractions = ADMParams.get_product_fractions()

        # --- Temperature and everything derived from it ---
        # Single entry point, shared with the T_ad setter, so construction and
        # a later temperature change can never drift apart.
        self._apply_temperature(T_ad)

        # Gas volumes are reported at standard conditions after DIN 1343
        # (0 °C, 1.01325 bar), the same reference the methane potential uses.
        self._T_gas_norm = 273.15
        self._P_gas_norm = 1.01325
        self._NQ = 1000.0 * self._P_gas_norm / (self._R * self._T_gas_norm)

        # Pressure threshold for linearised gas-outlet pipe formula [bar].
        self._dP_min_pipe = 1.0e-3

        # Optional external influent DataFrame. Only an explicit
        # ``set_influent_dataframe`` call sets it; the feedstock blend is never
        # cached here, otherwise a later change of the substrate mix would
        # only change the flow.
        self._influent_df: pd.DataFrame | None = None

        # Influent / sludge densities (used by ``create_influent`` only).
        self._rho_in: float = 1000.0
        self._rho_sludge: float = 1000.0

        # When ``_Q_out_override`` is not None, ADM_ODE uses it for the sludge
        # outflow instead of the default ``q_in - q_S_loss`` formula. The
        # caller is then responsible for advancing V_liq between ODE steps.
        # ``_q_S_loss_last`` caches the most recent q_S_loss so the caller
        # can integrate the volume balance externally.
        self._Q_out_override: float | None = None
        self._q_S_loss_last: float = 0.0

        # Optional scaling of the process rates by family. A callable
        # ``rate_hook(state, S_H, q_ad) -> factors`` returning one multiplicative
        # factor per entry of :data:`RATE_FAMILIES`; ``None`` leaves the nominal
        # kinetics untouched. Both backends honour it.
        self.rate_hook = None

    # ------------------------------------------------------------------
    # Temperature
    # ------------------------------------------------------------------

    def _apply_temperature(self, T_ad: float) -> None:
        """
        Set ``T_ad`` and recompute every quantity derived from it.

        These depend on the operating temperature: ``_RT``, the
        temperature-corrected kinetics, the inhibition parameters and the
        gas parameters. Recomputing them anywhere but here is how the
        object ends up reporting one temperature while simulating another --
        therefore ``__init__`` and the ``T_ad`` setter both route through this
        method.

        Calibration overrides are re-applied afterwards: they are stated
        relative to the temperature-corrected defaults, and those defaults have
        just moved.
        """
        if not 273.15 < float(T_ad) < 373.15:
            raise ValueError(
                f"T_ad={T_ad} is outside 273.15-373.15 K. The temperature is given in Kelvin (e.g. 315.15 for 42 °C)."
            )
        self._T_ad = float(T_ad)

        self._RT = self._R * self._T_ad

        base_kinetic = ADMParams.get_kinetic_params()
        theta = ADMParams.get_temperature_factors()
        # Snapshot of the temperature-corrected defaults so calibration
        # overrides can be reverted cleanly by clear_calibration_parameters().
        self._kinetic_default = ADMParams.apply_temperature_corrections(base_kinetic, theta, self._T_ad)
        self._kinetic = dict(self._kinetic_default)

        self._inhib_params = ADMParams.get_inhibition_params(self._R, self._T_base, self._T_ad)

        p_gas_h2o, k_p, k_L_a, K_H_co2, K_H_ch4, K_H_h2 = ADMParams.getADMgasparams(self._R, self._T_base, self._T_ad)
        self._p_gas_h2o = p_gas_h2o
        self._k_p = k_p
        self._k_L_a = k_L_a
        self._K_H_co2 = K_H_co2
        self._K_H_ch4 = K_H_ch4
        self._K_H_h2 = K_H_h2
        self._K_H_co2_default = K_H_co2
        self._K_H_ch4_default = K_H_ch4
        self._K_H_h2_default = K_H_h2
        self._K_H_nh3 = ADMParams.get_nh3_henry_constant(self._R, self._T_base, self._T_ad)

        if self._calibration_params:
            self.set_calibration_parameters(dict(self._calibration_params))

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        """Short identifier for this model variant."""
        return "ADM1"

    @property
    def p_ext(self) -> float:
        """Pressure the headspace vents against [bar].

        The wet headspace settles at this pressure; the dry gas therefore
        holds ``p_ext`` minus the water vapour pressure. The default is the
        atmospheric pressure; a gas system with back pressure raises it.
        """
        return self._p_ext

    @p_ext.setter
    def p_ext(self, value: float) -> None:
        """Set the pressure the headspace vents against [bar].

        Args:
            value (float): Absolute pressure [bar], above the water vapour
                pressure at the operating temperature.

        Raises:
            ValueError: If ``value`` leaves no room for dry gas.
        """
        if not float(value) > self._p_gas_h2o:
            raise ValueError(f"p_ext={value} bar is not above the water vapour pressure ({self._p_gas_h2o:.4f} bar).")
        self._p_ext = float(value)

    @property
    def T_ad(self) -> float:
        """Operating temperature [K]."""
        return self._T_ad

    @T_ad.setter
    def T_ad(self, value: float) -> None:
        """
        Change the operating temperature and recompute all derived constants.

        The current ADM1 state vector is left untouched -- the reactor is
        assumed to be brought to the new temperature, and the biology follows
        as a transient. Use :meth:`Digester.set_temperature` with
        ``rebuild_state=True`` to re-derive the steady state instead.
        """
        self._apply_temperature(value)

    #: Quality of each substrate relative to its analysis; ``None`` for the
    #: analysed substrates. A class-level default, so that a model unpickled
    #: from an older release behaves as before.
    _substrate_quality: list[float] | None = None

    @property
    def substrate_quality(self) -> list[float] | None:
        """Quality of each substrate relative to its analysis; ``None`` for the analysed substrates."""
        return None if self._substrate_quality is None else list(self._substrate_quality)

    def set_substrate_quality(self, quality: list[float] | None) -> None:
        """
        Set the quality of the substrates the influent is blended from.

        Args:
            quality: One factor per substrate, the share of its degradable
                organic matter that is still there (1 = as analysed); see
                :meth:`pyadm1.substrates.Feedstock.blended_concentrations`.
                ``None`` returns to the analysed substrates. It acts on the
                feedstock blend; an influent DataFrame set by hand is not
                changed.
        """
        self._substrate_quality = None if quality is None else [float(value) for value in quality]

    @property
    def feedstock(self):
        """Feedstock object (``None`` until one is attached)."""
        return self._feedstock

    @feedstock.setter
    def feedstock(self, value) -> None:
        """
        Attach or replace the feedstock.

        The influent blend is derived from the feedstock on every
        ``create_influent()`` call, so the new feedstock takes effect on the
        next step.  An external influent DataFrame, if one was set, keeps
        precedence; :meth:`Digester.set_feedstock` clears it and can also
        rebuild the initial state.
        """
        self._feedstock = value

    @property
    def Q_GAS(self) -> list[float]:
        """History of total biogas flow rate [m^3/d]."""
        return self._Q_GAS

    @property
    def Q_CH4(self) -> list[float]:
        """History of methane flow rate [m^3/d]."""
        return self._Q_CH4

    @property
    def Q_CO2(self) -> list[float]:
        """History of carbon dioxide flow rate [m^3/d]."""
        return self._Q_CO2

    @property
    def Q_H2O(self) -> list[float]:
        """History of water-vapour flow rate [m^3/d]."""
        return self._Q_H2O

    @property
    def P_GAS(self) -> list[float]:
        """History of total headspace pressure [bar]."""
        return self._P_GAS

    @property
    def pH_l(self) -> list[float]:
        """History of liquid-phase pH."""
        return self._pH_l

    @property
    def VFA_TA(self) -> list[float]:
        """History of the VFA/TA (FOS/TAC) ratio."""
        return self._FOSTAC

    @property
    def AcvsPro(self) -> list[float]:
        """History of the acetate-to-propionate ratio."""
        return self._AcvsPro

    @property
    def VFA(self) -> list[float]:
        """History of total volatile fatty acid concentration [kg HAc-eq/m^3]."""
        return self._VFA

    @property
    def TAC(self) -> list[float]:
        """History of total alkalinity (TAC)."""
        return self._TAC

    def get_state_size(self) -> int:
        """Return the number of state variables: 41."""
        return STATE_SIZE

    # ------------------------------------------------------------------
    # Calibration parameter API
    # ------------------------------------------------------------------

    def set_calibration_parameters(self, parameters: dict) -> None:
        """Set calibration overrides for kinetic / gas parameters.

        Kinetic-rate keys (``k_m_*``, ``k_hyd_*``, ``k_dis_*``, ``Y_*``,
        ``K_S_*``, ``k_dec_*``) are applied directly into the live kinetic
        dict consumed by the ODE. Henry-constant keys (``K_H_co2``,
        ``K_H_ch4``, ``K_H_h2``) overwrite the corresponding attributes.
        ``k_p`` and ``k_L_a`` continue to be looked up from
        ``self._calibration_params`` at their respective call sites.
        """
        self._calibration_params.update(parameters)
        for key, value in parameters.items():
            if key in self._kinetic_default:
                self._kinetic[key] = float(value)
            elif key == "K_H_co2":
                self._K_H_co2 = float(value)
            elif key == "K_H_ch4":
                self._K_H_ch4 = float(value)
            elif key == "K_H_h2":
                self._K_H_h2 = float(value)

    def clear_calibration_parameters(self) -> None:
        """Clear all calibration parameters and restore defaults."""
        self._calibration_params = {}
        self._kinetic = dict(self._kinetic_default)
        self._K_H_co2 = self._K_H_co2_default
        self._K_H_ch4 = self._K_H_ch4_default
        self._K_H_h2 = self._K_H_h2_default

    def get_calibration_parameters(self) -> dict:
        """Return a copy of the current calibration parameters."""
        return self._calibration_params.copy()

    def get_effective_parameters(self) -> dict[str, float]:
        """The parameter values the ODE currently uses.

        Unlike :meth:`get_calibration_parameters`, which lists only the
        overrides, this returns every parameter a calibration may set with its
        current value: the temperature-corrected kinetic parameters, the Henry
        constants and the gas transfer parameters ``k_p`` and ``k_L_a``.

        Returns:
            ``{name: value}`` for every name in
            :meth:`ADMParams.calibration_parameter_names`.
        """
        values = {key: float(value) for key, value in self._kinetic.items()}
        values["K_H_co2"] = float(self._K_H_co2)
        values["K_H_ch4"] = float(self._K_H_ch4)
        values["K_H_h2"] = float(self._K_H_h2)
        for key, default in (("k_p", self._k_p), ("k_L_a", self._k_L_a)):
            override = self._calibration_params.get(key)
            values[key] = float(default if override is None else override)
        return values

    # ------------------------------------------------------------------
    # Gas calculation
    # ------------------------------------------------------------------

    def calc_gas(
        self,
        pi_Sh2: float,
        pi_Sch4: float,
        pi_Sco2: float,
        pTOTAL: float,
    ) -> tuple[float, float, float, float, float]:
        """
        Dry biogas flows at standard conditions (0 °C, 1.01325 bar; DIN 1343).

        The flows are those the gas-phase ODE removes from the headspace, so
        they close the COD balance: the outflow is split by the dry partial
        pressures, and methane, carbon dioxide and hydrogen add up to
        ``q_gas``. This is the gas a dried sample in an analyser shows, and
        the reference volume is the one ``BMP`` is given in.

        Args:
            pi_Sh2 (float): Partial pressure of hydrogen [bar].
            pi_Sch4 (float): Partial pressure of methane [bar].
            pi_Sco2 (float): Partial pressure of carbon dioxide [bar].
            pTOTAL (float): Total pressure of the dry gas [bar].

        Returns:
            Tuple[float, float, float, float, float]: ``q_gas`` (dry biogas),
                ``q_ch4``, ``q_co2`` [Nm³/d], ``q_h2o`` (water vapour that
                leaves with the saturated gas, in addition to ``q_gas``)
                [Nm³/d] and ``p_gas`` (sum of the dry partial pressures) [bar].
        """
        k_p = self._k_p
        if self._calibration_params.get("k_p") is not None:
            k_p = float(self._calibration_params["k_p"])

        # The headspace is saturated with water vapour, which adds to the
        # pressure that drives the outflow.
        p_total_wet = pTOTAL + self._p_gas_h2o
        q_gas = max(
            k_p * (p_total_wet - self._p_ext) / (self._RT / 1000.0 * self._NQ) * self.V_liq,
            0.0,
        )

        p_gas = pi_Sh2 + pi_Sch4 + pi_Sco2
        if p_gas > 0.0:
            q_ch4 = max(q_gas * (pi_Sch4 / p_gas), 0.0)
            q_co2 = max(q_gas * (pi_Sco2 / p_gas), 0.0)
            q_h2o = max(q_gas * (self._p_gas_h2o / p_gas), 0.0)
        else:
            q_ch4 = 0.0
            q_co2 = 0.0
            q_h2o = 0.0

        return q_gas, q_ch4, q_co2, q_h2o, p_gas

    # ------------------------------------------------------------------
    # Influent setup
    # ------------------------------------------------------------------

    def set_influent_dataframe(self, df: pd.DataFrame) -> None:
        """
        Store an external ADM1 influent DataFrame.

        The DataFrame must have columns matching ``INFLUENT_COLUMNS`` (37
        liquid-state columns + Q).  Once set, ``create_influent()`` reads the
        influent *composition* from this DataFrame instead of blending it from
        the feedstock, so the composition no longer follows the ``Q`` passed
        to ``create_influent()`` -- only the flow does.

        Use this for an influent that does not come from the substrate
        library (measured influent, a time series, a fixed reference mix).
        With a :class:`Feedstock` attached there is no need to call it: the
        blend is derived from the current ``Q`` on every step.  Call
        :meth:`clear_influent_dataframe` to return to that behaviour.
        """
        missing = [c for c in INFLUENT_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Influent DataFrame missing columns: {missing}")
        self._influent_df = df.reset_index(drop=True)

    def clear_influent_dataframe(self) -> None:
        """Drop an external influent DataFrame; the feedstock blend applies again."""
        self._influent_df = None

    def set_influent_density(self, rho_in: float, rho_sludge: float = 1000.0) -> None:
        """Retained for API compatibility; stored but no longer affects Q_out."""
        self._rho_in = float(rho_in)
        self._rho_sludge = float(rho_sludge)

    def create_influent(
        self,
        Q: list[float],
        i: int,
        rho: list[float] | None = None,
    ) -> None:
        """
        Build the influent vector for time step *i*.

        With a :class:`Feedstock` attached, the influent composition is the
        flow-weighted blend of the substrates at the given ``Q``, recomputed
        on every call: a changed substrate mix changes the composition, not
        only the flow.

        An external influent DataFrame set via ``set_influent_dataframe()``
        takes precedence; row ``min(i, last)`` then supplies the composition
        and ``Q`` only supplies the flow.

        Args:
            Q: Feed rates per substrate, in the unit of ``Q_substrates``.
            i: Time-step index; selects the row of an external DataFrame.
            rho: Per-substrate densities [kg/m³] to derive the influent
                density from; defaults to the feedstock's own densities.

        Raises:
            RuntimeError: When neither a feedstock nor an influent DataFrame
                is available.
        """
        if self._feedstock is None and self._influent_df is None:
            raise RuntimeError(
                "ADM1 has no influent source: attach a Feedstock (Digester.set_feedstock / "
                "PlantConfigurator.set_feedstock) or provide one via set_influent_dataframe()."
            )
        has_feedstock_blend = hasattr(self._feedstock, "blended_concentrations")
        Q_actual = self._feedstock.actual_Q(Q) if hasattr(self._feedstock, "actual_Q") else list(Q)
        self._Q = Q_actual
        q_total = sum(Q_actual)
        if rho is not None and len(rho) == len(Q_actual):
            if q_total > 0.0:
                self._rho_in = sum(q * r for q, r in zip(Q_actual, rho)) / q_total
        elif has_feedstock_blend and q_total > 0.0 and self._influent_df is None:
            self._rho_in = float(self._feedstock.blended_density(Q))

        keys = INFLUENT_COLUMNS[:-1]
        if self._influent_df is not None:
            max_i = len(self._influent_df) - 1
            row = self._influent_df.iloc[min(i, max_i)]
            self._state_input = row[keys].tolist()
        elif has_feedstock_blend:
            if self._substrate_quality is None:
                blend = self._feedstock.blended_concentrations(Q)
            else:
                blend = self._feedstock.blended_concentrations(Q, quality=self._substrate_quality)
            self._state_input = [float(blend[k]) for k in keys]
        else:
            df = self._feedstock.get_influent_dataframe(Q)
            max_i = len(df) - 1
            row = df.iloc[min(i, max_i)]
            self._state_input = row[keys].tolist()

    # ------------------------------------------------------------------
    # ODE system
    # ------------------------------------------------------------------

    def rhs_callable(self):
        """Return the ``fun(t, y)`` right-hand side for the selected backend.

        Use this instead of referencing :meth:`ADM_ODE` directly when the
        backend must be switchable. For ``backend="numpy"`` this returns
        :meth:`ADM_ODE` unchanged (so the default path is byte-identical). For
        ``backend="torch"`` it returns a scipy-compatible adapter around the
        differentiable PyTorch right-hand side, which produces the same values.

        The torch adapter snapshots the model parameters once (they are
        constant within a scipy step, exactly as the numpy model treats them),
        so build a fresh callable at the start of each integration step.
        """
        if self.backend == "numpy":
            return self.ADM_ODE
        if self.backend == "torch":
            # Lazy import so numpy-only users never need PyTorch installed.
            from pyadm1.core.adm1_torch import make_scipy_rhs

            return make_scipy_rhs(self)
        raise ValueError(f"Unknown ADM1 backend: {self.backend!r} (expected 'numpy' or 'torch').")

    def _process_rates(self, state, q_ad: float):
        """Hydrogen-ion concentration, inhibition factors and process rates of a state.

        Shared by :meth:`ADM_ODE` and :meth:`process_diagnostics`, so that the
        reported rates are the ones the model integrates.

        Args:
            state: 41-element ADM1da state vector.
            q_ad: Influent volume flow [m³/d], handed to ``rate_hook``.

        Returns:
            Tuple ``(S_H, S_co2_free, rates, inhibition)``: hydrogen-ion
            concentration [kmol/m³], dissolved CO2 [kmol C/m³], the 24 process
            rates [kg COD/(m³·d)] in the order of ``PROCESS_RATE_NAMES`` and the
            inhibition factors in the order of ``INHIBITION_NAMES``.
        """
        S_su = state[_IDX_S_SU]
        S_aa = state[_IDX_S_AA]
        S_fa = state[_IDX_S_FA]
        S_va = state[_IDX_S_VA]
        S_bu = state[_IDX_S_BU]
        S_pro = state[_IDX_S_PRO]
        S_ac = state[_IDX_S_AC]
        S_h2 = state[_IDX_S_H2]
        S_co2 = state[_IDX_S_CO2]
        S_nh4 = state[_IDX_S_NH4]
        X_PS_ch = state[_IDX_X_PS_CH]
        X_PS_pr = state[_IDX_X_PS_PR]
        X_PS_li = state[_IDX_X_PS_LI]
        X_PF_ch = state[_IDX_X_PF_CH]
        X_PF_pr = state[_IDX_X_PF_PR]
        X_PF_li = state[_IDX_X_PF_LI]
        X_S_ch = state[_IDX_X_S_CH]
        X_S_pr = state[_IDX_X_S_PR]
        X_S_li = state[_IDX_X_S_LI]
        X_su = state[_IDX_X_SU]
        X_aa = state[_IDX_X_AA]
        X_fa = state[_IDX_X_FA]
        X_c4 = state[_IDX_X_C4]
        X_pro = state[_IDX_X_PRO]
        X_ac = state[_IDX_X_AC]
        X_h2 = state[_IDX_X_H2]
        S_cation = state[_IDX_S_CATION]
        S_anion = state[_IDX_S_ANION]
        S_va_ion = state[_IDX_S_VA_ION]
        S_bu_ion = state[_IDX_S_BU_ION]
        S_pro_ion = state[_IDX_S_PRO_ION]
        S_ac_ion = state[_IDX_S_AC_ION]
        S_hco3 = state[_IDX_S_HCO3]
        S_nh3 = state[_IDX_S_NH3]
        k = self._kinetic
        ip = self._inhib_params

        # ---- pH (Newton–Raphson charge balance) --------------------------
        S_H = self._calc_ph(
            S_nh4,
            S_nh3,
            S_hco3,
            S_ac_ion,
            S_pro_ion,
            S_bu_ion,
            S_va_ion,
            S_cation,
            S_anion,
            ip["K_w"],
        )
        S_H = max(S_H, 1.0e-14)

        # ---- Inhibition factors ------------------------------------------
        # S_nh4 is the total inorganic nitrogen, S_nh3 a part of it.
        S_IN = S_nh4
        I_IN = S_IN / (ip["K_S_IN"] + S_IN + 1.0e-20)

        I_pH_aa = self._pH_inhib(S_H, ip["K_pH_aa"], n=2)
        I_pH_fa = self._pH_inhib(S_H, ip["K_pH_aa"], n=2)
        I_pH_c4 = self._pH_inhib(S_H, ip["K_pH_aa"], n=2)
        I_pH_pro = self._pH_inhib(S_H, ip["K_pH_aa"], n=2)
        I_pH_ac = self._pH_inhib(S_H, ip["K_pH_ac"], n=3)
        I_pH_h2 = self._pH_inhib(S_H, ip["K_pH_h2"], n=3)

        I_h2_fa = ip["K_I_h2_fa"] / (ip["K_I_h2_fa"] + S_h2)
        I_h2_c4 = ip["K_I_h2_c4"] / (ip["K_I_h2_c4"] + S_h2)
        I_h2_pro = ip["K_I_h2_pro"] / (ip["K_I_h2_pro"] + S_h2)

        K_nh3_ac_sq = ip["K_I_nh3"] ** 2
        K_nh3_pro_sq = ip["K_I_nh3_pro"] ** 2
        S_nh3_sq = S_nh3 * S_nh3
        I_nh3 = K_nh3_ac_sq / (K_nh3_ac_sq + S_nh3_sq)
        I_nh3_pro = K_nh3_pro_sq / (K_nh3_pro_sq + S_nh3_sq)

        # Hydrogenotrophs take up dissolved CO2, the part of S_co2 that is not bicarbonate.
        S_co2_free = max(S_co2 - S_hco3, 0.0)
        K_co2_h2_sq = ip["K_S_co2_h2"] * ip["K_S_co2_h2"]
        S_co2_sq = S_co2_free * S_co2_free
        I_co2_h2 = S_co2_sq / (K_co2_h2_sq + S_co2_sq + 1.0e-30)

        Ka_pro = ip["K_a_pro"]
        S_HPr = (S_pro / 112.0) * S_H / (S_H + Ka_pro + 1.0e-20)
        I_HPr = ip["K_IH_pro"] / (ip["K_IH_pro"] + S_HPr + 1.0e-20)

        Ka_ac = ip["K_a_ac"]
        S_HAc = (S_ac / 64.0) * S_H / (S_H + Ka_ac + 1.0e-20)
        I_HAc = ip["K_IH_ac"] / (ip["K_IH_ac"] + S_HAc + 1.0e-20)

        I_su = I_pH_aa * I_IN
        I_aa = I_pH_aa * I_IN
        I_fa = I_pH_fa * I_IN * I_h2_fa
        I_c4 = I_pH_c4 * I_IN * I_h2_c4
        I_pro = I_pH_pro * I_IN * I_h2_pro * I_HPr * I_nh3_pro
        I_ac = I_pH_ac * I_IN * I_nh3 * I_HAc
        I_h2 = I_pH_h2 * I_IN * I_co2_h2

        # ---- Process rates -----------------------------------------------
        Rho_dis_PS_ch = k["k_dis_PS"] * X_PS_ch
        Rho_dis_PS_pr = k["k_dis_PS"] * X_PS_pr
        Rho_dis_PS_li = k["k_dis_PS"] * X_PS_li
        Rho_dis_PF_ch = k["k_dis_PF"] * X_PF_ch
        Rho_dis_PF_pr = k["k_dis_PF"] * X_PF_pr
        Rho_dis_PF_li = k["k_dis_PF"] * X_PF_li

        Rho_hyd_ch = k["k_hyd_ch"] * X_S_ch
        Rho_hyd_pr = k["k_hyd_pr"] * X_S_pr
        Rho_hyd_li = k["k_hyd_li"] * X_S_li

        Rho_su = k["k_m_su"] * S_su / (k["K_S_su"] + S_su + 1.0e-20) * X_su * I_su
        Rho_aa = k["k_m_aa"] * S_aa / (k["K_S_aa"] + S_aa + 1.0e-20) * X_aa * I_aa
        Rho_fa = k["k_m_fa"] * S_fa / (k["K_S_fa"] + S_fa + 1.0e-20) * X_fa * I_fa

        S_vbu = S_va + S_bu + 1.0e-20
        Rho_c4_va = k["k_m_c4"] * S_va / (k["K_S_c4"] + S_va + 1.0e-20) * X_c4 * (S_va / S_vbu) * I_c4
        Rho_c4_bu = k["k_m_c4"] * S_bu / (k["K_S_c4"] + S_bu + 1.0e-20) * X_c4 * (S_bu / S_vbu) * I_c4

        Rho_pro = k["k_m_pro"] * S_pro / (k["K_S_pro"] + S_pro + 1.0e-20) * X_pro * I_pro
        Rho_ac = k["k_m_ac"] * S_ac / (k["K_S_ac"] + S_ac + 1.0e-20) * X_ac * I_ac
        Rho_h2 = k["k_m_h2"] * S_h2 / (k["K_S_h2"] + S_h2 + 1.0e-20) * X_h2 * I_h2

        Rho_dec_su = k["k_dec_su"] * X_su
        Rho_dec_aa = k["k_dec_aa"] * X_aa
        Rho_dec_fa = k["k_dec_fa"] * X_fa
        Rho_dec_c4 = k["k_dec_c4"] * X_c4
        Rho_dec_pro = k["k_dec_pro"] * X_pro
        Rho_dec_ac = k["k_dec_ac"] * X_ac
        Rho_dec_h2 = k["k_dec_h2"] * X_h2

        if self.rate_hook is not None:
            rf = self.rate_hook(state, S_H, q_ad)
            Rho_dis_PS_ch, Rho_dis_PS_pr, Rho_dis_PS_li = (
                Rho_dis_PS_ch * rf[0],
                Rho_dis_PS_pr * rf[0],
                Rho_dis_PS_li * rf[0],
            )
            Rho_dis_PF_ch, Rho_dis_PF_pr, Rho_dis_PF_li = (
                Rho_dis_PF_ch * rf[1],
                Rho_dis_PF_pr * rf[1],
                Rho_dis_PF_li * rf[1],
            )
            Rho_hyd_ch, Rho_hyd_pr, Rho_hyd_li = Rho_hyd_ch * rf[2], Rho_hyd_pr * rf[3], Rho_hyd_li * rf[4]
            Rho_su, Rho_aa, Rho_fa = Rho_su * rf[5], Rho_aa * rf[6], Rho_fa * rf[7]
            Rho_c4_va, Rho_c4_bu = Rho_c4_va * rf[8], Rho_c4_bu * rf[8]
            Rho_pro, Rho_ac, Rho_h2 = Rho_pro * rf[9], Rho_ac * rf[10], Rho_h2 * rf[11]
            Rho_dec_su, Rho_dec_aa, Rho_dec_fa, Rho_dec_c4, Rho_dec_pro, Rho_dec_ac, Rho_dec_h2 = (
                Rho_dec_su * rf[12],
                Rho_dec_aa * rf[12],
                Rho_dec_fa * rf[12],
                Rho_dec_c4 * rf[12],
                Rho_dec_pro * rf[12],
                Rho_dec_ac * rf[12],
                Rho_dec_h2 * rf[12],
            )

        rates = (
            Rho_dis_PS_ch,
            Rho_dis_PS_pr,
            Rho_dis_PS_li,
            Rho_dis_PF_ch,
            Rho_dis_PF_pr,
            Rho_dis_PF_li,
            Rho_hyd_ch,
            Rho_hyd_pr,
            Rho_hyd_li,
            Rho_su,
            Rho_aa,
            Rho_fa,
            Rho_c4_va,
            Rho_c4_bu,
            Rho_pro,
            Rho_ac,
            Rho_h2,
            Rho_dec_su,
            Rho_dec_aa,
            Rho_dec_fa,
            Rho_dec_c4,
            Rho_dec_pro,
            Rho_dec_ac,
            Rho_dec_h2,
        )
        inhibition = (
            I_IN,
            I_pH_aa,
            I_pH_ac,
            I_pH_h2,
            I_h2_fa,
            I_h2_c4,
            I_h2_pro,
            I_nh3,
            I_nh3_pro,
            I_co2_h2,
            I_HPr,
            I_HAc,
            I_su,
            I_aa,
            I_fa,
            I_c4,
            I_pro,
            I_ac,
            I_h2,
        )
        return S_H, S_co2_free, rates, inhibition

    def process_diagnostics(self, state) -> dict[str, Any]:
        """Inhibition factors and process rates of a state, by name.

        Args:
            state: 41-element ADM1da state vector.

        Returns:
            Dict with ``pH``, ``inhibition`` (factor name -> value between 0 and
            1, where 1 means no inhibition) and ``rates`` (process name -> rate
            in kg COD/(m³·d)). ``I_su`` ... ``I_h2`` are the products the uptake
            rates are multiplied with, the other factors their single terms.
        """
        q_ad = float(np.sum(self._Q)) if self._Q is not None else 0.0
        S_H, _, rates, inhibition = self._process_rates(state, q_ad)
        return {
            "pH": float(-np.log10(max(float(S_H), 1.0e-14))),
            "inhibition": {name: float(v) for name, v in zip(INHIBITION_NAMES, inhibition)},
            "rates": {name: float(v) for name, v in zip(PROCESS_RATE_NAMES, rates)},
        }

    def ADM_ODE(self, t: float, state: list[float]) -> tuple[float, ...]:
        """
        Compute dy/dt for the 41-element ADM1 state vector.

        The system is autonomous; *t* is present only to satisfy the scipy
        solver interface.
        """
        # ---- Unpack state ------------------------------------------------
        S_su = state[_IDX_S_SU]
        S_aa = state[_IDX_S_AA]
        S_fa = state[_IDX_S_FA]
        S_va = state[_IDX_S_VA]
        S_bu = state[_IDX_S_BU]
        S_pro = state[_IDX_S_PRO]
        S_ac = state[_IDX_S_AC]
        S_h2 = state[_IDX_S_H2]
        S_ch4 = state[_IDX_S_CH4]
        S_co2 = state[_IDX_S_CO2]
        S_nh4 = state[_IDX_S_NH4]
        S_I = state[_IDX_S_I]

        X_PS_ch = state[_IDX_X_PS_CH]
        X_PS_pr = state[_IDX_X_PS_PR]
        X_PS_li = state[_IDX_X_PS_LI]
        X_PF_ch = state[_IDX_X_PF_CH]
        X_PF_pr = state[_IDX_X_PF_PR]
        X_PF_li = state[_IDX_X_PF_LI]
        X_S_ch = state[_IDX_X_S_CH]
        X_S_pr = state[_IDX_X_S_PR]
        X_S_li = state[_IDX_X_S_LI]
        X_I = state[_IDX_X_I]

        X_su = state[_IDX_X_SU]
        X_aa = state[_IDX_X_AA]
        X_fa = state[_IDX_X_FA]
        X_c4 = state[_IDX_X_C4]
        X_pro = state[_IDX_X_PRO]
        X_ac = state[_IDX_X_AC]
        X_h2 = state[_IDX_X_H2]

        S_cation = state[_IDX_S_CATION]
        S_anion = state[_IDX_S_ANION]
        S_va_ion = state[_IDX_S_VA_ION]
        S_bu_ion = state[_IDX_S_BU_ION]
        S_pro_ion = state[_IDX_S_PRO_ION]
        S_ac_ion = state[_IDX_S_AC_ION]
        S_hco3 = state[_IDX_S_HCO3]
        S_nh3 = state[_IDX_S_NH3]

        p_gas_h2 = state[_IDX_P_H2]
        p_gas_ch4 = state[_IDX_P_CH4]
        p_gas_co2 = state[_IDX_P_CO2]
        pTOTAL = state[_IDX_P_TOTAL]

        # ---- Influent and hydraulic flow ---------------------------------
        q_ad = float(np.sum(self._Q)) if self._Q is not None else 0.0
        s_in = self._state_input if self._state_input is not None else [0.0] * 37

        # ---- Parameters --------------------------------------------------
        k = self._kinetic
        st = self._stoich
        fr = self._fractions
        ip = self._inhib_params

        f_fa_li = st["f_fa_li"]
        f_ch_bac = st["f_ch_bac"]
        f_pr_bac = st["f_pr_bac"]
        f_li_bac = st["f_li_bac"]
        f_p_bac = st["f_p_bac"]
        fXI_PS = st["fXI_PS"]
        fXI_PF = st["fXI_PF"]
        fSI = st["fSI_hyd"]

        Y_su = k["Y_su"]
        Y_aa = k["Y_aa"]
        Y_fa = k["Y_fa"]
        Y_c4 = k["Y_c4"]
        Y_pro = k["Y_pro"]
        Y_ac = k["Y_ac"]
        Y_h2 = k["Y_h2"]

        # ---- pH, inhibition and process rates ----------------------------
        S_H, S_co2_free, rates, _ = self._process_rates(state, q_ad)
        (
            Rho_dis_PS_ch,
            Rho_dis_PS_pr,
            Rho_dis_PS_li,
            Rho_dis_PF_ch,
            Rho_dis_PF_pr,
            Rho_dis_PF_li,
            Rho_hyd_ch,
            Rho_hyd_pr,
            Rho_hyd_li,
            Rho_su,
            Rho_aa,
            Rho_fa,
            Rho_c4_va,
            Rho_c4_bu,
            Rho_pro,
            Rho_ac,
            Rho_h2,
            Rho_dec_su,
            Rho_dec_aa,
            Rho_dec_fa,
            Rho_dec_c4,
            Rho_dec_pro,
            Rho_dec_ac,
            Rho_dec_h2,
        ) = rates

        sum_decay = Rho_dec_su + Rho_dec_aa + Rho_dec_fa + Rho_dec_c4 + Rho_dec_pro + Rho_dec_ac + Rho_dec_h2

        # ---- Acid-base rates --------------------------------------------
        k_AB = ip["k_A_B"]
        Rho_A_va = k_AB * (S_va_ion * S_H - ip["K_a_va"] * (S_va - S_va_ion))
        Rho_A_bu = k_AB * (S_bu_ion * S_H - ip["K_a_bu"] * (S_bu - S_bu_ion))
        Rho_A_pro = k_AB * (S_pro_ion * S_H - ip["K_a_pro"] * (S_pro - S_pro_ion))
        Rho_A_ac = k_AB * (S_ac_ion * S_H - ip["K_a_ac"] * (S_ac - S_ac_ion))
        Rho_A_co2 = k_AB * (S_hco3 * S_H - ip["K_a_co2"] * (S_co2 - S_hco3))
        Rho_A_IN = k_AB * (S_nh3 * S_H - ip["K_a_IN"] * (S_nh4 - S_nh3))

        # ---- Gas transfer rates -----------------------------------------
        k_L_a = self._k_L_a
        if self._calibration_params.get("k_L_a") is not None:
            k_L_a = float(self._calibration_params["k_L_a"])

        Rho_T_h2 = k_L_a * (S_h2 - 16.0 * p_gas_h2 / (self._RT * self._K_H_h2)) * (self.V_liq / self._V_gas)
        Rho_T_ch4 = k_L_a * (S_ch4 - 64.0 * p_gas_ch4 / (self._RT * self._K_H_ch4)) * (self.V_liq / self._V_gas)
        Rho_T_co2 = k_L_a * (S_co2_free - p_gas_co2 / (self._RT * self._K_H_co2)) * (self.V_liq / self._V_gas)

        k_p = self._k_p
        if self._calibration_params.get("k_p") is not None:
            k_p = float(self._calibration_params["k_p"])
        Rho_T_11 = max(
            k_p * (pTOTAL + self._p_gas_h2o - self._p_ext) * (self.V_liq / self._V_gas),
            0.0,
        )

        # Free ammonia leaves with the gas [kmol N per m³ liquid and day]. Its
        # gas concentration follows the liquid without delay, and the gas
        # leaves at ``Rho_T_11 * V_gas / pTOTAL`` m³/d.
        Rho_T_nh3 = (
            Rho_T_11 * self._V_gas / (pTOTAL * self.V_liq) * self._K_H_nh3 * S_nh3
            if Rho_T_11 > 0.0 and pTOTAL > 0.0
            else 0.0
        )

        # ---- Carbon stoichiometry coefficients for S_co2 balance --------
        C = st
        s_hyd_ch = -C["C_ch"] + (1.0 - fSI) * C["C_su"] + fSI * C["C_I_s"]
        s_hyd_pr = -C["C_pr"] + (1.0 - fSI) * C["C_aa"] + fSI * C["C_I_s"]
        s_hyd_li = -C["C_li"] + (1.0 - fSI) * (f_fa_li * C["C_fa"] + (1.0 - f_fa_li) * C["C_su"]) + fSI * C["C_I_s"]

        s_su = (
            -C["C_su"]
            + (1.0 - Y_su) * (fr["f_bu_su"] * C["C_bu"] + fr["f_pro_su"] * C["C_pro"] + fr["f_ac_su"] * C["C_ac"])
            + Y_su * C["C_bac"]
        )
        s_aa = (
            -C["C_aa"]
            + (1.0 - Y_aa)
            * (fr["f_va_aa"] * C["C_va"] + fr["f_bu_aa"] * C["C_bu"] + fr["f_pro_aa"] * C["C_pro"] + fr["f_ac_aa"] * C["C_ac"])
            + Y_aa * C["C_bac"]
        )
        s_fa = -C["C_fa"] + (1.0 - Y_fa) * 0.7 * C["C_ac"] + Y_fa * C["C_bac"]
        s_c4_va = -C["C_va"] + (1.0 - Y_c4) * (0.54 * C["C_pro"] + 0.31 * C["C_ac"]) + Y_c4 * C["C_bac"]
        s_c4_bu = -C["C_bu"] + (1.0 - Y_c4) * 0.8 * C["C_ac"] + Y_c4 * C["C_bac"]
        s_pro = -C["C_pro"] + (1.0 - Y_pro) * 0.57 * C["C_ac"] + Y_pro * C["C_bac"]
        s_ac = -C["C_ac"] + (1.0 - Y_ac) * C["C_ch4"] + Y_ac * C["C_bac"]
        s_h2 = (1.0 - Y_h2) * C["C_ch4"] + Y_h2 * C["C_bac"]
        s_dec = -C["C_bac"] + f_ch_bac * C["C_ch"] + f_pr_bac * C["C_pr"] + f_li_bac * C["C_li"] + f_p_bac * C["C_I_x"]

        Sigma = (
            s_hyd_ch * Rho_hyd_ch
            + s_hyd_pr * Rho_hyd_pr
            + s_hyd_li * Rho_hyd_li
            + s_su * Rho_su
            + s_aa * Rho_aa
            + s_fa * Rho_fa
            + s_c4_va * Rho_c4_va
            + s_c4_bu * Rho_c4_bu
            + s_pro * Rho_pro
            + s_ac * Rho_ac
            + s_h2 * Rho_h2
            + s_dec * sum_decay
        )

        # ---- Differential equations -------------------------------------
        D_in = q_ad / self.V_liq

        # Sludge volume loss: net volume of the organic matter converted. Each
        # coefficient is the volume a process forms per kg COD it turns over;
        # hydrogen, methane and inorganic carbon take up none. Disintegration
        # and the hydrolysis of carbohydrates and proteins keep the volume.
        V = st
        v_hyd_li = -V["V_li"] + (1.0 - fSI) * (f_fa_li * V["V_li"] + (1.0 - f_fa_li) * V["V_ch"]) + fSI * V["V_li"]
        v_su = (
            -V["V_ch"]
            + (1.0 - Y_su) * (fr["f_bu_su"] * V["V_bu"] + fr["f_pro_su"] * V["V_pro"] + fr["f_ac_su"] * V["V_ac"])
            + Y_su * V["V_bac"]
        )
        v_aa = (
            -V["V_pr"]
            + (1.0 - Y_aa)
            * (fr["f_va_aa"] * V["V_va"] + fr["f_bu_aa"] * V["V_bu"] + fr["f_pro_aa"] * V["V_pro"] + fr["f_ac_aa"] * V["V_ac"])
            + Y_aa * V["V_bac"]
        )
        v_fa = -V["V_li"] + (1.0 - Y_fa) * 0.7 * V["V_ac"] + Y_fa * V["V_bac"]
        v_c4_va = -V["V_va"] + (1.0 - Y_c4) * (0.54 * V["V_pro"] + 0.31 * V["V_ac"]) + Y_c4 * V["V_bac"]
        v_c4_bu = -V["V_bu"] + (1.0 - Y_c4) * 0.8 * V["V_ac"] + Y_c4 * V["V_bac"]
        v_pro = -V["V_pro"] + (1.0 - Y_pro) * 0.57 * V["V_ac"] + Y_pro * V["V_bac"]
        v_ac = -V["V_ac"] + Y_ac * V["V_bac"]
        v_h2 = Y_h2 * V["V_bac"]
        v_dec = -V["V_bac"] + f_ch_bac * V["V_ch"] + f_pr_bac * V["V_pr"] + f_li_bac * V["V_li"] + f_p_bac * V["V_I_x"]
        _q_S_loss = -self.V_liq * (
            v_hyd_li * Rho_hyd_li
            + v_su * Rho_su
            + v_aa * Rho_aa
            + v_fa * Rho_fa
            + v_c4_va * Rho_c4_va
            + v_c4_bu * Rho_c4_bu
            + v_pro * Rho_pro
            + v_ac * Rho_ac
            + v_h2 * Rho_h2
            + v_dec * sum_decay
        )
        self._q_S_loss_last = float(_q_S_loss)

        # If the caller has supplied an outflow (e.g. via a level controller
        # that owns the volume balance), use it. Otherwise enforce volume
        # conservation by setting Q_out = Q_in - q_S_loss.
        _Q_out = max(float(self._Q_out_override), 0.0) if self._Q_out_override is not None else max(q_ad - _q_S_loss, 0.0)
        D_out = _Q_out / self.V_liq

        # --- Dissolved (0–11) ---
        diff_S_su = (
            D_in * s_in[0] - D_out * S_su + (1.0 - fSI) * Rho_hyd_ch + (1.0 - fSI) * (1.0 - f_fa_li) * Rho_hyd_li - Rho_su
        )
        diff_S_aa = D_in * s_in[1] - D_out * S_aa + (1.0 - fSI) * Rho_hyd_pr - Rho_aa
        diff_S_fa = D_in * s_in[2] - D_out * S_fa + (1.0 - fSI) * f_fa_li * Rho_hyd_li - Rho_fa
        diff_S_va = D_in * s_in[3] - D_out * S_va + (1.0 - Y_aa) * fr["f_va_aa"] * Rho_aa - Rho_c4_va
        diff_S_bu = (
            D_in * s_in[4]
            - D_out * S_bu
            + (1.0 - Y_su) * fr["f_bu_su"] * Rho_su
            + (1.0 - Y_aa) * fr["f_bu_aa"] * Rho_aa
            - Rho_c4_bu
        )
        diff_S_pro = (
            D_in * s_in[5]
            - D_out * S_pro
            + (1.0 - Y_su) * fr["f_pro_su"] * Rho_su
            + (1.0 - Y_aa) * fr["f_pro_aa"] * Rho_aa
            + (1.0 - Y_c4) * 0.54 * Rho_c4_va
            - Rho_pro
        )
        diff_S_ac = (
            D_in * s_in[6]
            - D_out * S_ac
            + (1.0 - Y_su) * fr["f_ac_su"] * Rho_su
            + (1.0 - Y_aa) * fr["f_ac_aa"] * Rho_aa
            + (1.0 - Y_fa) * 0.7 * Rho_fa
            + (1.0 - Y_c4) * 0.31 * Rho_c4_va
            + (1.0 - Y_c4) * 0.8 * Rho_c4_bu
            + (1.0 - Y_pro) * 0.57 * Rho_pro
            - Rho_ac
        )
        diff_S_h2 = (
            D_in * s_in[7]
            - D_out * S_h2
            + (1.0 - Y_su) * fr["f_h2_su"] * Rho_su
            + (1.0 - Y_aa) * fr["f_h2_aa"] * Rho_aa
            + (1.0 - Y_fa) * 0.3 * Rho_fa
            + (1.0 - Y_c4) * 0.15 * Rho_c4_va
            + (1.0 - Y_c4) * 0.2 * Rho_c4_bu
            + (1.0 - Y_pro) * 0.43 * Rho_pro
            - Rho_h2
            - self._V_gas / self.V_liq * Rho_T_h2
        )
        diff_S_ch4 = (
            D_in * s_in[8]
            - D_out * S_ch4
            + (1.0 - Y_ac) * Rho_ac
            + (1.0 - Y_h2) * Rho_h2
            - self._V_gas / self.V_liq * Rho_T_ch4
        )
        diff_S_co2 = D_in * s_in[9] - D_out * S_co2 - Sigma - self._V_gas / self.V_liq * Rho_T_co2

        N_bac = st["N_bac"]
        N_aa = st["N_aa"]
        N_I = st["N_I"]
        diff_S_nh4 = (
            D_in * s_in[10]
            - D_out * S_nh4
            - Y_su * N_bac * Rho_su
            + (N_aa - Y_aa * N_bac) * Rho_aa
            - Y_fa * N_bac * Rho_fa
            - Y_c4 * N_bac * Rho_c4_va
            - Y_c4 * N_bac * Rho_c4_bu
            - Y_pro * N_bac * Rho_pro
            - Y_ac * N_bac * Rho_ac
            - Y_h2 * N_bac * Rho_h2
            + (N_bac - f_pr_bac * N_aa - f_p_bac * N_I) * sum_decay
            - Rho_T_nh3
        )
        diff_S_I = D_in * s_in[11] - D_out * S_I + fSI * (Rho_hyd_ch + Rho_hyd_pr + Rho_hyd_li)

        # --- Particulate sub-fractions (12–21) ---
        diff_X_PS_ch = D_in * s_in[12] - D_out * X_PS_ch - Rho_dis_PS_ch
        diff_X_PS_pr = D_in * s_in[13] - D_out * X_PS_pr - Rho_dis_PS_pr
        diff_X_PS_li = D_in * s_in[14] - D_out * X_PS_li - Rho_dis_PS_li
        diff_X_PF_ch = D_in * s_in[15] - D_out * X_PF_ch - Rho_dis_PF_ch
        diff_X_PF_pr = D_in * s_in[16] - D_out * X_PF_pr - Rho_dis_PF_pr
        diff_X_PF_li = D_in * s_in[17] - D_out * X_PF_li - Rho_dis_PF_li
        diff_X_S_ch = (
            D_in * s_in[18]
            - D_out * X_S_ch
            + (1.0 - fXI_PS) * Rho_dis_PS_ch
            + (1.0 - fXI_PF) * Rho_dis_PF_ch
            + f_ch_bac * sum_decay
            - Rho_hyd_ch
        )
        diff_X_S_pr = (
            D_in * s_in[19]
            - D_out * X_S_pr
            + (1.0 - fXI_PS) * Rho_dis_PS_pr
            + (1.0 - fXI_PF) * Rho_dis_PF_pr
            + f_pr_bac * sum_decay
            - Rho_hyd_pr
        )
        diff_X_S_li = (
            D_in * s_in[20]
            - D_out * X_S_li
            + (1.0 - fXI_PS) * Rho_dis_PS_li
            + (1.0 - fXI_PF) * Rho_dis_PF_li
            + f_li_bac * sum_decay
            - Rho_hyd_li
        )
        diff_X_I = (
            D_in * s_in[21]
            - D_out * X_I
            + fXI_PS * (Rho_dis_PS_ch + Rho_dis_PS_pr + Rho_dis_PS_li)
            + fXI_PF * (Rho_dis_PF_ch + Rho_dis_PF_pr + Rho_dis_PF_li)
            + f_p_bac * sum_decay
        )

        # --- Biomass (22–28) ---
        diff_X_su = D_in * s_in[22] - D_out * X_su + Y_su * Rho_su - Rho_dec_su
        diff_X_aa = D_in * s_in[23] - D_out * X_aa + Y_aa * Rho_aa - Rho_dec_aa
        diff_X_fa = D_in * s_in[24] - D_out * X_fa + Y_fa * Rho_fa - Rho_dec_fa
        diff_X_c4 = D_in * s_in[25] - D_out * X_c4 + Y_c4 * Rho_c4_va + Y_c4 * Rho_c4_bu - Rho_dec_c4
        diff_X_pro = D_in * s_in[26] - D_out * X_pro + Y_pro * Rho_pro - Rho_dec_pro
        diff_X_ac = D_in * s_in[27] - D_out * X_ac + Y_ac * Rho_ac - Rho_dec_ac
        diff_X_h2 = D_in * s_in[28] - D_out * X_h2 + Y_h2 * Rho_h2 - Rho_dec_h2

        # --- Charge balance (29–36) ---
        diff_S_cation = D_in * s_in[29] - D_out * S_cation
        diff_S_anion = D_in * s_in[30] - D_out * S_anion
        diff_S_va_ion = D_in * s_in[31] - D_out * S_va_ion - Rho_A_va
        diff_S_bu_ion = D_in * s_in[32] - D_out * S_bu_ion - Rho_A_bu
        diff_S_pro_ion = D_in * s_in[33] - D_out * S_pro_ion - Rho_A_pro
        diff_S_ac_ion = D_in * s_in[34] - D_out * S_ac_ion - Rho_A_ac
        diff_S_hco3 = D_in * s_in[35] - D_out * S_hco3 - Rho_A_co2
        diff_S_nh3 = D_in * s_in[36] - D_out * S_nh3 - Rho_A_IN - Rho_T_nh3

        # --- Gas phase (37–40) ---
        if pTOTAL > 0.0:
            inv_p = Rho_T_11 / pTOTAL
        else:
            inv_p = 0.0
        diff_p_h2 = Rho_T_h2 * self._RT / 16.0 - p_gas_h2 * inv_p
        diff_p_ch4 = Rho_T_ch4 * self._RT / 64.0 - p_gas_ch4 * inv_p
        diff_p_co2 = Rho_T_co2 * self._RT - p_gas_co2 * inv_p
        diff_pTOT = self._RT / 16.0 * Rho_T_h2 + self._RT / 64.0 * Rho_T_ch4 + self._RT * Rho_T_co2 - Rho_T_11

        return (
            diff_S_su,
            diff_S_aa,
            diff_S_fa,
            diff_S_va,
            diff_S_bu,
            diff_S_pro,
            diff_S_ac,
            diff_S_h2,
            diff_S_ch4,
            diff_S_co2,
            diff_S_nh4,
            diff_S_I,
            diff_X_PS_ch,
            diff_X_PS_pr,
            diff_X_PS_li,
            diff_X_PF_ch,
            diff_X_PF_pr,
            diff_X_PF_li,
            diff_X_S_ch,
            diff_X_S_pr,
            diff_X_S_li,
            diff_X_I,
            diff_X_su,
            diff_X_aa,
            diff_X_fa,
            diff_X_c4,
            diff_X_pro,
            diff_X_ac,
            diff_X_h2,
            diff_S_cation,
            diff_S_anion,
            diff_S_va_ion,
            diff_S_bu_ion,
            diff_S_pro_ion,
            diff_S_ac_ion,
            diff_S_hco3,
            diff_S_nh3,
            diff_p_h2,
            diff_p_ch4,
            diff_p_co2,
            diff_pTOT,
        )

    # ------------------------------------------------------------------
    # Result-tracking helper
    # ------------------------------------------------------------------

    def print_params_at_current_state(self, state: list[float]) -> None:
        """Compute and store process indicators (pH, gas) from the current state."""
        ip = self._inhib_params
        S_H = self._calc_ph(
            state[_IDX_S_NH4],
            state[_IDX_S_NH3],
            state[_IDX_S_HCO3],
            state[_IDX_S_AC_ION],
            state[_IDX_S_PRO_ION],
            state[_IDX_S_BU_ION],
            state[_IDX_S_VA_ION],
            state[_IDX_S_CATION],
            state[_IDX_S_ANION],
            ip["K_w"],
        )
        pH = -np.log10(max(S_H, 1.0e-14))
        self._track_pH(round(pH, 1))

        q_gas, q_ch4, q_co2, q_h2o, p_gas = self.calc_gas(
            state[_IDX_P_H2],
            state[_IDX_P_CH4],
            state[_IDX_P_CO2],
            state[_IDX_P_TOTAL],
        )
        self._track_gas(q_gas, q_ch4, q_co2, q_h2o, p_gas)

    def resume_from_broken_simulation(self, Q_CH4: list[float]) -> None:
        """Re-populate the methane tracking list after a simulation restart."""
        for q in Q_CH4:
            self._Q_CH4.append(q)

    def _track_pH(self, pH: float) -> None:
        """Append pH to the history; pad on the very first call to keep length >= 2."""
        self._pH_l.append(pH)
        if len(self._pH_l) < 2:
            self._pH_l.append(self._pH_l[-1])

    def _track_gas(self, q_gas, q_ch4, q_co2, q_h2o, p_gas) -> None:
        """Append gas flows and headspace pressure to their history lists; pad on the first call."""
        self._Q_GAS.append(q_gas)
        self._Q_CH4.append(q_ch4)
        self._Q_CO2.append(q_co2)
        self._Q_H2O.append(q_h2o)
        self._P_GAS.append(p_gas)
        if len(self._Q_GAS) < 2:
            for _ in range(2):
                self._Q_GAS.append(q_gas)
                self._Q_CH4.append(q_ch4)
                self._Q_CO2.append(q_co2)
                self._Q_H2O.append(q_h2o)
                self._P_GAS.append(p_gas)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pH_inhib(S_H: float, K_pH: float, n: int = 1) -> float:
        """Hill-type pH inhibition factor: I = K_pH^n / (K_pH^n + S_H^n)."""
        Kn = K_pH**n
        SHn = S_H**n
        return Kn / (Kn + SHn)

    @staticmethod
    def _calc_ph(
        S_nh4: float,
        S_nh3: float,
        S_hco3: float,
        S_ac_ion: float,
        S_pro_ion: float,
        S_bu_ion: float,
        S_va_ion: float,
        S_cation: float,
        S_anion: float,
        K_w: float,
        max_iter: int = 50,
    ) -> float:
        """Solve the charge balance for [H+] using Newton–Raphson iteration."""
        vfa_anions = S_ac_ion / 64.0 + S_pro_ion / 112.0 + S_bu_ion / 160.0 + S_va_ion / 208.0
        fixed = S_cation - S_anion + (S_nh4 - S_nh3) - S_hco3 - vfa_anions

        S_H = 1.0e-7
        for _ in range(max_iter):
            f = fixed + S_H - K_w / (S_H + 1.0e-30)
            df = 1.0 + K_w / (S_H + 1.0e-30) ** 2
            delta = -f / df
            S_H = max(1.0e-14, S_H + delta)
            if abs(delta) < 1.0e-15:
                break
        return S_H
