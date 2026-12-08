# ============================================================================
# pyadm1/components/energy/heating.py
# ============================================================================
"""
Heating system component for digester temperature control.

Heat demand is computed with a lumped (0D) heat balance using the
overall heat transfer coefficient method (UAΔT) plus sensible heating
of the influent, less the heat released inside the tank:

    Q_dot_demand   = max(0, Q_dot_loss + Q_dot_feed + Q_dot_inflow - Q_dot_internal)
    Q_dot_loss     = UA * (T_dig - T_amb)                    # heat losses to ambient
    Q_dot_feed     = Σ (m_dot_i * c_p,i * (T_dig - T_in,i))  # sensible heat to warm feed
    Q_dot_inflow   = Q_liq * rho * c_p,liq * (T_dig - T_liq) # liquid from other tanks
    Q_dot_internal = Q_dot_reaction + Q_dot_mixing           # sources inside the tank

``Q_dot_inflow`` covers effluent of an upstream digester and recirculate. It
is negative when that liquid arrives warmer than the tank, which lowers the
demand.

``Q_dot_reaction`` is the enthalpy the anaerobic conversion releases
(reported by the digester, see :mod:`pyadm1.core.reaction_heat`) and
``Q_dot_mixing`` the stirrer shaft power, which is dissipated in the liquid.
When the two exceed the losses the tank needs no heating; the excess is
reported as ``Q_heat_surplus`` and not removed, because the digester
temperature is a fixed operating point of the model.

The sensible-heat term is evaluated in pure Python from the substrate
fresh-matter density (already provided by :class:`Feedstock`) and a
component-weighted specific heat capacity (Choi–Okos 1986 coefficients
for carbohydrate / protein / lipid / ash / water and acetic acid for the
VFA pool).

Available CHP waste heat is used first, remaining demand is covered by
an auxiliary heater:

    Q_dot_source = Q_dot_demand / efficiency
    P_chp_used   = min(P_chp_available, Q_dot_source)
    P_aux        = max(0, Q_dot_source - P_chp_used)
    E_aux       += P_aux * Δt_hours

``efficiency`` is the share of the heat drawn from the sources that reaches
the digester; the rest is lost in the heating circuit.

Units: UA in kW/K, heat flows in kW, auxiliary energy in kWh.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..base import Component, ComponentType

# Component specific heat capacities [kJ/(kg·K)] — Choi & Okos 1986
# (standard reference values for biomass / food thermodynamics).
_CP_CH = 1.5488  # carbohydrate
_CP_PR = 2.0082  # protein
_CP_LI = 1.9842  # lipid
_CP_MI = 1.0926  # mineral / ash
_CP_AC = 2.0430  # organic acid (acetic acid)
_CP_H2O = 4.1813  # water

#: Heat loss coefficient [kW/K] used when neither the heating system nor a
#: connected digester provides one.
_DEFAULT_HEAT_LOSS_COEFFICIENT = 0.5

#: Soil temperature [K] (10 °C) used when no ``T_ground`` input is given.
_DEFAULT_GROUND_TEMPERATURE = 283.15

#: Substrate inlet temperature [K] for substrates that carry no ``Temp``.
_DEFAULT_SUBSTRATE_TEMPERATURE = 288.15

#: Density of digester liquid [kg/m³], the value the ADM1 volume balance uses.
_RHO_SLUDGE = 1000.0


def _calc_inflow_heat_kw(q_liquid: float, t_liquid: float, ts_liquid: float, target_temperature: float) -> float:
    """
    Sensible heat to bring liquid from another tank to ``target_temperature`` [kW].

    The liquid is water plus dry matter; the dry matter is given the specific
    heat of carbohydrate (Choi & Okos 1986), which lies between that of ash
    and of protein. At 5-10 % total solids the result is 3-6 % below that of
    pure water.

    Args:
        q_liquid: Liquid inflow [m³/d].
        t_liquid: Its temperature [K]; NaN when unknown.
        ts_liquid: Its total solids [% FM]; NaN counts as water.
        target_temperature: Digester temperature [K].

    Returns:
        Heat flow [kW], negative when the liquid arrives warmer than the
        tank. 0 without flow or without a known temperature.
    """
    if q_liquid <= 0.0 or t_liquid != t_liquid:  # NaN check without numpy
        return 0.0
    ts = 0.0 if ts_liquid != ts_liquid else min(max(ts_liquid / 100.0, 0.0), 1.0)
    cp = (1.0 - ts) * _CP_H2O + ts * _CP_CH  # kJ/(kg·K)
    return q_liquid * _RHO_SLUDGE * cp * (float(target_temperature) - t_liquid) / 86400.0


def _substrate_cp(s) -> float:
    """
    Effective specific heat capacity of one substrate [kJ/(kg·K)].

    Mass fractions are derived from the same Weender breakdown that
    :meth:`Feedstock._calc_density` uses, so the (ρ, c_p) pair is
    self-consistent.
    """
    fTS = s.TS / 1000.0
    f_fiber = fTS * s.fRF
    f_protein = fTS * s.fRP
    f_lipid = fTS * s.fRFe
    f_ash = fTS * s.fRA
    f_NFE = fTS - f_fiber - f_protein - f_lipid - f_ash
    f_CH = f_fiber + f_NFE
    f_AC = getattr(s, "vfa_mass", s.FFS) / 1000.0
    f_H2O = max(0.0, 1.0 - fTS - f_AC)

    return f_CH * _CP_CH + f_protein * _CP_PR + f_lipid * _CP_LI + f_ash * _CP_MI + f_AC * _CP_AC + f_H2O * _CP_H2O


def _calc_process_heat_kw(
    q_substrates: Sequence[float] | None,
    feedstock,
    target_temperature: float,
    t_inlet: float | None = None,
) -> float:
    """
    Sensible heat required to warm the substrate feed to
    ``target_temperature`` [kW].

    Each substrate starts at its own storage temperature (``Temp`` of its
    substrate definition, °C). ``t_inlet`` [K] overrides that for all
    substrates. The ambient temperature plays no role here: manure from the
    barn or silage from the clamp does not follow the outside air.

    Returns 0 when no feed or no feedstock is provided; substrates already
    at or above the target contribute nothing.
    """
    if not q_substrates or feedstock is None:
        return 0.0

    substrates = getattr(feedstock, "_subs", None)
    if not substrates:
        return 0.0

    n = min(len(q_substrates), len(substrates))
    energy_per_day_kJ = 0.0
    for i in range(n):
        q = float(q_substrates[i])
        if q <= 0.0:
            continue
        if t_inlet is not None:
            t_in = float(t_inlet)
        else:
            temp_c = getattr(substrates[i], "Temp", None)
            t_in = _DEFAULT_SUBSTRATE_TEMPERATURE if temp_c is None else float(temp_c) + 273.15
        delta_t = float(target_temperature) - t_in
        if delta_t <= 0.0:
            continue
        m_dot = q * 1000.0  # feed rates are fresh matter in t/d -> kg/d
        cp = _substrate_cp(substrates[i])  # kJ/(kg·K)
        energy_per_day_kJ += m_dot * cp * delta_t  # kJ/d

    return energy_per_day_kJ / 86400.0  # kJ/s = kW


class HeatingSystem(Component):
    """
    Heating system for maintaining digester temperature.

    Calculates heat demand and energy consumption based on temperature
    difference and available waste heat from CHP.

    Attributes:
        target_temperature: Target digester temperature in K.
        heat_loss_coefficient: Heat loss coefficient (UA) in kW/K, or ``None``
            to take it from a connected digester that defines k-values
            (falling back to 0.5 kW/K).
        feedstock: Feedstock used to derive per-substrate density and c_p
            for the sensible-heat term. Optional — when omitted, only
            the UAΔT loss term contributes to demand.
        efficiency: Share of the heat drawn from CHP and auxiliary heater
            that reaches the digester (0-1].
        internal_heat: Whether reaction heat and stirrer dissipation of the
            connected digester lower the demand.

    Example:
        >>> heating = HeatingSystem("heat1", target_temperature=315.15, heat_loss_coefficient=0.5)
        >>> heating.initialize()
        >>> result = heating.step(t=0, dt=1/24, inputs={"T_digester": 315.15, "P_th_available": 200})
    """

    def __init__(
        self,
        component_id: str,
        target_temperature: float = 315.15,
        heat_loss_coefficient: float | None = None,
        name: str | None = None,
        feedstock=None,
        efficiency: float = 1.0,
        internal_heat: bool = True,
    ):
        """
        Initialize heating system.

        Args:
            component_id: Unique identifier.
            target_temperature: Target digester temperature in K. Defaults to 315.15
                (42 °C), matching the default of :class:`Digester`.
            heat_loss_coefficient: Heat loss coefficient (UA) in kW/K. An explicit
                value always wins. When ``None`` (default), the coefficient a
                connected digester derives from its k-values and geometry is
                used, and 0.5 kW/K when there is none.
            name: Human-readable name. Defaults to component_id.
            feedstock: Optional :class:`Feedstock` for sensible-heat calculation.
            efficiency: Share of the heat drawn from the CHP and the auxiliary
                heater that reaches the digester, in (0, 1]. The remainder is
                lost in pipes and heat exchangers. Defaults to 1.0 (no loss).
            internal_heat: Count the heat released inside the tank (reaction
                heat of the digester, shaft power of its mixers) against the
                demand. Defaults to True; False gives the demand from heat
                loss and feed warming alone, as up to version 0.7.4.

        Raises:
            ValueError: If ``efficiency`` is outside (0, 1].
        """
        super().__init__(component_id, ComponentType.HEATING, name)

        self.target_temperature = target_temperature
        self.heat_loss_coefficient = heat_loss_coefficient
        self.feedstock = feedstock
        if not 0.0 < float(efficiency) <= 1.0:
            raise ValueError(f"HeatingSystem '{component_id}': efficiency must be in (0, 1], got {efficiency}")
        self.efficiency = float(efficiency)
        self.internal_heat = bool(internal_heat)

        # Auto-initialize with default state
        self.initialize()

    def initialize(self, initial_state: dict[str, Any] | None = None) -> None:
        """
        Initialize heating system state.

        Args:
            initial_state: Optional state to restore; ``energy_consumed``
                (cumulative auxiliary energy in kWh) is carried over.
        """
        initial_state = initial_state or {}
        self.state = {
            "Q_heat_demand": 0.0,
            "Q_heat_supplied": 0.0,
            "energy_consumed": float(initial_state.get("energy_consumed", 0.0)),
            "heat_loss_coefficient_used": (
                _DEFAULT_HEAT_LOSS_COEFFICIENT if self.heat_loss_coefficient is None else self.heat_loss_coefficient
            ),
        }

        # Ensure outputs_data is also initialized
        self.outputs_data = {
            "Q_heat_supplied": 0.0,
            "P_th_used": 0.0,
            "P_aux_heat": 0.0,
        }

        self._initialized = True

    def step(self, t: float, dt: float, inputs: dict[str, Any]) -> dict[str, Any]:
        """
        Perform one simulation time step.

        Args:
            t: Current time in days.
            dt: Time step in days.
            inputs: Input data with keys:
                - 'T_digester': Current digester temperature [K]
                - 'T_ambient': Ambient temperature [K] (heat losses only)
                - 'T_ground': Soil temperature [K]; applies to the floor-slab
                  share of a digester-derived heat loss coefficient
                - 'heat_loss_coefficient_ground': that floor-slab share [kW/K]
                - 'T_substrate': Substrate inlet temperature [K]; overrides the
                  per-substrate ``Temp`` of the feedstock
                - 'heat_loss_coefficient': UA of the connected digester [kW/K],
                  used when this heating system has none of its own
                - 'P_th_available': Available thermal power from CHP [kW]
                - 'P_reaction_heat': Reaction heat of the connected digester
                  [kW], positive when the conversion releases heat
                - 'P_mixing_heat': Shaft power of the digester's mixers [kW]
                - 'Q_liquid_in', 'T_liquid_in', 'TS_liquid_in': Flow [m³/d],
                  temperature [K] and total solids [% FM] of the liquid the
                  digester receives from other tanks (recirculate included)
                - 'Q_substrates': Substrate feed rates [m³/d]
                  ('Q_substrates_fed' from a connected digester is accepted too)

        Returns:
            Output data with keys:
                - 'Q_heat_supplied': Heat reaching the digester [kW]
                - 'P_th_used': Thermal power drawn from the CHP [kW]
                - 'P_aux_heat': Auxiliary heating drawn [kW]
                - 'Q_heat_demand': Heat the digester needs [kW]
                - 'Q_heat_loss', 'Q_heat_feed': Loss through the envelope and
                  heat to warm the feed [kW]
                - 'Q_heat_inflow': Heat to warm liquid from other tanks [kW],
                  negative when it arrives warmer than the digester
                - 'Q_heat_reaction', 'Q_heat_mixing': Internal sources counted
                  against the demand [kW]; 0 with ``internal_heat=False``
                - 'Q_heat_surplus': Internal heat beyond loss and feed [kW]
        """
        T_digester = inputs.get("T_digester", self.target_temperature)
        T_ambient = inputs.get("T_ambient", 288.15)  # 15°C default
        P_th_available = inputs.get("P_th_available", 0.0)
        q_substrates = inputs.get("Q_substrates", inputs.get("Q_substrates_fed"))

        # A flat coefficient (own or default) has no known floor share and
        # acts against the ambient air as a whole. Only a coefficient derived
        # from the digester's k-values is split: the slab loses to the soil.
        UA = self.heat_loss_coefficient
        UA_ground = 0.0
        if UA is None:
            UA = inputs.get("heat_loss_coefficient", _DEFAULT_HEAT_LOSS_COEFFICIENT)
            if "heat_loss_coefficient" in inputs:
                UA_ground = min(float(inputs.get("heat_loss_coefficient_ground", 0.0)), UA)
        T_ground = inputs.get("T_ground", _DEFAULT_GROUND_TEMPERATURE)

        # Heat loss to environment
        Q_loss = (UA - UA_ground) * (T_digester - T_ambient) + UA_ground * (T_digester - T_ground)
        Q_process = _calc_process_heat_kw(q_substrates, self.feedstock, self.target_temperature, inputs.get("T_substrate"))

        # Heat released inside the tank. The reaction heat may be negative
        # (an endothermic step dominating), which raises the demand.
        Q_reaction = float(inputs.get("P_reaction_heat", 0.0)) if self.internal_heat else 0.0
        Q_mixing = float(inputs.get("P_mixing_heat", 0.0)) if self.internal_heat else 0.0

        # Liquid from other tanks (cascade, recirculate) arrives at their
        # temperature and has to be brought to this one.
        Q_inflow = _calc_inflow_heat_kw(
            float(inputs.get("Q_liquid_in", 0.0)),
            float(inputs.get("T_liquid_in", float("nan"))),
            float(inputs.get("TS_liquid_in", float("nan"))),
            T_digester,
        )

        # Heat demand to maintain temperature
        Q_balance = Q_loss + Q_process + Q_inflow - Q_reaction - Q_mixing
        Q_demand = max(0.0, Q_balance)

        # The sources have to deliver more than the digester needs when part
        # of the heat is lost in the heating circuit.
        Q_source = Q_demand / self.efficiency

        # Use CHP heat first
        P_th_used = min(P_th_available, Q_source)

        # Additional heating needed
        P_aux_heat = max(0.0, Q_source - P_th_used)

        Q_heat_supplied = (P_th_used + P_aux_heat) * self.efficiency

        # Update state
        self.state["Q_heat_demand"] = Q_demand
        self.state["Q_heat_supplied"] = Q_heat_supplied
        self.state["heat_loss_coefficient_used"] = UA
        self.state["energy_consumed"] += P_aux_heat * dt * 24.0  # kWh

        self.outputs_data = {
            "Q_heat_supplied": Q_heat_supplied,
            "P_th_used": P_th_used,
            "P_aux_heat": P_aux_heat,
            "Q_heat_demand": Q_demand,
            "Q_heat_loss": Q_loss,
            "Q_heat_feed": Q_process,
            "Q_heat_inflow": Q_inflow,
            "Q_heat_reaction": Q_reaction,
            "Q_heat_mixing": Q_mixing,
            "Q_heat_surplus": max(0.0, -Q_balance),
        }

        return self.outputs_data

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize to dictionary.

        Returns:
            Component configuration as dictionary.
        """
        return {
            "component_id": self.component_id,
            "component_type": self.component_type.value,
            "name": self.name,
            "target_temperature": self.target_temperature,
            "heat_loss_coefficient": self.heat_loss_coefficient,
            "efficiency": self.efficiency,
            "internal_heat": self.internal_heat,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "state": self.state,
        }

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> HeatingSystem:
        """
        Create from dictionary.

        Args:
            config: Component configuration.

        Returns:
            Initialized heating system component.
        """
        heating = cls(
            component_id=config["component_id"],
            target_temperature=config.get("target_temperature", 315.15),
            heat_loss_coefficient=config.get("heat_loss_coefficient"),
            name=config.get("name"),
            efficiency=config.get("efficiency", 1.0),
            internal_heat=config.get("internal_heat", True),
        )

        heating.inputs = config.get("inputs", [])
        heating.outputs = config.get("outputs", [])

        if "state" in config:
            heating.initialize(config["state"])
        else:
            heating.initialize()

        return heating
