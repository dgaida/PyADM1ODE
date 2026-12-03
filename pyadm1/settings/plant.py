"""Settings of a biogas plant that may be changed through an API.

:class:`PlantSettings` holds what an operator or a service above pyadm1 may
tune on a running :class:`~pyadm1.BiogasPlant` without touching code: the
ADM1 parameter overrides, the temperature and feed of every digester, its ODE
solver options, the CHP ratings and the substrate prices. The plant layout
(which components, how connected, volumes) is configuration, not a setting;
it is built with :class:`~pyadm1.configurator.PlantConfigurator` and saved
with :meth:`~pyadm1.BiogasPlant.to_json`.

:func:`read_settings` takes the current values from a plant and
:func:`apply_settings` puts settings into it. Both work on the plant object
itself, so the plant stays what it is.

Example:
    >>> settings = read_settings(plant)
    >>> changed = settings.model_copy(update={"digesters": {...}})
    >>> apply_settings(plant, changed)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, field_validator, model_validator

from ..components.base import ComponentType
from ..core.adm_params import ADMParams
from .base import STRICT, SettingsModel

if TYPE_CHECKING:  # pragma: no cover
    from ..configurator.plant_builder import BiogasPlant


# ----------------------------------------------------------------------
# Parts
# ----------------------------------------------------------------------
class SolverSettings(SettingsModel):
    """ODE solver options of one digester, see :meth:`Digester.step`."""

    model_config = STRICT

    method: Literal["BDF", "LSODA", "Radau", "RK45", "DOP853"] = Field(
        "BDF", description="Integration method of scipy's solve_ivp; BDF suits the stiff ADM1."
    )
    rtol: float = Field(1e-6, gt=0, le=1e-2, description="Relative tolerance of the integration [-].")
    atol: float = Field(1e-8, gt=0, le=1e-2, description="Absolute tolerance of the integration.")
    max_step_fraction: float = Field(
        0.1, gt=0, le=1.0, description="Largest internal step as a fraction of the simulation step [-]."
    )


class DigesterSettings(SettingsModel):
    """Settings of one digester.

    Attributes:
        T_ad: Operating temperature [K].
        Q_substrates: Feed per substrate, in the order of the plant's feedstock
            [m3/d, or t FM/d with ``simba_q_convention``]; ``None`` leaves the feed alone.
        adm1: ADM1 parameter overrides ``{name: value}``. Only the names in
            :meth:`ADMParams.calibration_parameter_names` are accepted; a
            name that is left out keeps the model default.
        solver: ODE solver options.
    """

    model_config = STRICT

    T_ad: float = Field(313.15, ge=273.15, le=373.15, description="Operating temperature [K].")
    Q_substrates: list[float] | None = Field(
        None, description="Feed per substrate in the order of the feedstock [m3/d]; null keeps the feed."
    )
    adm1: dict[str, float] = Field(
        default_factory=dict, description="ADM1 parameter overrides {name: value}; a missing name keeps the default."
    )
    solver: SolverSettings = Field(default_factory=SolverSettings, description="ODE solver options.")

    @field_validator("Q_substrates")
    @classmethod
    def _non_negative_feed(cls, value: list[float] | None) -> list[float] | None:
        """Reject negative feed rates."""
        if value is not None and any(q < 0 for q in value):
            raise ValueError("feed rates must not be negative")
        return value

    @field_validator("adm1")
    @classmethod
    def _known_parameters(cls, value: dict[str, float]) -> dict[str, float]:
        """Allow only known ADM1 calibration parameters with positive values."""
        known = ADMParams.calibration_parameter_names()
        unknown = sorted(set(value) - set(known))
        if unknown:
            raise ValueError(f"unknown ADM1 parameter(s) {unknown}; known are {known}")
        bad = sorted(name for name, number in value.items() if not number > 0)
        if bad:
            raise ValueError(f"ADM1 parameter(s) {bad} must be positive")
        return value


class ChpSettings(SettingsModel):
    """Rating of one combined heat and power unit."""

    model_config = STRICT

    P_el_nom: float = Field(500.0, gt=0, description="Nominal electrical power [kW].")
    eta_el: float = Field(0.40, gt=0, le=1, description="Electrical efficiency [-].")
    eta_th: float = Field(0.45, ge=0, le=1, description="Thermal efficiency [-].")

    @model_validator(mode="after")
    def _total_efficiency(self) -> ChpSettings:
        """Require the electrical and thermal efficiency to sum to at most 1."""
        if self.eta_el + self.eta_th > 1.0:
            raise ValueError(f"eta_el + eta_th must not exceed 1, got {self.eta_el + self.eta_th:.3f}")
        return self


# ----------------------------------------------------------------------
# All settings
# ----------------------------------------------------------------------
class PlantSettings(SettingsModel):
    """Everything about a running plant that may be changed through an API.

    Attributes:
        T_ambient: Ambient temperature [K], used by the heat losses.
        T_ground: Ground temperature [K], used by the heat losses.
        digesters: Settings per digester, keyed by component id.
        chps: Settings per CHP, keyed by component id.
        substrate_costs: Price per substrate [EUR/t FM], keyed by substrate id.
    """

    model_config = STRICT

    T_ambient: float = Field(288.15, ge=223.15, le=333.15, description="Ambient temperature [K].")
    T_ground: float = Field(283.15, ge=253.15, le=323.15, description="Ground temperature [K].")
    digesters: dict[str, DigesterSettings] = Field(
        default_factory=dict, description="Settings per digester, keyed by component id."
    )
    chps: dict[str, ChpSettings] = Field(default_factory=dict, description="Settings per CHP, keyed by component id.")
    substrate_costs: dict[str, float] = Field(
        default_factory=dict, description="Price per substrate [EUR/t FM], keyed by substrate id."
    )

    @field_validator("substrate_costs")
    @classmethod
    def _non_negative_costs(cls, value: dict[str, float]) -> dict[str, float]:
        """Reject negative substrate costs."""
        bad = sorted(name for name, cost in value.items() if cost < 0)
        if bad:
            raise ValueError(f"substrate cost(s) {bad} must not be negative")
        return value


# ----------------------------------------------------------------------
# Reading from and applying to a plant
# ----------------------------------------------------------------------
def _components(plant: BiogasPlant, kind: ComponentType) -> dict[str, Any]:
    """Return the plant components of one type keyed by component id."""
    return {cid: c for cid, c in plant.components.items() if c.component_type is kind}


def read_settings(plant: BiogasPlant) -> PlantSettings:
    """The current settings of a plant.

    Args:
        plant: The plant.

    Returns:
        Its settings: ADM1 overrides, temperatures, feeds, solver options,
        CHP ratings and substrate prices as they are now.
    """
    digesters = {}
    costs: dict[str, float] = {}
    for cid, digester in _components(plant, ComponentType.DIGESTER).items():
        digesters[cid] = DigesterSettings(
            T_ad=float(digester.T_ad),
            Q_substrates=[float(q) for q in digester.Q_substrates],
            adm1={k: float(v) for k, v in digester.get_calibration_parameters().items()},
            solver=SolverSettings(**digester.solver_options),
        )
        if digester.feedstock is not None and not costs:
            costs = dict(digester.feedstock.substrate_costs)
    chps = {
        cid: ChpSettings(P_el_nom=float(chp.P_el_nom), eta_el=float(chp.eta_el), eta_th=float(chp.eta_th))
        for cid, chp in _components(plant, ComponentType.CHP).items()
    }
    return PlantSettings(
        T_ambient=float(plant.T_ambient),
        T_ground=float(plant.T_ground),
        digesters=digesters,
        chps=chps,
        substrate_costs=costs,
    )


def apply_settings(plant: BiogasPlant, settings: PlantSettings, runtime: Mapping[str, Any] | None = None) -> None:
    """Put settings into a plant.

    Every digester and CHP named in the settings must exist in the plant; a
    component the settings do not name is left as it is. ADM1 overrides are
    replaced as a whole, so a parameter that is no longer listed returns to
    the model default. The state of the digesters is kept: a changed
    temperature or feed takes effect from the next step on.

    Args:
        plant: The plant.
        settings: The settings.
        runtime: Unused; present so every package's ``apply_settings`` has the
            same signature.

    Raises:
        ValueError: If a component id is unknown or a feed has the wrong length.
    """
    digesters = _components(plant, ComponentType.DIGESTER)
    chps = _components(plant, ComponentType.CHP)
    unknown = sorted(set(settings.digesters) - set(digesters)) + sorted(set(settings.chps) - set(chps))
    if unknown:
        raise ValueError(f"Unknown component id(s) {unknown}; the plant has {sorted(plant.components)}.")

    plant.T_ambient = float(settings.T_ambient)
    plant.T_ground = float(settings.T_ground)
    for cid, item in settings.digesters.items():
        digester = digesters[cid]
        if item.T_ad != digester.T_ad:
            digester.set_temperature(item.T_ad, rebuild_state=False)
        if item.Q_substrates is not None:
            if digester.feedstock is not None and len(item.Q_substrates) != len(digester.feedstock.substrate_ids):
                raise ValueError(
                    f"Digester '{cid}': {len(item.Q_substrates)} feed rates given, "
                    f"the feedstock has {len(digester.feedstock.substrate_ids)} substrates."
                )
            digester.Q_substrates = list(item.Q_substrates)
            digester.state["Q_substrates"] = digester.Q_substrates
        digester.clear_calibration_parameters()
        if item.adm1:
            digester.apply_calibration_parameters(dict(item.adm1))
        digester.solver_options = item.solver.model_dump()
    for cid, item in settings.chps.items():
        chp = chps[cid]
        chp.P_el_nom, chp.eta_el, chp.eta_th = float(item.P_el_nom), float(item.eta_el), float(item.eta_th)
    if settings.substrate_costs:
        for digester in digesters.values():
            if digester.feedstock is not None:
                digester.feedstock.set_substrate_costs(dict(settings.substrate_costs))


__all__ = ["ChpSettings", "DigesterSettings", "PlantSettings", "SolverSettings", "apply_settings", "read_settings"]
