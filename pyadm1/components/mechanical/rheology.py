"""Rheology of digester content and liquid substrate: shear-thinning viscosity and pipe friction.

Digester content and slurry are not Newtonian: their apparent viscosity falls
with the shear rate (El-Mashad et al. 2005). This module describes them as a
power-law fluid

    ``tau = K * gamma_dot ** n``,  ``eta = K * gamma_dot ** (n - 1)``

with a consistency index ``K`` [Pa s^n] that rises and a flow index ``n`` [-]
that falls with the total solids. The mixer evaluates the viscosity at the
shear rate of its impeller (Metzner & Otto 1957), the pump at the wall shear
rate of its pipe (Metzner & Reed 1955).

Coefficients
------------
The correlations for ``K``, ``n`` and the temperature factor are those of the
biogas toolbox of Gaida (``stirrer.cs``, ``pump.cs``); its source comments
give ranges after Gerber for cattle, pig and poultry material (``CK1``
0.0091-0.0791 Pa s, ``CK2`` 0.38-0.58, ``Cn1`` 0.62-0.77, ``Cn2`` 0.04-0.07).
They are typical values, not a fit to one plant: the consistency of real
digester content at equal total solids differs by an order of magnitude with
the substrate. Calibrate :class:`SludgeRheology` when the absolute power
matters.

Below ``TS_POWER_LAW_MIN`` the correlations do not hold (they do not return
to water at zero solids). There the viscosity is interpolated on a log scale
between water and the power-law value at ``TS_POWER_LAW_MIN``; this
interpolation is a continuity assumption of this module, not a literature
correlation. No yield stress is modelled, so material above about 12 % TS,
which stops flowing below a threshold stress, is outside the range.

References:
    - El-Mashad, H.M., van Loon, W.K.P., Zeeman, G., Bot, G.P.A. (2005):
      Rheological properties of dairy cattle manure. Bioresource Technology
      96, 531-535.
    - Metzner, A.B., Otto, R.E. (1957): Agitation of non-Newtonian fluids.
      AIChE Journal 3, 3-10.
    - Metzner, A.B., Reed, J.C. (1955): Flow of non-Newtonian fluids -
      correlation of the laminar, transition, and turbulent-flow regions.
      AIChE Journal 1, 434-440.
    - Swamee, P.K., Jain, A.K. (1976): Explicit equations for pipe-flow
      problems. Journal of the Hydraulics Division 102, 657-664.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: Total solids [% FM] below which the power-law correlations are replaced by
#: an interpolation towards water.
TS_POWER_LAW_MIN = 3.0

#: Reynolds number below which pipe flow is laminar.
RE_LAMINAR_MAX = 2300.0

#: Standard gravity [m/s2].
GRAVITY = 9.81

#: Smallest shear rate the power law is evaluated at [1/s]; it keeps the
#: viscosity finite when nothing moves.
_MIN_SHEAR_RATE = 1.0e-3


@dataclass(frozen=True)
class SludgeRheology:
    """Coefficients of the power-law model of digester content.

    ``K = k_ref * exp(k_ts * TS)`` and ``n = n_ref * exp(-n_ts * TS)`` with the
    total solids ``TS`` in % of the fresh matter; both are multiplied by the
    temperature factor ``a_t * exp(-b_t * T)`` with ``T`` in degree Celsius.

    Attributes:
        k_ref: Consistency index at zero solids [Pa s^n].
        k_ts: Rise of the consistency index with the solids [1/% TS].
        n_ref: Flow index at zero solids [-].
        n_ts: Fall of the flow index with the solids [1/% TS].
        a_t: Temperature factor at 0 degree Celsius [-].
        b_t: Fall of the temperature factor [1/K].
    """

    k_ref: float = 0.05
    k_ts: float = 0.45
    n_ref: float = 0.67
    n_ts: float = 0.07
    a_t: float = 1.3
    b_t: float = 0.014

    def consistency_index(self, ts: float, temperature: float) -> float:
        """Consistency index ``K`` [Pa s^n].

        Args:
            ts: Total solids [% FM].
            temperature: Fluid temperature [K].

        Returns:
            ``K`` including the temperature factor.
        """
        return self.temperature_factor(temperature) * self.k_ref * math.exp(self.k_ts * float(ts))

    def flow_index(self, ts: float) -> float:
        """Flow index ``n`` [-]; below 1 the fluid is shear-thinning.

        Args:
            ts: Total solids [% FM].

        Returns:
            ``n``.
        """
        return self.n_ref * math.exp(-self.n_ts * float(ts))

    def temperature_factor(self, temperature: float) -> float:
        """Factor on the consistency index for the temperature [-].

        Args:
            temperature: Fluid temperature [K].

        Returns:
            ``a_t * exp(-b_t * T)`` with ``T`` in degree Celsius.
        """
        return self.a_t * math.exp(-self.b_t * (float(temperature) - 273.15))

    def to_dict(self) -> dict[str, float]:
        """The coefficients as a plain mapping."""
        return {
            "k_ref": self.k_ref,
            "k_ts": self.k_ts,
            "n_ref": self.n_ref,
            "n_ts": self.n_ts,
            "a_t": self.a_t,
            "b_t": self.b_t,
        }


#: The coefficients of the biogas toolbox.
DEFAULT_RHEOLOGY = SludgeRheology()


def water_viscosity(temperature: float) -> float:
    """Dynamic viscosity of water [Pa s].

    Fourth-order polynomial in the temperature, as in the biogas toolbox;
    1.00 mPa s at 20 degree Celsius, 0.65 at 40.

    Args:
        temperature: Water temperature [K]; clipped to 0-100 degree Celsius.

    Returns:
        The viscosity.
    """
    t = min(max(float(temperature) - 273.15, 0.0), 100.0)
    return 2.6489e-11 * t**4 - 7.6244e-9 * t**3 + 8.6862e-7 * t**2 - 5.1689e-5 * t + 1.7475e-3


def _blend_towards_water(viscosity_at_min: float, ts: float, temperature: float) -> float:
    """Log-linear interpolation between water and the power-law value at ``TS_POWER_LAW_MIN``."""
    water = water_viscosity(temperature)
    share = min(max(float(ts) / TS_POWER_LAW_MIN, 0.0), 1.0)
    return math.exp((1.0 - share) * math.log(water) + share * math.log(max(viscosity_at_min, water)))


def apparent_viscosity(shear_rate: float, ts: float, temperature: float, rheology: SludgeRheology = DEFAULT_RHEOLOGY) -> float:
    """Apparent viscosity of digester content at a shear rate [Pa s].

    ``eta = K * gamma_dot ** (n - 1)``, never below water.

    Args:
        shear_rate: Shear rate [1/s].
        ts: Total solids [% FM].
        temperature: Fluid temperature [K].
        rheology: Coefficients of the power-law model.

    Returns:
        The apparent viscosity.
    """
    gamma = max(float(shear_rate), _MIN_SHEAR_RATE)
    ts_model = max(float(ts), TS_POWER_LAW_MIN)
    n = rheology.flow_index(ts_model)
    viscosity = rheology.consistency_index(ts_model, temperature) * gamma ** (n - 1.0)
    if float(ts) < TS_POWER_LAW_MIN:
        viscosity = _blend_towards_water(viscosity, ts, temperature)
    return max(viscosity, water_viscosity(temperature))


def impeller_shear_rate(speed: float, shear_constant: float = 11.0) -> float:
    """Effective shear rate at an impeller after Metzner & Otto (1957) [1/s].

    Args:
        speed: Rotational speed [1/s].
        shear_constant: Metzner-Otto constant ``k_s`` [-]; about 10 to 13 for
            propellers, paddles and turbines.

    Returns:
        ``k_s * N``.
    """
    return float(shear_constant) * max(float(speed), 0.0)


def pipe_viscosity(
    velocity: float, diameter: float, ts: float, temperature: float, rheology: SludgeRheology = DEFAULT_RHEOLOGY
) -> float:
    """Effective viscosity of a power-law fluid in a pipe [Pa s].

    The viscosity that makes ``rho * v * d / eta`` the generalised Reynolds
    number of Metzner & Reed (1955):
    ``eta = K * ((3 n + 1) / (4 n)) ** n * (8 v / d) ** (n - 1)``.

    Args:
        velocity: Mean velocity [m/s].
        diameter: Inner pipe diameter [m].
        ts: Total solids [% FM].
        temperature: Fluid temperature [K].
        rheology: Coefficients of the power-law model.

    Returns:
        The effective viscosity, never below water.
    """
    gamma = max(8.0 * float(velocity) / float(diameter), _MIN_SHEAR_RATE)
    ts_model = max(float(ts), TS_POWER_LAW_MIN)
    n = rheology.flow_index(ts_model)
    k = rheology.consistency_index(ts_model, temperature)
    viscosity = k * ((3.0 * n + 1.0) / (4.0 * n)) ** n * gamma ** (n - 1.0)
    if float(ts) < TS_POWER_LAW_MIN:
        viscosity = _blend_towards_water(viscosity, ts, temperature)
    return max(viscosity, water_viscosity(temperature))


def friction_factor(reynolds: float, relative_roughness: float) -> float:
    """Darcy friction factor of a pipe [-].

    ``64 / Re`` in laminar flow, the explicit approximation of the
    Colebrook-White equation by Swamee & Jain (1976) in turbulent flow. With
    the generalised Reynolds number the turbulent value is on the safe side
    for a shear-thinning fluid, which has less friction than a Newtonian one
    at the same Reynolds number.

    Args:
        reynolds: Reynolds number [-].
        relative_roughness: Roughness divided by the inner diameter [-].

    Returns:
        The friction factor; 0 without flow.
    """
    re = float(reynolds)
    if re <= 0.0:
        return 0.0
    if re < RE_LAMINAR_MAX:
        return 64.0 / re
    return 0.25 / math.log10(max(float(relative_roughness), 0.0) / 3.7 + 5.74 / re**0.9) ** 2


@dataclass(frozen=True)
class PipeFriction:
    """Friction of a flow through a straight pipe.

    Attributes:
        velocity: Mean velocity [m/s].
        viscosity: Effective viscosity [Pa s].
        reynolds: (Generalised) Reynolds number [-].
        friction_factor: Darcy friction factor [-].
        pressure_loss: Pressure loss over the pipe [Pa].
        head_loss: The same as a head of the fluid [m].
    """

    velocity: float
    viscosity: float
    reynolds: float
    friction_factor: float
    pressure_loss: float
    head_loss: float


def pipe_friction(
    flow: float,
    length: float,
    diameter: float,
    roughness: float,
    density: float,
    ts: float,
    temperature: float,
    rheology: SludgeRheology = DEFAULT_RHEOLOGY,
) -> PipeFriction:
    """Friction loss of digester content in a straight pipe (Darcy-Weisbach).

    ``dp = lambda * L / d * rho * v ** 2 / 2``.

    Args:
        flow: Volume flow while the pump runs [m3/s].
        length: Pipe length [m].
        diameter: Inner pipe diameter [m].
        roughness: Absolute roughness of the pipe wall [m].
        density: Fluid density [kg/m3].
        ts: Total solids of the fluid [% FM].
        temperature: Fluid temperature [K].
        rheology: Coefficients of the power-law model.

    Returns:
        Velocity, viscosity, Reynolds number, friction factor and loss.

    Raises:
        ValueError: If the diameter is not positive.
    """
    if diameter <= 0.0:
        raise ValueError(f"The pipe diameter must be positive, got {diameter}.")
    velocity = max(float(flow), 0.0) / (math.pi * diameter**2 / 4.0)
    if velocity <= 0.0 or length <= 0.0:
        return PipeFriction(velocity, 0.0, 0.0, 0.0, 0.0, 0.0)
    viscosity = pipe_viscosity(velocity, diameter, ts, temperature, rheology)
    reynolds = float(density) * velocity * diameter / viscosity
    factor = friction_factor(reynolds, float(roughness) / diameter)
    pressure_loss = factor * float(length) / diameter * float(density) * velocity**2 / 2.0
    return PipeFriction(velocity, viscosity, reynolds, factor, pressure_loss, pressure_loss / (float(density) * GRAVITY))


__all__ = [
    "DEFAULT_RHEOLOGY",
    "GRAVITY",
    "RE_LAMINAR_MAX",
    "TS_POWER_LAW_MIN",
    "PipeFriction",
    "SludgeRheology",
    "apparent_viscosity",
    "friction_factor",
    "impeller_shear_rate",
    "pipe_friction",
    "pipe_viscosity",
    "water_viscosity",
]
