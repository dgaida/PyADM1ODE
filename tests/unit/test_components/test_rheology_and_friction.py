"""Shear-thinning viscosity of digester content, pipe friction of the pump, power-law mixer."""

from __future__ import annotations

import math

import pytest

from pyadm1.components.mechanical import Mixer, Pump
from pyadm1.components.mechanical.rheology import (
    DEFAULT_RHEOLOGY,
    TS_POWER_LAW_MIN,
    SludgeRheology,
    apparent_viscosity,
    friction_factor,
    impeller_shear_rate,
    pipe_friction,
    pipe_viscosity,
    water_viscosity,
)

T40 = 313.15
DT = 1.0 / 24.0


class TestRheology:
    def test_water_viscosity_matches_table_values(self) -> None:
        assert water_viscosity(293.15) == pytest.approx(1.00e-3, rel=0.01)
        assert water_viscosity(313.15) == pytest.approx(0.653e-3, rel=0.01)

    def test_toolbox_coefficients(self) -> None:
        # K = 0.05 exp(0.45 TS), n = 0.67 exp(-0.07 TS), factor 1.3 exp(-0.014 T)
        assert DEFAULT_RHEOLOGY.flow_index(8.0) == pytest.approx(0.67 * math.exp(-0.56))
        assert DEFAULT_RHEOLOGY.temperature_factor(T40) == pytest.approx(1.3 * math.exp(-0.014 * 40.0))
        expected = 1.3 * math.exp(-0.56) * 0.05 * math.exp(3.6)
        assert DEFAULT_RHEOLOGY.consistency_index(8.0, T40) == pytest.approx(expected)

    def test_viscosity_falls_with_shear_and_rises_with_solids(self) -> None:
        slow, fast = apparent_viscosity(1.0, 8.0, T40), apparent_viscosity(100.0, 8.0, T40)
        assert fast < slow
        n = DEFAULT_RHEOLOGY.flow_index(8.0)
        assert fast / slow == pytest.approx(100.0 ** (n - 1.0))
        assert apparent_viscosity(50.0, 10.0, T40) > apparent_viscosity(50.0, 6.0, T40)
        assert apparent_viscosity(50.0, 8.0, 323.15) < apparent_viscosity(50.0, 8.0, 303.15)

    def test_thin_liquid_returns_to_water_without_a_jump(self) -> None:
        assert apparent_viscosity(50.0, 0.0, T40) == pytest.approx(water_viscosity(T40))
        below = apparent_viscosity(50.0, TS_POWER_LAW_MIN - 1.0e-9, T40)
        above = apparent_viscosity(50.0, TS_POWER_LAW_MIN, T40)
        assert below == pytest.approx(above, rel=1.0e-6)
        values = [apparent_viscosity(50.0, ts, T40) for ts in (0.0, 1.0, 2.0, 3.0, 5.0)]
        assert values == sorted(values)

    def test_impeller_shear_rate_is_proportional_to_speed(self) -> None:
        assert impeller_shear_rate(2.0) == pytest.approx(22.0)
        assert impeller_shear_rate(2.0, shear_constant=13.0) == pytest.approx(26.0)
        assert impeller_shear_rate(-1.0) == 0.0

    def test_friction_factor_regimes(self) -> None:
        assert friction_factor(0.0, 0.001) == 0.0
        assert friction_factor(1000.0, 0.001) == pytest.approx(0.064)
        # Fully rough: Swamee-Jain approaches the von Karman value for k/d = 0.001.
        assert friction_factor(1.0e8, 0.001) == pytest.approx(0.0196, rel=0.02)
        assert friction_factor(1.0e5, 0.01) > friction_factor(1.0e5, 0.0001)

    def test_laminar_pipe_follows_the_power_law_solution(self) -> None:
        # Laminar flow of a power-law fluid: dp = 4 K L / d * ((3n+1)/(4n) * 8v/d)^n
        ts, length, diameter, flow = 9.0, 50.0, 0.15, 1.0e-3
        result = pipe_friction(flow, length, diameter, 1.0e-4, 1000.0, ts, T40)
        n = DEFAULT_RHEOLOGY.flow_index(ts)
        k = DEFAULT_RHEOLOGY.consistency_index(ts, T40)
        velocity = flow / (math.pi * diameter**2 / 4.0)
        expected = 4.0 * k * length / diameter * ((3.0 * n + 1.0) / (4.0 * n) * 8.0 * velocity / diameter) ** n
        assert result.reynolds < 2300.0
        assert result.pressure_loss == pytest.approx(expected, rel=1.0e-9)
        assert result.head_loss == pytest.approx(expected / (1000.0 * 9.81))
        assert result.viscosity == pytest.approx(pipe_viscosity(velocity, diameter, ts, T40))

    def test_no_flow_no_friction_and_bad_diameter(self) -> None:
        assert pipe_friction(0.0, 50.0, 0.1, 1.0e-4, 1000.0, 8.0, T40).head_loss == 0.0
        assert pipe_friction(1.0e-3, 0.0, 0.1, 1.0e-4, 1000.0, 8.0, T40).head_loss == 0.0
        with pytest.raises(ValueError, match="diameter"):
            pipe_friction(1.0e-3, 50.0, 0.0, 1.0e-4, 1000.0, 8.0, T40)

    def test_own_coefficients(self) -> None:
        thin = SludgeRheology(k_ref=0.01)
        assert apparent_viscosity(50.0, 8.0, T40, thin) == pytest.approx(apparent_viscosity(50.0, 8.0, T40) / 5.0)
        assert SludgeRheology(**thin.to_dict()) == thin


class TestPumpFriction:
    def test_without_a_pipe_nothing_changes(self) -> None:
        pump = Pump("p", Q_nom=30.0, pressure_head=5.0)
        result = pump.step(0.0, DT, {"Q_in": 26.0, "TS": 12.0})

        assert result["pressure_friction"] == 0.0
        assert result["pressure_total"] == pytest.approx(5.0)
        assert "pipe_velocity" not in result
        # rho g Q H / (eta_pump eta_motor)
        eta = result["efficiency"]
        assert result["P_consumed"] == pytest.approx(1020.0 * 9.81 * 26.0 / 86400.0 * 5.0 / 1000.0 / eta / 0.9)

    def test_friction_head_is_added_to_the_head(self) -> None:
        plain = Pump("p", Q_nom=30.0, pressure_head=5.0)
        piped = Pump("q", Q_nom=30.0, pressure_head=5.0, pipe_length=80.0, pipe_diameter=0.1)
        inputs = {"Q_in": 26.0, "TS": 9.0, "T_in": T40}

        base, result = plain.step(0.0, DT, inputs), piped.step(0.0, DT, inputs)

        expected = pipe_friction(26.0 / 86400.0, 80.0, 0.1, 1.0e-4, 1020.0, 9.0, T40)
        assert result["pressure_friction"] == pytest.approx(expected.head_loss)
        assert result["pressure_total"] == pytest.approx(5.0 + expected.head_loss)
        assert result["P_consumed"] == pytest.approx(base["P_consumed"] * (5.0 + expected.head_loss) / 5.0)
        assert result["fluid_ts"] == 9.0 and result["pipe_reynolds"] == pytest.approx(expected.reynolds)

    def test_thicker_liquid_and_narrower_pipe_cost_more(self) -> None:
        def head(ts: float, diameter: float) -> float:
            pump = Pump("p", Q_nom=30.0, pressure_head=5.0, pipe_length=80.0, pipe_diameter=diameter)
            return pump.step(0.0, DT, {"Q_in": 26.0, "TS": ts, "T_in": T40})["pressure_friction"]

        assert head(6.0, 0.1) < head(9.0, 0.1) < head(12.0, 0.1)
        assert head(9.0, 0.1) < head(9.0, 0.08)

    def test_fixed_speed_pump_meets_the_friction_of_its_nominal_flow(self) -> None:
        kwargs = {"Q_nom": 720.0, "pressure_head": 5.0, "pipe_length": 80.0}
        steady = Pump("a", speed_control=True, **kwargs).step(0.0, DT, {"Q_in": 26.0, "TS": 9.0})
        cycling = Pump("b", speed_control=False, **kwargs).step(0.0, DT, {"Q_in": 26.0, "TS": 9.0})

        assert cycling["pipe_velocity"] == pytest.approx(720.0 / 86400.0 / (math.pi * 0.05**2))
        assert cycling["pressure_friction"] > steady["pressure_friction"]

    def test_solids_come_from_the_input_then_the_stream_then_the_default(self) -> None:
        pump = Pump("p", pipe_length=50.0, fluid_ts=6.0)
        state = [0.0] * 37
        state[12] = 60.0  # X_PS_ch [kg COD/m3]

        assert pump.step(0.0, DT, {"Q_in": 10.0})["fluid_ts"] == 6.0
        from_state = pump.step(0.0, DT, {"Q_in": 10.0, "state_in": state})["fluid_ts"]
        assert from_state > 0.0 and from_state != 6.0
        assert pump.step(0.0, DT, {"Q_in": 10.0, "state_in": state, "TS": 4.0})["fluid_ts"] == 4.0
        assert pump.step(0.0, DT, {"Q_in": 10.0, "TS": float("nan")})["fluid_ts"] == 6.0

    def test_stopped_pump_reports_zero(self) -> None:
        result = Pump("p", pipe_length=50.0).step(0.0, DT, {"Q_in": 0.0})
        assert result["pressure_friction"] == 0.0 and result["pressure_total"] == 0.0 and result["P_consumed"] == 0.0

    def test_validation_and_round_trip(self) -> None:
        with pytest.raises(ValueError, match="pipe_length"):
            Pump("p", pipe_length=-1.0)
        with pytest.raises(ValueError, match="pipe_diameter"):
            Pump("p", pipe_diameter=0.0)

        pump = Pump("p", pipe_length=40.0, pipe_diameter=0.125, pipe_roughness=0.05, fluid_ts=8.0, rheology={"k_ref": 0.02})
        restored = Pump.from_dict(pump.to_dict())

        assert (restored.pipe_length, restored.pipe_diameter, restored.pipe_roughness) == (40.0, 0.125, 0.05)
        assert restored.fluid_ts == 8.0 and restored.rheology == SludgeRheology(k_ref=0.02)
        assert Pump.from_dict(Pump("plain").to_dict()).pipe_length is None

    def test_pump_from_an_older_release_has_no_pipe(self) -> None:
        pump = Pump("p", Q_nom=30.0, pressure_head=5.0)
        for name in ("pipe_length", "pipe_diameter", "pipe_roughness", "fluid_ts", "fluid_temperature", "rheology"):
            del pump.__dict__[name]

        assert pump.step(0.0, DT, {"Q_in": 26.0})["pressure_friction"] == 0.0


class TestMixerViscosityModel:
    def _mixer(self, model: str, **kwargs: object) -> Mixer:
        # A small fast impeller in thick content: the transition regime,
        # where the viscosity decides the power number.
        return Mixer(
            "m",
            tank_volume=1200.0,
            impeller_diameter=0.6,
            operating_speed=300.0,
            power_installed=30.0,
            intermittent=False,
            viscosity_model=model,
            **kwargs,
        )

    def test_default_model_is_unchanged(self) -> None:
        mixer = Mixer("m", tank_volume=1200.0, intermittent=False)
        result = mixer.step(0.0, DT, {"T_digester": 315.15, "TS": 8.0})

        expected = 0.050 * math.exp(2000.0 * (1.0 / 315.15 - 1.0 / 308.15)) * math.exp(0.5 * (8.0 - 6.0))
        assert mixer.viscosity_model.value == "newtonian"
        assert result["fluid_viscosity"] == pytest.approx(expected)

    def test_power_law_viscosity_at_the_impeller(self) -> None:
        mixer = self._mixer("power_law")
        result = mixer.step(0.0, DT, {"T_digester": 315.15, "TS": 10.0})

        shear = 11.0 * 300.0 / 60.0
        assert result["impeller_shear_rate"] == pytest.approx(shear)
        assert result["fluid_viscosity"] == pytest.approx(apparent_viscosity(shear, 10.0, 315.15))
        assert result["reynolds_number"] == pytest.approx(1020.0 * 5.0 * 0.6**2 / result["fluid_viscosity"])

    def test_slower_impeller_sees_thicker_content(self) -> None:
        full = self._mixer("power_law").step(0.0, DT, {"TS": 10.0})
        half = self._mixer("power_law").step(0.0, DT, {"TS": 10.0, "speed_setpoint": 0.5})
        newtonian_full = self._mixer("newtonian").step(0.0, DT, {"TS": 10.0})
        newtonian_half = self._mixer("newtonian").step(0.0, DT, {"TS": 10.0, "speed_setpoint": 0.5})

        assert half["fluid_viscosity"] > full["fluid_viscosity"]
        assert newtonian_half["fluid_viscosity"] == pytest.approx(newtonian_full["fluid_viscosity"])

    def test_power_rises_with_the_solids_in_the_transition_regime(self) -> None:
        thin = self._mixer("power_law").step(0.0, DT, {"TS": 8.0})
        thick = self._mixer("power_law").step(0.0, DT, {"TS": 12.0})

        assert thick["reynolds_number"] < 10000.0
        assert thick["P_running"] > thin["P_running"]

    def test_reference_solids_until_the_digester_reports(self) -> None:
        mixer = self._mixer("power_law", ts_reference=7.0)
        result = mixer.step(0.0, DT, {})
        assert result["fluid_viscosity"] == pytest.approx(apparent_viscosity(55.0, 7.0, 308.15))

    def test_given_viscosity_wins(self) -> None:
        result = self._mixer("power_law").step(0.0, DT, {"TS": 10.0, "fluid_viscosity": 0.123})
        assert result["fluid_viscosity"] == pytest.approx(0.123)

    def test_round_trip_and_unknown_model(self) -> None:
        mixer = self._mixer("power_law", shear_constant=13.0, rheology={"k_ts": 0.4})
        restored = Mixer.from_dict(mixer.to_dict())

        assert restored.viscosity_model.value == "power_law" and restored.shear_constant == 13.0
        assert restored.rheology == SludgeRheology(k_ts=0.4)
        with pytest.raises(ValueError):
            Mixer("m", viscosity_model="bingham")

    def test_mixer_from_an_older_release_stays_newtonian(self) -> None:
        mixer = Mixer("m", tank_volume=1200.0, intermittent=False)
        for name in ("viscosity_model", "shear_constant", "rheology", "_viscosity_given"):
            del mixer.__dict__[name]

        result = mixer.step(0.0, DT, {"T_digester": 315.15, "TS": 8.0})
        assert result["fluid_viscosity"] == pytest.approx(
            0.050 * math.exp(2000.0 * (1.0 / 315.15 - 1.0 / 308.15)) * math.exp(1.0)
        )
