"""Process indicators of the digester, CHP heat rating, heating efficiency and sensor recalibration."""

import math
from typing import ClassVar

import numpy as np
import pytest

from pyadm1 import Feedstock
from pyadm1.components.biological import Digester
from pyadm1.components.energy.chp import CHP
from pyadm1.components.energy.heating import HeatingSystem
from pyadm1.components.sensors import PhysicalSensor
from pyadm1.core.adm1 import INHIBITION_NAMES, PROCESS_RATE_NAMES

FEED = [11.4, 6.1]


@pytest.fixture(scope="module")
def digester_run():
    """A digester after three days of feeding, with the outputs of the last step."""
    feedstock = Feedstock(["maize_silage_milk_ripeness", "cattle_manure"])
    digester = Digester("dig", feedstock, V_liq=1200.0, V_gas=216.0)
    digester.initialize({"Q_substrates": FEED})
    out = {}
    for day in range(3):
        out = digester.step(float(day), 1.0, {})
    return digester, feedstock, out


class TestProcessDiagnostics:
    def test_names_cover_all_rates_and_factors(self, digester_run):
        digester, _, _ = digester_run
        diag = digester.adm1.process_diagnostics(digester.adm1_state)
        assert tuple(diag["rates"]) == PROCESS_RATE_NAMES
        assert tuple(diag["inhibition"]) == INHIBITION_NAMES
        assert len(PROCESS_RATE_NAMES) == 24

    def test_inhibition_factors_lie_between_zero_and_one(self, digester_run):
        digester, _, _ = digester_run
        factors = digester.adm1.process_diagnostics(digester.adm1_state)["inhibition"]
        assert all(0.0 <= value <= 1.0 for value in factors.values())
        # The product applied to acetate uptake is its single terms multiplied.
        expected = factors["I_pH_ac"] * factors["I_IN"] * factors["I_nh3"] * factors["I_HAc"]
        assert factors["I_ac"] == pytest.approx(expected)

    def test_rates_are_the_ones_the_model_integrates(self, digester_run):
        """Biomass balance of the ODE: dX/dt = D_in*X_in - D_out*X + Y*rho - rho_dec."""
        digester, _, _ = digester_run
        adm1 = digester.adm1
        state = digester.adm1_state
        rates = adm1.process_diagnostics(state)["rates"]
        derivative = adm1.ADM_ODE(0.0, state)
        q_in = float(np.sum(adm1._Q))
        d_in = q_in / adm1.V_liq
        d_out = max(q_in - adm1._q_S_loss_last, 0.0) / adm1.V_liq
        idx_x_ac = 27
        expected = (
            d_in * adm1._state_input[idx_x_ac]
            - d_out * state[idx_x_ac]
            + adm1._kinetic["Y_ac"] * rates["ac"]
            - rates["dec_ac"]
        )
        assert derivative[idx_x_ac] == pytest.approx(expected, rel=1e-12, abs=1e-15)

    def test_diagnostics_ph_matches_the_digester_output(self, digester_run):
        digester, _, out = digester_run
        assert digester.adm1.process_diagnostics(digester.adm1_state)["pH"] == pytest.approx(out["pH"])


class TestDigesterIndicators:
    def test_fos_tac_is_vfa_over_tac(self, digester_run):
        _, _, out = digester_run
        assert out["FOS_TAC"] == pytest.approx(out["VFA"] / out["TAC"])

    def test_single_acids_add_up_to_the_vfa_sum(self, digester_run):
        """VFA is the acids as acetic-acid equivalents: mol of each acid times 60 g/mol."""
        _, _, out = digester_run
        mol = (
            out["acetic_acid"] / 60.05
            + out["propionic_acid"] / 74.08
            + out["butyric_acid"] / 88.11
            + out["valeric_acid"] / 102.13
        )
        assert mol * 60.0 == pytest.approx(out["VFA"], rel=1e-9)
        ratio = (out["acetic_acid"] / 60.05) / (out["propionic_acid"] / 74.08)
        assert out["acetic_propionic_ratio"] == pytest.approx(ratio)

    def test_ammonia_species_add_up_to_tan(self, digester_run):
        _, _, out = digester_run
        assert out["NH3_N"] > 0.0
        assert (out["NH4_N"] + out["NH3_N"]) / 1000.0 == pytest.approx(out["TAN"])

    def test_olr_and_yield_refer_to_the_vs_fed(self, digester_run):
        _, feedstock, out = digester_run
        q_vol = feedstock.actual_Q(FEED)
        vs_feed = sum(q * feedstock.vs_content(i) for i, q in enumerate(q_vol))
        assert out["OLR"] == pytest.approx(vs_feed / 1200.0)
        assert out["CH4_yield"] == pytest.approx(out["Q_ch4"] / (vs_feed / 1000.0))
        assert out["CH4_productivity"] == pytest.approx(out["Q_ch4"] / 1200.0)
        # Plausible range for a maize and manure mix.
        assert 1.0 < out["OLR"] < 6.0

    def test_no_feed_gives_zero_load_and_no_yield(self):
        feedstock = Feedstock(["maize_silage_milk_ripeness", "cattle_manure"])
        digester = Digester("dig", feedstock, V_liq=1200.0, V_gas=216.0)
        digester.initialize({"Q_substrates": FEED})
        out = digester.step(0.0, 1.0, {"Q_substrates": [0.0, 0.0]})
        assert out["OLR"] == 0.0
        assert math.isnan(out["CH4_yield"])

    def test_biomass_groups_and_inhibition_are_reported(self, digester_run):
        digester, _, out = digester_run
        state = digester.adm1_state
        assert out["X_acidogens"] == pytest.approx(state[22] + state[23] + state[24])
        assert out["X_acetogens"] == pytest.approx(state[25] + state[26])
        assert out["X_methanogens"] == pytest.approx(state[27] + state[28])
        assert set(out["inhibition"]) == set(INHIBITION_NAMES)


class TestChpThermalRating:
    def test_heat_follows_electricity_without_a_rating(self):
        chp = CHP("chp", P_el_nom=500.0, eta_el=0.40, eta_th=0.45)
        out = chp.step(0.0, 1.0, {"Q_ch4": 5000.0})
        assert out["P_el"] == pytest.approx(500.0)
        assert out["P_th"] == pytest.approx(562.5)

    def test_rating_caps_the_heat_but_not_the_electricity(self):
        chp = CHP("chp", P_el_nom=500.0, eta_el=0.40, eta_th=0.45, P_th_nom=400.0)
        out = chp.step(0.0, 1.0, {"Q_ch4": 5000.0})
        assert out["P_el"] == pytest.approx(500.0)
        assert out["P_th"] == pytest.approx(400.0)
        assert out["P_th_available"] == pytest.approx(400.0)

    def test_rating_does_not_bind_at_part_load(self):
        chp = CHP("chp", P_el_nom=500.0, eta_el=0.40, eta_th=0.45, P_th_nom=400.0)
        out = chp.step(0.0, 1.0, {"Q_ch4": 5000.0, "load_setpoint": 0.5})
        assert out["P_th"] == pytest.approx(281.25)

    def test_rating_round_trips_and_rejects_negative_values(self):
        chp = CHP("chp", P_th_nom=400.0)
        assert CHP.from_dict(chp.to_dict()).P_th_nom == 400.0
        assert CHP.from_dict(CHP("chp").to_dict()).P_th_nom is None
        with pytest.raises(ValueError, match="P_th_nom"):
            CHP("chp", P_th_nom=-1.0)


class TestHeatingEfficiency:
    INPUTS: ClassVar[dict] = {"T_digester": 315.15, "T_ambient": 285.15}

    def test_default_efficiency_changes_nothing(self):
        heating = HeatingSystem("h", heat_loss_coefficient=0.5)
        out = heating.step(0.0, 1.0, {**self.INPUTS, "P_th_available": 100.0})
        assert out["Q_heat_demand"] == pytest.approx(15.0)
        assert out["P_th_used"] == pytest.approx(15.0)
        assert out["Q_heat_supplied"] == pytest.approx(15.0)

    def test_losses_raise_what_the_sources_have_to_deliver(self):
        heating = HeatingSystem("h", heat_loss_coefficient=0.5, efficiency=0.75)
        out = heating.step(0.0, 1.0, {**self.INPUTS, "P_th_available": 100.0})
        assert out["Q_heat_demand"] == pytest.approx(15.0)
        assert out["P_th_used"] == pytest.approx(20.0)
        assert out["P_aux_heat"] == 0.0
        assert out["Q_heat_supplied"] == pytest.approx(15.0)

    def test_auxiliary_heat_covers_the_rest_at_the_source_side(self):
        heating = HeatingSystem("h", heat_loss_coefficient=0.5, efficiency=0.75)
        out = heating.step(0.0, 1.0, {**self.INPUTS, "P_th_available": 8.0})
        assert out["P_th_used"] == pytest.approx(8.0)
        assert out["P_aux_heat"] == pytest.approx(12.0)
        assert heating.state["energy_consumed"] == pytest.approx(12.0 * 24.0)

    def test_efficiency_round_trips_and_is_validated(self):
        heating = HeatingSystem("h", efficiency=0.8)
        assert HeatingSystem.from_dict(heating.to_dict()).efficiency == 0.8
        for bad in (0.0, 1.2, -0.5):
            with pytest.raises(ValueError, match="efficiency"):
                HeatingSystem("h", efficiency=bad)


class TestSensorRecalibration:
    @staticmethod
    def _drift_after(days: int, **kwargs) -> list[float]:
        sensor = PhysicalSensor("s", sensor_type="temperature", drift_rate=0.1, **kwargs)
        sensor.initialize()
        offsets = []
        for day in range(days):
            sensor.step(float(day), 1.0, {"temperature": 315.15})
            offsets.append(sensor.drift_offset)
        return offsets

    def test_drift_grows_without_bound_by_default(self):
        offsets = self._drift_after(10)
        assert offsets[-1] == pytest.approx(1.0)

    def test_calibration_resets_the_drift(self):
        offsets = self._drift_after(10, calibration_interval=4.0)
        assert offsets[:3] == pytest.approx([0.1, 0.2, 0.3])
        assert offsets[3] == pytest.approx(0.0)
        assert offsets[7] == pytest.approx(0.0)
        assert max(offsets) == pytest.approx(0.3)

    def test_calibration_inside_a_step_keeps_the_time_since(self):
        """Interval 2.5 d, step 1 d: the third step carries half a day of drift."""
        offsets = self._drift_after(3, calibration_interval=2.5)
        assert offsets[2] == pytest.approx(0.05)

    def test_interval_and_progress_survive_a_round_trip(self):
        sensor = PhysicalSensor("s", sensor_type="temperature", drift_rate=0.1, calibration_interval=4.0)
        sensor.initialize()
        for day in range(3):
            sensor.step(float(day), 1.0, {"temperature": 315.15})
        restored = PhysicalSensor.from_dict(sensor.to_dict())
        assert restored.calibration_interval == 4.0
        assert restored.time_since_calibration == pytest.approx(3.0)
        restored.step(3.0, 1.0, {"temperature": 315.15})
        assert restored.drift_offset == pytest.approx(0.0)
