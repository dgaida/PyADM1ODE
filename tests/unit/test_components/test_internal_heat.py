"""Internal heat sources of a digester: reaction enthalpy and stirrer dissipation in the heat balance."""

from typing import ClassVar

import pytest

from pyadm1 import Feedstock
from pyadm1.components.biological import Digester
from pyadm1.components.energy.heating import HeatingSystem
from pyadm1.components.mechanical.mixer import MOTOR_EFFICIENCY, Mixer
from pyadm1.configurator.plant_builder import BiogasPlant
from pyadm1.configurator.plant_configurator import PlantConfigurator
from pyadm1.core.reaction_heat import ENTHALPY_TO_METHANE, process_heat_per_cod, reaction_heat_kw

NO_GROWTH = {f"Y_{g}": 0.0 for g in ("su", "aa", "fa", "c4", "pro", "ac", "h2")}
SUGAR_ONLY_ACETATE = {"f_bu_su": 0.0, "f_pro_su": 0.0, "f_ac_su": 2.0 / 3.0, "f_h2_su": 1.0 / 3.0}
AMINO = {"f_va_aa": 0.23, "f_bu_aa": 0.26, "f_pro_aa": 0.05, "f_ac_aa": 0.40, "f_h2_aa": 0.06}


class TestEnthalpyLevels:
    def test_glucose_to_methane_matches_the_published_table(self):
        """89.5 + 2 * 16.2 - 4 * 63.2 = -130.9 kJ per mol glucose (192 g COD)."""
        assert ENTHALPY_TO_METHANE["su"] * 192.0 == pytest.approx(130.9)

    def test_glucose_level_agrees_with_enthalpies_of_formation(self):
        """NIST: glucose(s) -1271.1, CH4(g) -74.6, CO2(g) -393.51 kJ/mol."""
        from_formation = -(3 * -74.6 + 3 * -393.51 - -1271.1)
        assert ENTHALPY_TO_METHANE["su"] * 192.0 == pytest.approx(from_formation, rel=0.03)

    def test_acetate_step_is_endothermic_and_hydrogen_step_exothermic(self):
        heat = process_heat_per_cod(NO_GROWTH, {**SUGAR_ONLY_ACETATE, **AMINO})
        assert heat["ac"] * 64.0 == pytest.approx(-16.2)
        assert heat["h2"] * 16.0 == pytest.approx(63.2)

    def test_single_steps_reproduce_the_table(self):
        heat = process_heat_per_cod(NO_GROWTH, {**SUGAR_ONLY_ACETATE, **AMINO})
        # Glucose -> 2 acetate + 4 H2 is the split 2/3 acetate, 1/3 hydrogen by COD.
        assert heat["su"] * 192.0 == pytest.approx(-89.5)
        # Butyrate -> 2 acetate + 2 H2 is the model's own 0.8 / 0.2 split.
        assert heat["c4_bu"] * 160.0 == pytest.approx(-137.0)

    def test_total_heat_does_not_depend_on_the_route(self):
        """Hess's law: full conversion of 1 kg COD sugar releases the same heat for any product split."""
        e = ENTHALPY_TO_METHANE
        for split in (
            SUGAR_ONLY_ACETATE,
            {"f_bu_su": 0.13, "f_pro_su": 0.27, "f_ac_su": 0.41, "f_h2_su": 0.19},
            {"f_bu_su": 5.0 / 6.0, "f_pro_su": 0.0, "f_ac_su": 0.0, "f_h2_su": 1.0 / 6.0},
        ):
            heat = process_heat_per_cod(NO_GROWTH, {**split, **AMINO})
            bu, pro = split["f_bu_su"], split["f_pro_su"]
            acetate = split["f_ac_su"] + 0.8 * bu + 0.57 * pro
            hydrogen = split["f_h2_su"] + 0.2 * bu + 0.43 * pro
            total = heat["su"] + bu * heat["c4_bu"] + pro * heat["pro"] + acetate * heat["ac"] + hydrogen * heat["h2"]
            assert total == pytest.approx(e["su"])

    def test_growth_lowers_the_heat_of_a_step(self):
        fractions = {**SUGAR_ONLY_ACETATE, **AMINO}
        with_growth = process_heat_per_cod({**NO_GROWTH, "Y_h2": 0.06}, fractions)
        assert with_growth["h2"] == pytest.approx(0.94 * process_heat_per_cod(NO_GROWTH, fractions)["h2"])

    def test_heat_scales_with_rate_and_volume(self):
        fractions = {**SUGAR_ONLY_ACETATE, **AMINO}
        rates = dict.fromkeys(("su", "aa", "fa", "c4_va", "c4_bu", "pro", "ac"), 0.0)
        rates["h2"] = 1.0  # kg COD/(m3 d)
        # 1 kg COD/d of hydrogen = 62.5 mol/d * 63.2 kJ/mol = 3950 kJ/d per m3.
        assert reaction_heat_kw(rates, NO_GROWTH, fractions, 100.0) == pytest.approx(3950.0 * 100.0 / 86400.0)


class TestDigesterReactionHeat:
    def test_digester_reports_a_plausible_heat(self):
        feedstock = Feedstock(["maize_silage_milk_ripeness", "cattle_manure"])
        digester = Digester("dig", feedstock, V_liq=1200.0, V_gas=216.0)
        digester.initialize({"Q_substrates": [11.4, 6.1]})
        out = {}
        for day in range(5):
            out = digester.step(float(day), 1.0, {})
        heat_per_mol_ch4 = out["P_reaction_heat"] * 86400.0 / (out["Q_ch4"] / 22.414 * 1000.0)
        # Carbohydrates alone give 130.9 / 3 = 44 kJ per mol CH4; proteins,
        # lipids and growth lower it.
        assert 10.0 < heat_per_mol_ch4 < 44.0


class TestHeatingBalance:
    BASE: ClassVar[dict] = {"T_digester": 315.15, "T_ambient": 285.15, "P_th_available": 100.0}  # loss 15 kW

    def test_internal_sources_lower_the_demand(self):
        heating = HeatingSystem("h", heat_loss_coefficient=0.5)
        out = heating.step(0.0, 1.0, {**self.BASE, "P_reaction_heat": 6.0, "P_mixing_heat": 4.0})
        assert out["Q_heat_loss"] == pytest.approx(15.0)
        assert out["Q_heat_reaction"] == pytest.approx(6.0)
        assert out["Q_heat_mixing"] == pytest.approx(4.0)
        assert out["Q_heat_demand"] == pytest.approx(5.0)
        assert out["P_th_used"] == pytest.approx(5.0)
        assert out["Q_heat_surplus"] == 0.0

    def test_switch_restores_the_former_balance(self):
        heating = HeatingSystem("h", heat_loss_coefficient=0.5, internal_heat=False)
        out = heating.step(0.0, 1.0, {**self.BASE, "P_reaction_heat": 6.0, "P_mixing_heat": 4.0})
        assert out["Q_heat_demand"] == pytest.approx(15.0)
        assert out["Q_heat_reaction"] == 0.0
        assert out["Q_heat_mixing"] == 0.0

    def test_surplus_is_reported_and_demand_never_negative(self):
        heating = HeatingSystem("h", heat_loss_coefficient=0.5)
        out = heating.step(0.0, 1.0, {**self.BASE, "P_reaction_heat": 14.0, "P_mixing_heat": 6.0})
        assert out["Q_heat_demand"] == 0.0
        assert out["P_th_used"] == 0.0
        assert out["P_aux_heat"] == 0.0
        assert out["Q_heat_surplus"] == pytest.approx(5.0)

    def test_endothermic_conversion_raises_the_demand(self):
        heating = HeatingSystem("h", heat_loss_coefficient=0.5)
        out = heating.step(0.0, 1.0, {**self.BASE, "P_reaction_heat": -2.0})
        assert out["Q_heat_demand"] == pytest.approx(17.0)

    def test_switch_round_trips(self):
        heating = HeatingSystem("h", internal_heat=False)
        assert HeatingSystem.from_dict(heating.to_dict()).internal_heat is False
        assert HeatingSystem.from_dict(HeatingSystem("h").to_dict()).internal_heat is True


class TestMixerDissipation:
    def test_shaft_power_is_reported_as_dissipated(self):
        mixer = Mixer("mix", tank_volume=1200.0, intermittent=False)
        mixer.initialize()
        out = mixer.step(0.0, 1.0, {})
        assert out["P_consumed"] > 0.0
        assert out["P_dissipated"] == pytest.approx(out["P_consumed"] * MOTOR_EFFICIENCY)

    def test_idle_mixer_dissipates_nothing(self):
        mixer = Mixer("mix", tank_volume=1200.0, intermittent=False)
        mixer.initialize()
        assert mixer.step(0.0, 1.0, {"enable_mixing": False})["P_dissipated"] == 0.0


class TestPlantWiring:
    @staticmethod
    def _plant(internal_heat: bool = True) -> BiogasPlant:
        feedstock = Feedstock(["maize_silage_milk_ripeness", "cattle_manure"])
        plant = BiogasPlant("heat test", T_ambient=278.15)
        cfg = PlantConfigurator(plant, feedstock)
        cfg.add_digester("dig", V_liq=1200.0, V_gas=216.0, Q_substrates=[11.4, 6.1], k_wall=0.4, k_roof=0.6, k_ground=0.5)
        cfg.add_mixer("mix_a", "dig", intermittent=False)
        cfg.add_mixer("mix_b", "dig", intermittent=False)
        cfg.add_heating("heat", digester_id="dig", internal_heat=internal_heat)
        plant.initialize()
        return plant

    def test_heating_receives_reaction_heat_and_all_mixers(self):
        plant = self._plant()
        result = {}
        for _ in range(3):
            result = plant.step(1.0)
        heat = result["heat"]
        mixers = result["mix_a"]["P_dissipated"] + result["mix_b"]["P_dissipated"]
        assert mixers > 0.0
        assert heat["Q_heat_mixing"] == pytest.approx(mixers)
        assert heat["Q_heat_reaction"] == pytest.approx(result["dig"]["P_reaction_heat"])
        balance = heat["Q_heat_loss"] + heat["Q_heat_feed"] - heat["Q_heat_reaction"] - heat["Q_heat_mixing"]
        assert heat["Q_heat_demand"] == pytest.approx(max(0.0, balance))

    def test_demand_is_lower_than_without_internal_sources(self):
        with_sources, without = self._plant(True), self._plant(False)
        a = b = {}
        for _ in range(3):
            a, b = with_sources.step(1.0), without.step(1.0)
        assert b["heat"]["Q_heat_demand"] == pytest.approx(b["heat"]["Q_heat_loss"] + b["heat"]["Q_heat_feed"])
        assert a["heat"]["Q_heat_demand"] < b["heat"]["Q_heat_demand"]
