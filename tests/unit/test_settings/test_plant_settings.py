"""Plant settings: reading them from a plant and applying them."""

from __future__ import annotations

import pytest

from pyadm1 import BiogasPlant, Feedstock
from pyadm1.configurator.plant_configurator import PlantConfigurator
from pyadm1.core.adm_params import ADMParams
from pyadm1.settings import (
    ChpSettings,
    DigesterSettings,
    InMemorySettingsStore,
    PlantSettings,
    SettingsBound,
    SettingsService,
    SettingsValidationError,
    apply_settings,
    read_settings,
)


@pytest.fixture
def plant() -> BiogasPlant:
    feedstock = Feedstock(["maize_silage_milk_ripeness", "swine_manure"], feeding_freq=24, total_simtime=5)
    plant = BiogasPlant("demo")
    cfg = PlantConfigurator(plant, feedstock)
    cfg.add_digester("dig", V_liq=1000.0, V_gas=150.0, Q_substrates=[10.0, 5.0], k_L_a=180.0)
    cfg.add_chp("chp", P_el_nom=300.0)
    cfg.auto_connect_digester_to_chp("dig", "chp")
    plant.initialize()
    return plant


class TestRead:
    def test_reads_every_group(self, plant):
        settings = read_settings(plant)
        digester = settings.digesters["dig"]
        assert digester.Q_substrates == [10.0, 5.0]
        assert digester.adm1 == {"k_L_a": 180.0}
        assert digester.solver.method == "BDF"
        assert settings.chps["chp"].P_el_nom == 300.0
        assert set(settings.substrate_costs) == {"maize_silage_milk_ripeness", "swine_manure"}

    def test_document_round_trip(self, plant):
        settings = read_settings(plant)
        assert PlantSettings.from_document(settings.to_document()) == settings


class TestValidation:
    def test_unknown_adm1_parameter_is_rejected(self):
        with pytest.raises(SettingsValidationError, match="k_dis_PSX"):
            PlantSettings.from_document({"digesters": {"d": {"adm1": {"k_dis_PSX": 0.1}}}})

    def test_every_known_parameter_is_accepted(self):
        DigesterSettings(adm1={name: 0.5 for name in ADMParams.calibration_parameter_names()})

    def test_ranges(self):
        with pytest.raises(ValueError):
            DigesterSettings(T_ad=400.0)
        with pytest.raises(ValueError):
            DigesterSettings(Q_substrates=[1.0, -1.0])
        with pytest.raises(ValueError):
            ChpSettings(eta_el=0.6, eta_th=0.5)
        with pytest.raises(ValueError):
            PlantSettings(substrate_costs={"x": -1.0})


class TestApply:
    def test_apply_changes_the_plant(self, plant):
        settings = read_settings(plant)
        changed = PlantSettings.from_document(
            {
                **settings.to_document(),
                "T_ambient": 290.0,
                "digesters": {
                    "dig": {
                        "T_ad": 318.15,
                        "Q_substrates": [12.0, 4.0],
                        "adm1": {"k_dis_PS": 0.03},
                        "solver": {"rtol": 1e-5},
                    }
                },
                "chps": {"chp": {"P_el_nom": 350.0, "eta_el": 0.42, "eta_th": 0.45}},
                "substrate_costs": {"swine_manure": 3.0},
            }
        )
        apply_settings(plant, changed)
        digester = plant.components["dig"]
        assert plant.T_ambient == 290.0
        assert digester.T_ad == 318.15
        assert digester.Q_substrates == [12.0, 4.0]
        assert digester.get_calibration_parameters() == {"k_dis_PS": 0.03}  # k_L_a override removed
        effective = digester.adm1.get_effective_parameters()
        assert effective["k_dis_PS"] == 0.03 and effective["k_L_a"] == 200.0
        assert digester.solver_options["rtol"] == 1e-5
        assert plant.components["chp"].P_el_nom == 350.0
        assert digester.feedstock.substrate_costs["swine_manure"] == 3.0
        assert read_settings(plant).digesters["dig"].adm1 == {"k_dis_PS": 0.03}
        plant.simulate(duration=2 / 24, dt=1 / 24, save_interval=1.0)  # still runs with the new solver options

    def test_unknown_component_is_rejected(self, plant):
        with pytest.raises(ValueError, match="Unknown component"):
            apply_settings(plant, PlantSettings(digesters={"nope": DigesterSettings()}))

    def test_feed_length_is_checked(self, plant):
        with pytest.raises(ValueError, match="feed rates"):
            apply_settings(plant, PlantSettings(digesters={"dig": DigesterSettings(Q_substrates=[1.0])}))

    def test_solver_options_survive_the_plant_json(self, plant, tmp_path):
        plant.components["dig"].solver_options = {"rtol": 1e-5}
        plant.to_json(tmp_path / "plant.json")
        loaded = BiogasPlant.from_json(tmp_path / "plant.json", feedstock=plant.components["dig"].feedstock)
        assert loaded.components["dig"].solver_options == {"rtol": 1e-5}

    def test_bound_plant_follows_the_service(self, plant):
        service = SettingsService(InMemorySettingsStore(PlantSettings), initial=read_settings(plant))
        bound = SettingsBound(plant, service, apply_settings)
        service.apply({"digesters": {"dig": {"T_ad": 311.15}}}, author="t", reason="cooler")
        assert bound.sync() == 2
        assert plant.components["dig"].T_ad == 311.15
