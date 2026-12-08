"""Recirculation of digester liquid: flow split, loop order, reporting and heat."""

from typing import Any

import pytest

from pyadm1 import Feedstock
from pyadm1.components.base import Component, ComponentType
from pyadm1.components.energy.heating import _CP_CH, _CP_H2O, HeatingSystem, _calc_inflow_heat_kw
from pyadm1.components.mechanical.pump import Pump
from pyadm1.configurator.connection_manager import Connection
from pyadm1.configurator.plant_builder import BiogasPlant
from pyadm1.configurator.plant_configurator import PlantConfigurator

FEED = [11.4, 6.1]  # t FM/d maize silage, cattle manure


class _Tank(Component):
    """Stand-in for a digester: delivers a fixed effluent and records what it receives."""

    def __init__(self, component_id: str, q_out: float, temperature: float | None = None):
        super().__init__(component_id, ComponentType.DIGESTER, component_id)
        self.q_out = q_out
        self.temperature = temperature
        self.received: dict[str, Any] = {}
        self.initialize()

    def initialize(self, initial_state: dict[str, Any] | None = None) -> None:
        self.state = {}
        self._initialized = True

    def step(self, t: float, dt: float, inputs: dict[str, Any]) -> dict[str, Any]:
        self.received = dict(inputs)
        self.outputs_data = {"Q_out": self.q_out, "state_out": [1.0, 2.0]}
        if self.temperature is not None:
            self.outputs_data["T_out"] = self.temperature
        return self.outputs_data

    def to_dict(self) -> dict[str, Any]:
        return {"component_id": self.component_id, "component_type": self.component_type.value}

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "_Tank":
        return cls(config["component_id"], 0.0)


def _stub_plant(*edges: Connection, q_out: float = 30.0) -> BiogasPlant:
    plant = BiogasPlant("stub")
    for name in ("F1", "N1", "store"):
        plant.add_component(_Tank(name, q_out))
    for edge in edges:
        plant.add_connection(edge)
    for tank in plant.components.values():
        tank.step(0.0, 1.0, {})
    return plant


def _two_stage(flow_rate: float | None = 10.0, fraction: float | None = None, pump_id: str | None = None, t_post=303.15):
    plant = BiogasPlant("two stage", T_ambient=283.15)
    cfg = PlantConfigurator(plant, Feedstock(["maize_silage_milk_ripeness", "cattle_manure"]))
    cfg.add_digester("F1", V_liq=1200.0, V_gas=216.0, T_ad=315.15, Q_substrates=FEED)
    cfg.add_digester("N1", V_liq=1500.0, V_gas=300.0, T_ad=t_post, Q_substrates=[0.0, 0.0])
    cfg.connect("F1", "N1", "liquid")
    cfg.add_heating("heat", target_temperature=315.15, digester_id="F1")
    conn = cfg.add_recirculation("N1", "F1", flow_rate=flow_rate, fraction=fraction, pump_id=pump_id)
    plant.initialize()
    return plant, conn


class TestRecirculationEdge:
    def test_flow_rate_needs_the_recirculation_flag(self):
        with pytest.raises(ValueError, match="recirculation"):
            Connection("N1", "F1", "liquid", flow_rate=10.0)

    def test_negative_flow_rate_is_rejected(self):
        with pytest.raises(ValueError, match="negative"):
            Connection("N1", "F1", "liquid", flow_rate=-1.0, recirculation=True)

    def test_recirculation_is_always_liquid(self):
        assert Connection("N1", "F1", recirculation=True).connection_type == "liquid"
        with pytest.raises(ValueError, match="liquid"):
            Connection("N1", "F1", "gas", recirculation=True)

    def test_round_trip(self):
        data = Connection("N1", "F1", "liquid", flow_rate=12.5, recirculation=True).to_dict()
        restored = Connection.from_dict(data)
        assert restored.recirculation is True
        assert restored.flow_rate == pytest.approx(12.5)

    def test_plain_edge_is_serialized_as_before(self):
        assert Connection("F1", "N1", "liquid").to_dict() == {"from": "F1", "to": "N1", "type": "liquid"}

    def test_a_component_cannot_recirculate_into_itself(self):
        plant = BiogasPlant("stub")
        plant.add_component(_Tank("F1", 10.0))
        with pytest.raises(ValueError, match="two components"):
            plant.add_connection(Connection("F1", "F1", recirculation=True))


class TestFlowSplit:
    def test_fixed_flow_is_drawn_first_and_the_rest_goes_forward(self):
        plant = _stub_plant(
            Connection("F1", "N1", "liquid"),
            Connection("N1", "store", "liquid"),
            Connection("N1", "F1", flow_rate=10.0, recirculation=True),
        )
        assert plant._liquid_flows("N1") == pytest.approx({"F1": 10.0, "store": 20.0})

    def test_fraction_is_taken_from_the_effluent(self):
        plant = _stub_plant(
            Connection("N1", "store", "liquid"),
            Connection("N1", "F1", split_fraction=0.4, recirculation=True),
        )
        assert plant._liquid_flows("N1") == pytest.approx({"F1": 12.0, "store": 18.0})

    def test_a_pump_cannot_draw_more_than_the_source_delivers(self):
        plant = _stub_plant(
            Connection("N1", "store", "liquid"),
            Connection("N1", "F1", flow_rate=50.0, recirculation=True),
        )
        assert plant._liquid_flows("N1") == pytest.approx({"F1": 30.0, "store": 0.0})

    def test_competing_recirculations_are_scaled_alike(self):
        plant = _stub_plant(
            Connection("store", "F1", flow_rate=40.0, recirculation=True),
            Connection("store", "N1", flow_rate=20.0, recirculation=True),
        )
        assert plant._liquid_flows("store") == pytest.approx({"F1": 20.0, "N1": 10.0})

    def test_without_recirculation_every_edge_keeps_its_share(self):
        plant = _stub_plant(Connection("F1", "N1", "liquid"), Connection("F1", "store", "liquid", split_fraction=0.25))
        assert plant._liquid_flows("F1") == pytest.approx({"N1": 30.0, "store": 7.5})

    def test_received_flow_state_and_temperature(self):
        plant = _stub_plant(Connection("F1", "N1", "liquid"), Connection("N1", "F1", flow_rate=10.0, recirculation=True))
        plant.components["N1"].temperature = 300.0
        plant.step(1.0)
        plant.step(1.0)
        received = plant.components["F1"].received
        assert received["Q_in"] == pytest.approx(10.0)
        assert received["Q_recirculation"] == pytest.approx(10.0)
        assert received["state_in"] == pytest.approx([1.0, 2.0])
        assert received["T_in"] == pytest.approx(300.0)
        # The forward edge carries no recirculate.
        assert plant.components["N1"].received["Q_recirculation"] == 0.0


class TestLoopOrder:
    def test_the_loop_is_stepped_in_forward_order(self):
        # The post-digester is added first on purpose.
        plant = BiogasPlant("stub")
        for name in ("N1", "F1"):
            plant.add_component(_Tank(name, 10.0))
        plant.add_connection(Connection("N1", "F1", flow_rate=5.0, recirculation=True))
        plant.add_connection(Connection("F1", "N1", "liquid"))
        order = plant._get_execution_order()
        assert order.index("F1") < order.index("N1")

    def test_a_pump_in_the_return_line_passes_the_recirculate_on(self):
        plant, conn = _two_stage(pump_id="P_rec")
        pump = plant.components["P_rec"]
        assert isinstance(pump, Pump)
        assert pump.Q_nom == pytest.approx(10.0)
        assert (conn.from_component, conn.to_component) == ("N1", "P_rec")
        forward = next(c for c in plant.connections if c.from_component == "P_rec")
        assert plant._carries_recirculate(forward) is True
        assert plant._carries_recirculate(next(c for c in plant.connections if c.from_component == "F1")) is False

    def test_a_dry_return_line_stops_its_pump(self):
        plant, _ = _two_stage(flow_rate=0.0, pump_id="P_rec")
        plant.components["P_rec"].Q_nom = 10.0
        result = plant.step(1.0)
        assert result["P_rec"]["Q_actual"] == 0.0
        assert result["P_rec"]["P_consumed"] == 0.0


class TestAddRecirculation:
    def test_needs_exactly_one_of_flow_rate_and_fraction(self):
        cfg = PlantConfigurator(BiogasPlant("p"))
        with pytest.raises(ValueError, match="either"):
            cfg.add_recirculation("N1", "F1")
        with pytest.raises(ValueError, match="either"):
            cfg.add_recirculation("N1", "F1", flow_rate=5.0, fraction=0.2)

    def test_fraction_must_be_a_share(self):
        cfg = PlantConfigurator(BiogasPlant("p"))
        with pytest.raises(ValueError, match="fraction must be within"):
            cfg.add_recirculation("N1", "F1", fraction=1.5)


class TestTwoStagePlant:
    def test_the_recirculate_arrives_one_step_later_and_adds_to_the_throughput(self):
        plant, _ = _two_stage(flow_rate=10.0)
        first = plant.step(1.0)
        assert first["F1"]["Q_liquid_in"] == 0.0
        fresh = first["F1"]["Q_out"]

        second = plant.step(1.0)
        assert second["F1"]["Q_recirculation"] == pytest.approx(10.0)
        assert second["F1"]["Q_out"] == pytest.approx(fresh + 10.0)
        assert second["F1"]["recirculation_ratio"] == pytest.approx(10.0 / fresh)
        # The post-digester passes the recirculate through and reports none of its own.
        assert second["N1"]["Q_liquid_in"] == pytest.approx(fresh + 10.0)
        assert second["N1"]["Q_recirculation"] == 0.0

    def test_organic_loading_counts_fresh_substrate_only(self):
        plant, conn = _two_stage(flow_rate=10.0)
        with_recirculation = [plant.step(1.0) for _ in range(2)][-1]["F1"]["OLR"]
        conn.flow_rate = 0.0
        assert plant.step(1.0)["F1"]["OLR"] == pytest.approx(with_recirculation)

    def test_fraction_settles_at_the_geometric_series(self):
        plant, _ = _two_stage(flow_rate=None, fraction=0.5)
        result = {}
        for _ in range(40):
            result = plant.step(0.05)
        fresh = result["F1"]["Q_out"] - result["F1"]["Q_recirculation"]
        # Q = fresh + 0.5 Q  ->  Q = 2 fresh
        assert result["F1"]["Q_out"] == pytest.approx(2.0 * fresh, rel=1e-3)

    def test_cold_recirculate_raises_the_heat_demand(self):
        plant, _ = _two_stage(flow_rate=10.0, t_post=303.15)
        result = [plant.step(1.0) for _ in range(2)][-1]
        ts = result["F1"]["TS_liquid_in"] / 100.0
        expected = 10.0 * 1000.0 * ((1.0 - ts) * _CP_H2O + ts * _CP_CH) * (315.15 - 303.15) / 86400.0
        assert result["F1"]["T_liquid_in"] == pytest.approx(303.15)
        assert result["heat"]["Q_heat_inflow"] == pytest.approx(expected)
        assert 5.0 < expected < 6.0

    def test_plant_with_recirculation_survives_a_json_round_trip(self, tmp_path):
        plant, _ = _two_stage(flow_rate=10.0, pump_id="P_rec")
        path = tmp_path / "plant.json"
        plant.to_json(str(path))
        restored = BiogasPlant.from_json(str(path), Feedstock(["maize_silage_milk_ripeness", "cattle_manure"]))
        edge = next(c for c in restored.connections if c.recirculation)
        assert (edge.from_component, edge.to_component, edge.flow_rate) == ("N1", "P_rec", 10.0)


class TestInflowHeat:
    def test_water_at_a_known_temperature(self):
        # 10 m3/d of water warmed by 12 K: 10 * 1000 * 4.1813 * 12 / 86400 kW
        assert _calc_inflow_heat_kw(10.0, 303.15, 0.0, 315.15) == pytest.approx(5.807, abs=1e-3)

    def test_warmer_liquid_gives_heat_to_the_tank(self):
        assert _calc_inflow_heat_kw(10.0, 325.15, 0.0, 315.15) < 0.0

    def test_unknown_temperature_or_no_flow_counts_nothing(self):
        assert _calc_inflow_heat_kw(10.0, float("nan"), 8.0, 315.15) == 0.0
        assert _calc_inflow_heat_kw(0.0, 303.15, 8.0, 315.15) == 0.0

    def test_warm_inflow_lowers_the_demand_of_a_heating_system(self):
        heating = HeatingSystem("h", target_temperature=315.15, heat_loss_coefficient=0.5)
        base = heating.step(0.0, 1.0, {"T_ambient": 283.15})
        warm = heating.step(0.0, 1.0, {"T_ambient": 283.15, "Q_liquid_in": 20.0, "T_liquid_in": 325.15, "TS_liquid_in": 8.0})
        assert warm["Q_heat_inflow"] < 0.0
        assert warm["Q_heat_demand"] == pytest.approx(base["Q_heat_demand"] + warm["Q_heat_inflow"])
