"""Substrate quality over time: batches in the storage, their decay, and the way into the digester."""

from __future__ import annotations

import math
import pickle

import pytest

from pyadm1 import Feedstock
from pyadm1.components.biological.digester import Digester
from pyadm1.components.feeding.substrate_storage import StorageBatch, SubstrateStorage
from pyadm1.configurator.plant_builder import BiogasPlant
from pyadm1.configurator.plant_configurator import PlantConfigurator
from pyadm1.substrates.feedstock import QUALITY_POOLS

SUBSTRATES = ["maize_silage_milk_ripeness", "swine_manure"]
MAIZE = SUBSTRATES[0]
Q = [10.0, 5.0] + [0.0] * 8
RATE = 0.002  # 1/d, a round number for the checks


@pytest.fixture(scope="module")
def feedstock() -> Feedstock:
    return Feedstock(SUBSTRATES, feeding_freq=24, total_simtime=5)


def _plant(feedstock: Feedstock, **storage: object) -> BiogasPlant:
    plant = BiogasPlant("p")
    cfg = PlantConfigurator(plant, feedstock)
    cfg.add_digester("dig", V_liq=1000.0, V_gas=150.0, Q_substrates=list(Q))
    cfg.add_substrate_storage("silo", MAIZE, capacity=3000.0, **storage)
    cfg.add_feeder("feeder", "dig", MAIZE, storage_id="silo", Q_setpoint=10.0, enable_dosing_noise=False)
    plant.initialize()
    return plant


# ----------------------------------------------------------------------
# Feedstock
# ----------------------------------------------------------------------
class TestFeedstockQuality:
    def test_perfect_quality_is_the_analysed_blend(self, feedstock: Feedstock) -> None:
        nominal = feedstock.blended_concentrations(Q)

        assert feedstock.blended_concentrations(Q, quality=None) == nominal
        assert feedstock.blended_concentrations(Q, quality=[1.0, 1.0]) == nominal

    def test_only_the_degradable_pools_of_that_substrate_fall(self, feedstock: Feedstock) -> None:
        nominal = feedstock.blended_concentrations(Q)
        maize_only = feedstock.blended_concentrations([10.0, 0.0])
        aged = feedstock.blended_concentrations(Q, quality=[0.8, 1.0])
        maize_share = feedstock.actual_Q(Q)[0] / sum(feedstock.actual_Q(Q))

        for key in QUALITY_POOLS:
            assert aged[key] == pytest.approx(nominal[key] - 0.2 * maize_share * maize_only[key])
        for key in ("S_ac", "S_nh4", "X_I", "S_I", "S_cation", "S_anion", "S_hco3_ion"):
            assert aged[key] == nominal[key]

    def test_short_list_and_bad_values(self, feedstock: Feedstock) -> None:
        assert feedstock.blended_concentrations(Q, quality=[0.9]) == feedstock.blended_concentrations(Q, quality=[0.9, 1.0])
        with pytest.raises(ValueError, match="quality"):
            feedstock.blended_concentrations(Q, quality=[-0.1, 1.0])
        with pytest.raises(ValueError, match="quality"):
            feedstock.blended_concentrations(Q, quality=[float("nan"), 1.0])


# ----------------------------------------------------------------------
# Digester
# ----------------------------------------------------------------------
class TestDigesterQuality:
    def _digester(self, feedstock: Feedstock) -> Digester:
        digester = Digester("dig", feedstock=feedstock, V_liq=1000.0, V_gas=150.0)
        digester.initialize({"Q_substrates": list(Q)})
        return digester

    def test_default_is_the_analysed_substrate(self, feedstock: Feedstock) -> None:
        digester = self._digester(feedstock)

        assert digester.substrate_quality is None
        assert digester.step(0.0, 1.0, {})["substrate_quality_fed"] == [1.0] * 10

    def test_by_id_by_slot_and_as_a_list(self, feedstock: Feedstock) -> None:
        digester = self._digester(feedstock)

        digester.set_substrate_quality({MAIZE: 0.9})
        assert digester.substrate_quality[:2] == [0.9, 1.0]
        digester.set_substrate_quality({1: 0.95})  # the other slot keeps its value
        assert digester.substrate_quality[:2] == [0.9, 0.95]
        digester.set_substrate_quality([0.8, 1.0])
        assert digester.substrate_quality[:2] == [0.8, 1.0]
        assert digester.adm1.substrate_quality == digester.substrate_quality
        digester.set_substrate_quality([1.0, 1.0])
        assert digester.substrate_quality is None and digester.adm1.substrate_quality is None

    def test_rejects_unknown_substrate_slot_and_value(self, feedstock: Feedstock) -> None:
        digester = self._digester(feedstock)

        with pytest.raises(ValueError, match="grass"):
            digester.set_substrate_quality({"grass": 0.9})
        with pytest.raises(ValueError, match="slot"):
            digester.set_substrate_quality({25: 0.9})
        with pytest.raises(ValueError, match="quality"):
            digester.set_substrate_quality({0: -1.0})

    def test_lower_quality_gives_less_methane(self, feedstock: Feedstock) -> None:
        fresh, aged = self._digester(feedstock), self._digester(feedstock)
        aged.set_substrate_quality({MAIZE: 0.8})

        for day in range(40):
            out_fresh = fresh.step(float(day), 1.0, {})
            out_aged = aged.step(float(day), 1.0, {})

        assert out_aged["Q_ch4"] < 0.95 * out_fresh["Q_ch4"]
        assert out_aged["substrate_quality_fed"][0] == 0.8

    def test_round_trip(self, feedstock: Feedstock) -> None:
        digester = self._digester(feedstock)
        digester.set_substrate_quality({MAIZE: 0.85})

        restored = Digester.from_dict(digester.to_dict(), feedstock=feedstock)

        assert restored.substrate_quality[:2] == [0.85, 1.0]
        assert restored.adm1.substrate_quality[:2] == [0.85, 1.0]
        assert Digester.from_dict(self._digester(feedstock).to_dict(), feedstock=feedstock).substrate_quality is None

    def test_digester_from_an_older_release(self, feedstock: Feedstock) -> None:
        digester = self._digester(feedstock)
        digester.__dict__.pop("substrate_quality", None)
        digester.adm1.__dict__.pop("_substrate_quality", None)

        restored = pickle.loads(pickle.dumps(digester))  # noqa: S301 - our own object

        assert restored.step(0.0, 1.0, {})["substrate_quality_fed"] == [1.0] * 10


# ----------------------------------------------------------------------
# Storage
# ----------------------------------------------------------------------
class TestBatches:
    def test_no_information_means_perfect_quality(self) -> None:
        storage = SubstrateStorage("s")

        result = storage.step(0.0, 30.0, {"withdrawal_rate": 10.0})

        assert storage.unlimited and storage.batches == []
        assert result["quality_factor"] == 1.0 and result["quality_withdrawn"] == 1.0
        assert storage.quality_history == []

    def test_age_of_a_batch_sets_its_quality_at_the_start(self) -> None:
        storage = SubstrateStorage("s", capacity=2000.0, degradation_rate=RATE, batches=[{"amount": 800.0, "age_days": 120.0}])

        assert storage.current_level == 800.0  # the amount is what is there now
        assert storage.quality_factor == pytest.approx(math.exp(-RATE * 120.0))
        assert storage.batches[0].age == 120.0

    def test_quality_at_delivery_and_label(self) -> None:
        storage = SubstrateStorage(
            "s", degradation_rate=RATE, batches=[{"amount": 100.0, "age_days": 10.0, "quality": 0.9, "label": "2026"}]
        )

        assert storage.quality_factor == pytest.approx(0.9 * math.exp(-RATE * 10.0))
        assert storage.batches[0].label == "2026"

    def test_first_order_decay_and_mass_of_the_lost_organic_matter(self) -> None:
        storage = SubstrateStorage(
            "s", capacity=2000.0, degradation_rate=RATE, dry_matter=30.0, vs_content=90.0, batches=[{"amount": 1000.0}]
        )

        for day in range(50):
            storage.step(float(day), 1.0, {})

        quality = math.exp(-RATE * 50.0)
        assert storage.quality_factor == pytest.approx(quality)
        # Water, ash and inerts stay: only 27 % of the fresh matter can be lost.
        assert storage.current_level == pytest.approx(1000.0 * (1.0 - 0.27 * (1.0 - quality)))
        assert storage.cumulative_losses == pytest.approx(1000.0 - storage.current_level)
        assert storage.expected_quality(30.0) == pytest.approx(quality * math.exp(-RATE * 30.0))

    def test_decay_does_not_depend_on_the_step_length(self) -> None:
        def run(dt: float) -> SubstrateStorage:
            storage = SubstrateStorage("s", degradation_rate=RATE, batches=[{"amount": 500.0}])
            for i in range(round(20.0 / dt)):
                storage.step(i * dt, dt, {})
            return storage

        coarse, fine = run(1.0), run(1.0 / 24.0)
        assert coarse.quality_factor == pytest.approx(fine.quality_factor)
        assert coarse.current_level == pytest.approx(fine.current_level, rel=1.0e-6)

    def test_oldest_batch_is_drawn_first(self) -> None:
        storage = SubstrateStorage(
            "s",
            capacity=2000.0,
            degradation_rate=0.0,
            batches=[{"amount": 300.0, "quality": 1.0}, {"amount": 100.0, "age_days": 200.0, "quality": 0.7}],
        )

        assert [b.quality for b in storage.batches] == [0.7, 1.0]  # sorted by age
        assert storage.step(0.0, 1.0, {"withdrawal_rate": 60.0})["quality_withdrawn"] == pytest.approx(0.7)
        # 40 t of the old batch are left; the next 60 t take them and 20 t of the new one.
        result = storage.step(1.0, 1.0, {"withdrawal_rate": 60.0})
        assert result["quality_withdrawn"] == pytest.approx((40.0 * 0.7 + 20.0 * 1.0) / 60.0)
        assert result["n_batches"] == 1 and storage.quality_factor == pytest.approx(1.0)

    def test_mixed_withdrawal_takes_from_all_batches(self) -> None:
        storage = SubstrateStorage(
            "s",
            capacity=2000.0,
            degradation_rate=0.0,
            withdrawal="mixed",
            batches=[{"amount": 300.0}, {"amount": 100.0, "age_days": 200.0, "quality": 0.6}],
        )

        result = storage.step(0.0, 1.0, {"withdrawal_rate": 40.0})

        assert result["quality_withdrawn"] == pytest.approx(0.9)
        assert [b.amount for b in storage.batches] == pytest.approx([90.0, 270.0])

    def test_refill_is_a_new_batch(self) -> None:
        storage = SubstrateStorage("s", capacity=2000.0, degradation_rate=RATE, batches=[{"amount": 200.0, "age_days": 100.0}])

        storage.step(0.0, 1.0, {"refill_amount": 500.0})
        free = 2000.0 - storage.current_level
        assert storage.add_batch(5000.0, label="too much") == pytest.approx(free)
        assert storage.current_level == pytest.approx(2000.0)

        assert len(storage.batches) == 3 and storage.n_refills == 2
        assert storage.batches[0].age == pytest.approx(101.0)  # the old batch is still the first one
        with pytest.raises(ValueError):
            storage.add_batch(-1.0)

    def test_batches_must_fit(self) -> None:
        with pytest.raises(ValueError, match="capacity"):
            SubstrateStorage("s", capacity=100.0, batches=[{"amount": 80.0}, {"amount": 80.0}])
        with pytest.raises(ValueError):
            StorageBatch.from_dict({"amount": -5.0})

    def test_history_is_kept_once_per_interval(self) -> None:
        storage = SubstrateStorage("s", degradation_rate=RATE, batches=[{"amount": 500.0}])

        for i in range(72):
            storage.step(i / 24.0, 1.0 / 24.0, {"withdrawal_rate": 10.0})

        history = storage.quality_history
        assert [round(entry["t"], 6) for entry in history] == [
            round(1.0 / 24.0, 6),
            round(25.0 / 24.0, 6),
            round(49.0 / 24.0, 6),
        ]
        assert history[-1]["quality"] == pytest.approx(math.exp(-RATE * 49.0 / 24.0))
        assert set(history[0]) == {"t", "level", "quality", "withdrawn", "quality_withdrawn"}

    def test_round_trip_keeps_batches_and_history(self) -> None:
        storage = SubstrateStorage(
            "s",
            capacity=2000.0,
            degradation_rate=RATE,
            withdrawal="mixed",
            batches=[{"amount": 300.0, "age_days": 30.0, "label": "a"}, {"amount": 100.0, "age_days": 200.0}],
        )
        for day in range(3):
            storage.step(float(day), 1.0, {"withdrawal_rate": 10.0})

        restored = SubstrateStorage.from_dict(storage.to_dict())

        assert restored.batches == storage.batches
        assert restored.quality_history == storage.quality_history
        assert restored.withdrawal_order == storage.withdrawal_order
        assert restored.quality_factor == pytest.approx(storage.quality_factor)
        assert SubstrateStorage.from_dict(SubstrateStorage("u").to_dict()).unlimited

    def test_storage_pickled_before_the_batches(self) -> None:
        storage = SubstrateStorage("s", capacity=1000.0, initial_level=400.0)
        state = dict(storage.__dict__)
        for name in ("_batches", "quality_history", "_history_entry", "withdrawal_quality", "withdrawal_order"):
            state.pop(name)
        state.update({"current_level": 400.0, "quality_factor": 0.9, "storage_time": 25.0})
        old = SubstrateStorage.__new__(SubstrateStorage)

        old.__setstate__(state)

        assert old.current_level == 400.0 and old.quality_factor == pytest.approx(0.9)
        assert old.batches[0].age == 25.0
        assert old.step(0.0, 1.0, {"withdrawal_rate": 5.0})["quality_withdrawn"] < 0.9001


# ----------------------------------------------------------------------
# Plant
# ----------------------------------------------------------------------
class TestQualityReachesTheDigester:
    def test_unlimited_storage_feeds_the_analysed_substrate(self, feedstock: Feedstock) -> None:
        plant = _plant(feedstock)

        results = plant.step(1.0)

        assert results["dig"]["substrate_quality_fed"] == [1.0] * 10
        assert "substrate_quality" not in results["feeder"]
        assert plant.components["dig"].substrate_quality is None

    def test_digester_is_fed_with_the_quality_of_the_drawn_batch(self, feedstock: Feedstock) -> None:
        plant = _plant(feedstock, degradation_rate=RATE, batches=[{"amount": 2000.0, "age_days": 120.0}])

        results = plant.step(1.0)

        expected = math.exp(-RATE * 121.0)  # aged by the step before it is drawn
        assert results["silo"]["quality_withdrawn"] == pytest.approx(expected)
        assert results["feeder"]["substrate_quality"] == pytest.approx(expected)
        assert results["dig"]["substrate_quality_fed"][0] == pytest.approx(expected)
        assert results["dig"]["substrate_quality_fed"][1] == 1.0  # the manure has no storage

    def test_old_silage_gives_less_methane_than_fresh(self, feedstock: Feedstock) -> None:
        fresh = _plant(feedstock)
        aged = _plant(feedstock, degradation_rate=RATE, batches=[{"amount": 2000.0, "age_days": 150.0}])

        for _ in range(40):
            out_fresh, out_aged = fresh.step(1.0), aged.step(1.0)

        assert out_aged["dig"]["Q_ch4"] < 0.9 * out_fresh["dig"]["Q_ch4"]

    def test_loss_free_storage_changes_nothing(self, feedstock: Feedstock) -> None:
        fresh = _plant(feedstock)
        sealed = _plant(feedstock, degradation_rate=0.0, batches=[{"amount": 2000.0, "age_days": 300.0}])

        for _ in range(5):
            out_fresh, out_sealed = fresh.step(1.0), sealed.step(1.0)

        assert out_sealed["dig"]["Q_ch4"] == pytest.approx(out_fresh["dig"]["Q_ch4"], rel=1.0e-12)

    def test_quality_follows_the_batches_as_they_are_used_up(self, feedstock: Feedstock) -> None:
        plant = _plant(
            feedstock,
            degradation_rate=0.0,
            batches=[{"amount": 25.0, "age_days": 300.0, "quality": 0.7}, {"amount": 500.0}],
        )

        fed = [plant.step(1.0)["dig"]["substrate_quality_fed"][0] for _ in range(4)]

        assert fed[0] == pytest.approx(0.7) and fed[1] == pytest.approx(0.7)
        assert fed[2] == pytest.approx((5.0 * 0.7 + 5.0 * 1.0) / 10.0)
        assert fed[3] == pytest.approx(1.0)

    def test_quality_set_by_hand_stays_without_a_tracked_storage(self, feedstock: Feedstock) -> None:
        plant = _plant(feedstock)
        plant.components["dig"].set_substrate_quality({MAIZE: 0.9})

        assert plant.step(1.0)["dig"]["substrate_quality_fed"][0] == 0.9

    def test_plant_round_trip(self, feedstock: Feedstock, tmp_path) -> None:
        plant = _plant(feedstock, degradation_rate=RATE, batches=[{"amount": 2000.0, "age_days": 120.0}])
        plant.step(1.0)
        path = tmp_path / "plant.json"

        plant.to_json(str(path))
        restored = BiogasPlant.from_json(str(path), feedstock=feedstock)

        assert restored.components["silo"].batches == plant.components["silo"].batches
        assert restored.components["dig"].substrate_quality == plant.components["dig"].substrate_quality
