"""Elemental composition of substrates and the gas from the Buswell equation."""

from __future__ import annotations

import pytest

from pyadm1 import Feedstock
from pyadm1.substrates.elemental import (
    ATOMIC_MASS,
    FORMULAS,
    MOLAR_VOLUME,
    BuswellGas,
    blend_compositions,
    buswell,
    elemental_composition,
    molar_mass,
)

SUBSTRATES = ["maize_silage_milk_ripeness", "cattle_manure"]


@pytest.fixture(scope="module")
def feedstock() -> Feedstock:
    return Feedstock(SUBSTRATES, feeding_freq=24, total_simtime=5)


class TestBuswell:
    @pytest.mark.parametrize(
        "name, ch4, co2, litres_per_kg",
        [
            ("carbohydrate", 3.0, 3.0, 415.0),  # C6H10O5
            ("protein", 2.5, 2.5, 495.0),  # C5H7O2N
            ("lipid", 40.0, 17.0, 1013.0),  # C57H104O6
            ("acetic_acid", 1.0, 1.0, 373.0),
        ],
    )
    def test_textbook_molecules(self, name: str, ch4: float, co2: float, litres_per_kg: float) -> None:
        gas = buswell(*FORMULAS[name])

        assert (gas.ch4, gas.co2) == pytest.approx((ch4, co2))
        assert gas.methane_volume / molar_mass(FORMULAS[name]) * 1000.0 == pytest.approx(litres_per_kg, rel=0.005)

    def test_carbon_ends_in_methane_and_carbon_dioxide(self) -> None:
        for formula in FORMULAS.values():
            gas = buswell(*formula)
            assert gas.ch4 + gas.co2 == pytest.approx(formula[0])

    def test_nitrogen_and_sulphur(self) -> None:
        gas = buswell(5, 7, 2, 1, 0.1)

        assert (gas.nh3, gas.h2s) == (1.0, 0.1)
        assert gas.ch4 == pytest.approx(2.5 + 0.875 - 0.5 - 0.375 - 0.025)
        assert sum(gas.shares.values()) == pytest.approx(1.0)
        # Ammonia binds one CO2 each, so the dry gas is richer in methane.
        assert gas.ch4_share_dry_gas > gas.ch4_share

    def test_empty_gas(self) -> None:
        gas = BuswellGas(0.0, 0.0, 0.0, 0.0)
        assert gas.ch4_share == 0.0 and gas.ch4_share_dry_gas == 0.0 and gas.shares["ch4"] == 0.0


class TestSubstrateComposition:
    def test_maize_silage(self, feedstock: Feedstock) -> None:
        params = feedstock.substrates[0]
        comp = feedstock.elemental_composition(0)

        assert comp.ts == params.TS and comp.vs == pytest.approx(params.TS * (1.0 - params.fRA))
        # Crude protein is 6.25 times the Kjeldahl nitrogen.
        assert comp.organic_n == pytest.approx(params.fRP * params.TS / 6.25)
        assert comp.tkn == pytest.approx(comp.organic_n + comp.nh4_n)
        assert comp.toc == pytest.approx(comp.c * ATOMIC_MASS["C"])
        assert 30.0 < comp.c_n_ratio < 60.0  # maize silage is poor in nitrogen
        assert 0.50 < comp.buswell().ch4_share < 0.56
        assert sum(comp.mass.values()) == pytest.approx(comp.organic_matter)
        assert sum(comp.mass_fractions.values()) == pytest.approx(1.0)
        assert comp.formula()["C"] == 1.0

    def test_manure_is_rich_in_nitrogen(self, feedstock: Feedstock) -> None:
        maize, manure = feedstock.elemental_composition(0), feedstock.elemental_composition(1)

        assert manure.c_n_ratio < 15.0 < maize.c_n_ratio
        assert manure.nh4_n > maize.nh4_n

    def test_oxygen_demand_matches_the_methane(self, feedstock: Feedstock) -> None:
        comp = feedstock.elemental_composition(0)
        # One kmol of methane takes two kmol of oxygen.
        assert comp.thod == pytest.approx(comp.buswell().ch4 * 4.0 * ATOMIC_MASS["O"])
        assert comp.methane_yield_vs == pytest.approx(comp.buswell().ch4 * MOLAR_VOLUME / comp.vs * 1000.0)

    def test_buswell_exceeds_the_model_potential(self, feedstock: Feedstock) -> None:
        # Complete conversion with no inert share and C6H10O5 for carbohydrates.
        assert feedstock.elemental_composition(0).methane_yield_vs > feedstock.bmp_theoretical(0)

    def test_sulphur_only_when_given(self, feedstock: Feedstock) -> None:
        params = feedstock.substrates[0]

        assert feedstock.elemental_composition(0).buswell().h2s == 0.0
        with_s = feedstock.elemental_composition(0, protein_sulphur=0.01)
        assert with_s.s == pytest.approx(params.fRP * params.TS * 0.01 / ATOMIC_MASS["S"])
        assert with_s.buswell().h2s == pytest.approx(with_s.s)

    def test_lignin_from_a_cell_wall_analysis(self, feedstock: Feedstock) -> None:
        from dataclasses import replace

        params = replace(feedstock.substrates[0], NDF=0.45, ADL=0.03)
        comp = elemental_composition(params)

        assert comp.components["lignin"] == pytest.approx(0.03 * params.TS)
        assert comp.components["carbohydrate"] == pytest.approx(
            params.TS * (1.0 - params.fRA - params.fRP - params.fRFe - 0.03)
        )

    def test_summary_has_the_operator_figures(self, feedstock: Feedstock) -> None:
        summary = feedstock.elemental_composition(0).summary()
        for key in ("C_N_ratio", "TKN_kg_per_t", "TOC_kg_per_t", "CH4_share", "CH4_share_dry_gas", "CH4_Nm3_per_t"):
            assert key in summary


class TestMix:
    def test_mix_lies_between_its_substrates(self, feedstock: Feedstock) -> None:
        maize, manure = feedstock.elemental_composition(0), feedstock.elemental_composition(1)
        mix = feedstock.blended_elemental_composition([11.4, 6.1])

        assert manure.c_n_ratio < mix.c_n_ratio < maize.c_n_ratio
        share = 11.4 / 17.5
        assert mix.tkn == pytest.approx(share * maize.tkn + (1.0 - share) * manure.tkn)
        assert mix.components["protein"] == pytest.approx(
            share * maize.components["protein"] + (1.0 - share) * manure.components["protein"]
        )

    def test_single_substrate_mix_equals_the_substrate(self, feedstock: Feedstock) -> None:
        mix = feedstock.blended_elemental_composition([5.0, 0.0])
        assert mix.c_n_ratio == pytest.approx(feedstock.elemental_composition(0).c_n_ratio)

    def test_empty_mix_and_mismatch(self, feedstock: Feedstock) -> None:
        empty = feedstock.blended_elemental_composition([0.0, 0.0])
        assert empty.toc == 0.0 and empty.c_n_ratio == float("inf")
        with pytest.raises(ValueError, match="compositions"):
            blend_compositions([feedstock.elemental_composition(0)], [1.0, 2.0])
