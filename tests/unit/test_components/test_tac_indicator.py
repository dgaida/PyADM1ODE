"""
Acid capacity (TAC) and the charge bookkeeping the ADM1da formula relies on.

The TAC formula of ADM1da (Schlattmann 2011) subtracts the strong-ion
difference ``S_cation - S_anion``, which the substrate characterisation closes
from the charge balance and splits by sign (both pools non-negative). A
pre-inoculated state that carried its buffer as strong ions instead of ammonium
once reported far too little acid capacity — negative in long-retention stores,
which turned FOS/TAC into a division by a value drifting through zero.
"""

from __future__ import annotations

import math

import pytest

from pyadm1 import Feedstock
from pyadm1.components.biological.digester import _ADM1DA_INOCULUM_S_NH4, Digester

_IDX_S_NH4, _IDX_S_CATION, _IDX_S_ANION = 10, 29, 30

#: Strong-ion difference of the ADM1da / SIMBA# reference state
#: (S_cation 0.038553 - S_anion 0.021132).
_REFERENCE_ION_DIFFERENCE = 0.017420


@pytest.fixture
def feedstock():
    return Feedstock(["maize_silage_milk_ripeness", "cattle_manure"], feeding_freq=24, total_simtime=5)


def _digester(feedstock, **kwargs):
    return Digester(component_id="d", feedstock=feedstock, V_liq=2000.0, V_gas=400.0, **kwargs)


class TestInoculumChargeBookkeeping:
    def test_strong_ions_are_split_by_sign(self, feedstock):
        """Both strong-ion pools are non-negative and at most one is populated,
        exactly as the influent characterisation closes the charge balance."""
        state = _digester(feedstock)._build_pre_inoculated_state([20.0, 10.0])
        assert state[_IDX_S_CATION] >= 0.0 and state[_IDX_S_ANION] >= 0.0
        assert min(state[_IDX_S_CATION], state[_IDX_S_ANION]) == pytest.approx(0.0, abs=1e-12)

    def test_tank_without_substrate_still_carries_ammonium(self, feedstock):
        """A post-digester or store is seeded with the reference inoculum, not with zero N."""
        state = _digester(feedstock)._build_pre_inoculated_state([0.0, 0.0])
        assert state[_IDX_S_NH4] == pytest.approx(_ADM1DA_INOCULUM_S_NH4, rel=1e-9)

    def test_tank_without_substrate_matches_the_reference_ion_difference(self, feedstock):
        """Its buffer is carried by ammonium, so the strong-ion difference stays small."""
        state = _digester(feedstock, T_ad=298.15)._build_pre_inoculated_state([0.0, 0.0])
        difference = state[_IDX_S_CATION] - state[_IDX_S_ANION]
        assert difference == pytest.approx(_REFERENCE_ION_DIFFERENCE, abs=5e-4)

    def test_fed_tank_keeps_its_substrate_derived_ammonium(self, feedstock):
        """The fallback must not override a blend that has ammonium of its own.

        Maize silage alone carries little N, so the seeded value has to stay
        below the reference inoculum. (With maize + cattle slurry at 20:10 the
        two coincide — that is the very blend the ADM1da reference state was
        generated from, 1.5x its blended ammonium.)
        """
        state = _digester(feedstock)._build_pre_inoculated_state([20.0, 0.0])
        assert 0.0 < state[_IDX_S_NH4] < _ADM1DA_INOCULUM_S_NH4


class TestTacIndicator:
    def test_positive_for_a_freshly_inoculated_tank(self, feedstock):
        for feed in ([20.0, 10.0], [0.0, 0.0]):
            d = _digester(feedstock)
            d.initialize({"Q_substrates": feed})
            tac = d._compute_indicators()["TAC"]
            assert tac > 0.0, f"TAC must be positive for feed {feed}, got {tac}"

    def test_plausible_magnitude(self, feedstock):
        """Agricultural digestate titrates to roughly 5-20 kg CaCO3/m3."""
        d = _digester(feedstock)
        d.initialize({"Q_substrates": [0.0, 0.0]})
        assert 3.0 < d._compute_indicators()["TAC"] < 20.0

    def test_pure_nahco3_matches_theoretical_titration(self, feedstock):
        """0.1 M NaHCO3 at pH 7.0 titrates to ~3.872 kg CaCO3/m3 at endpoint pH 5."""
        d = _digester(feedstock, T_ad=298.15)
        st = [0.0] * 41
        K_a_co2 = 10.0**-6.35
        S_H = 10.0**-7.0
        st[9] = 0.1  # S_co2 (total IC)
        st[35] = 0.1 * K_a_co2 / (K_a_co2 + S_H)  # S_hco3_ion
        st[29] = st[35]  # Na+ spectator cation
        d.adm1_state = st
        tac_with_na = d._compute_indicators()["TAC"]
        assert tac_with_na == pytest.approx(3.8721, rel=1e-3)
        # Spectator strong ions must not change titration alkalinity.
        d.adm1_state[29] = 0.5
        assert d._compute_indicators()["TAC"] == pytest.approx(tac_with_na, rel=1e-12)

    def test_guard_reports_nan_and_warns_once(self, feedstock, monkeypatch):
        """A state whose weak-base species fall below the pH 5 endpoint yields NaN."""
        monkeypatch.setattr(Digester, "_tac_warned", False, raising=False)
        d = _digester(feedstock)
        d.initialize({"Q_substrates": [0.0, 0.0]})
        # Zero dissociated bases while keeping total pools positive (acidified below pH 5).
        d.adm1_state[31:37] = [0.0] * 6

        with pytest.warns(RuntimeWarning, match="TAC <= 0"):
            first = d._compute_indicators()["TAC"]
        assert math.isnan(first)

        # second call stays silent but keeps reporting NaN
        with _no_warning():
            second = d._compute_indicators()["TAC"]
        assert math.isnan(second)


class _no_warning:
    """Context manager asserting that no RuntimeWarning is raised."""

    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings(record=True)
        self._records = self._ctx.__enter__()
        import warnings as _w

        _w.simplefilter("always")
        return self

    def __exit__(self, *exc):
        runtime = [r for r in self._records if issubclass(r.category, RuntimeWarning)]
        self._ctx.__exit__(*exc)
        assert not runtime, f"expected no RuntimeWarning, got {[str(r.message) for r in runtime]}"
        return False
