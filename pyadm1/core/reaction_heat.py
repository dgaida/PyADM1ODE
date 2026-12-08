# ============================================================================
# pyadm1/core/reaction_heat.py
# ============================================================================
"""
Heat released by the anaerobic conversion inside a digester.

The heat of a reaction follows its enthalpy ΔH, not its Gibbs energy ΔG. The
values used here are the reaction enthalpies of the ADM1 uptake processes
from Table 3 of Lübken et al. (2007), column ``ΔH``:

==========================================================  ============
Reaction                                                    ΔH [kJ/mol]
==========================================================  ============
glucose + 2 H2O -> 2 acetate + 2 CO2 + 4 H2                        89.5
3 glucose -> 4 propionate + 2 acetate + 2 CO2 + 2 H2O            -183.4
glucose -> butyrate + 2 CO2 + 2 H2                                -47.5
alanine + 2 glycine + 2 H2O -> 3 acetate + CO2 + 3 NH4+            -4.0
palmitate + 14 H2O -> 8 acetate + 14 H2                           966.2
valerate + 2 H2O -> propionate + acetate + 2 H2                   136.2
butyrate + 2 H2O -> 2 acetate + 2 H2                              137.0
propionate + 2 H2O -> acetate + CO2 + 3 H2                        204.7
acetate + H+ -> CH4 + CO2                                          16.2
4 H2 + CO2 -> CH4 + 2 H2O (per mol H2)                            -63.2
==========================================================  ============

The three glucose routes give the same enthalpy for the complete conversion to
methane (-130.9 kJ/mol glucose), so the table obeys Hess's law. It is
therefore turned into one number per compound: the enthalpy released when one
kg COD of it is converted completely to methane (:data:`ENTHALPY_TO_METHANE`).
The heat of any uptake process is then the level of its substrate minus the
levels of its products, with the product split of the model itself. The total
for a substrate does not depend on the route the model takes.

An independent check with standard enthalpies of formation from the NIST
Chemistry WebBook (glucose(s) -1271.1, CH4(g) -74.6, CO2(g) -393.51 kJ/mol)
gives -133.2 kJ/mol for glucose -> 3 CH4 + 3 CO2, within 2 % of the table.

Assumptions:

- The share of the substrate built into biomass (yield ``Y``) releases no
  heat; only the catabolic share ``1 - Y`` does.
- Disintegration, hydrolysis and biomass decay are treated as thermally
  neutral. No enthalpies are available for the particulate pools.
- Standard-state enthalpies are used at digester temperature, and CO2 is
  counted as gas. CO2 that stays dissolved as bicarbonate releases
  additional heat that is not included.

Acetoclastic methanogenesis is endothermic (calorimetry: Liu et al. 2001);
the net heat comes from the fermentation of carbohydrates and from
hydrogenotrophic methanogenesis.

References:
    Lübken, M., Wichern, M., Schlattmann, M., Gronauer, A., Horn, H. (2007).
    Modelling the energy balance of an anaerobic digester fed with cattle
    manure and renewable energy crops. Water Research 41(18), 4085-4096.
    https://doi.org/10.1016/j.watres.2007.05.061

    Liu, J.-S., Marison, I. W., von Stockar, U. (2001). Microbial growth by a
    net heat up-take: a calorimetric and thermodynamic study on acetotrophic
    methanogenesis by Methanosarcina barkeri. Biotechnology and
    Bioengineering 75(2), 170-180. https://doi.org/10.1002/bit.1176
"""

from __future__ import annotations

from collections.abc import Mapping

# Reaction enthalpies [kJ/mol educt], Lübken et al. (2007), Table 3.
_DH_GLUCOSE_TO_ACETATE = 89.5
_DH_PALMITATE = 966.2
_DH_AMINO_ACIDS = -4.0  # per reaction: 1 alanine + 2 glycine
_DH_VALERATE = 136.2
_DH_BUTYRATE = 137.0
_DH_PROPIONATE = 204.7
_DH_ACETATE = 16.2
_DH_HYDROGEN = -63.2  # per mol H2

# COD of one mol of each educt [g COD/mol].
_COD_GLUCOSE = 192.0
_COD_PALMITATE = 736.0
_COD_AMINO_ACIDS = 192.0  # alanine (96) + 2 glycine (48 each)
_COD_VALERATE = 208.0
_COD_BUTYRATE = 160.0
_COD_PROPIONATE = 112.0
_COD_ACETATE = 64.0
_COD_HYDROGEN = 16.0


def _levels() -> dict[str, float]:
    """Enthalpy released per mol on complete conversion to methane [kJ/mol]."""
    h2 = -_DH_HYDROGEN
    ac = -_DH_ACETATE
    pro = -_DH_PROPIONATE + ac + 3.0 * h2
    bu = -_DH_BUTYRATE + 2.0 * ac + 2.0 * h2
    va = -_DH_VALERATE + pro + ac + 2.0 * h2
    su = -_DH_GLUCOSE_TO_ACETATE + 2.0 * ac + 4.0 * h2
    fa = -_DH_PALMITATE + 8.0 * ac + 14.0 * h2
    aa = -_DH_AMINO_ACIDS + 3.0 * ac
    return {"su": su, "aa": aa, "fa": fa, "va": va, "bu": bu, "pro": pro, "ac": ac, "h2": h2}


_COD = {
    "su": _COD_GLUCOSE,
    "aa": _COD_AMINO_ACIDS,
    "fa": _COD_PALMITATE,
    "va": _COD_VALERATE,
    "bu": _COD_BUTYRATE,
    "pro": _COD_PROPIONATE,
    "ac": _COD_ACETATE,
    "h2": _COD_HYDROGEN,
}

#: Enthalpy released when 1 kg COD of a compound is converted completely to
#: methane [MJ/kg COD]. Positive: the conversion gives off heat. Methane is the
#: reference and has the value 0.
ENTHALPY_TO_METHANE: dict[str, float] = {name: level / _COD[name] for name, level in _levels().items()}
ENTHALPY_TO_METHANE["ch4"] = 0.0

# Product split of the acetogenic steps [kg COD per kg COD converted]; the same
# constants as in the right-hand side of the model.
_SPLIT_FA = {"ac": 0.7, "h2": 0.3}
_SPLIT_VA = {"pro": 0.54, "ac": 0.31, "h2": 0.15}
_SPLIT_BU = {"ac": 0.8, "h2": 0.2}
_SPLIT_PRO = {"ac": 0.57, "h2": 0.43}
_SPLIT_CH4 = {"ch4": 1.0}

#: Seconds per day over 1000: converts MJ/d to kW.
_MJ_PER_DAY_TO_KW = 1000.0 / 86400.0


def process_heat_per_cod(kinetic: Mapping[str, float], fractions: Mapping[str, float]) -> dict[str, float]:
    """Heat released by each uptake process per kg COD it takes up.

    Args:
        kinetic: Kinetic parameters of the model with the biomass yields
            ``Y_su``, ``Y_aa``, ``Y_fa``, ``Y_c4``, ``Y_pro``, ``Y_ac``, ``Y_h2``.
        fractions: Product fractions of sugar and amino-acid uptake
            (``f_bu_su`` ... ``f_h2_aa``).

    Returns:
        Process name (as in ``PROCESS_RATE_NAMES``) -> heat [MJ/kg COD taken
        up]. Negative values mark endothermic processes.
    """
    e = ENTHALPY_TO_METHANE
    splits = {
        "su": ("su", "Y_su", {k: fractions[f"f_{k}_su"] for k in ("bu", "pro", "ac", "h2")}),
        "aa": ("aa", "Y_aa", {k: fractions[f"f_{k}_aa"] for k in ("va", "bu", "pro", "ac", "h2")}),
        "fa": ("fa", "Y_fa", _SPLIT_FA),
        "c4_va": ("va", "Y_c4", _SPLIT_VA),
        "c4_bu": ("bu", "Y_c4", _SPLIT_BU),
        "pro": ("pro", "Y_pro", _SPLIT_PRO),
        "ac": ("ac", "Y_ac", _SPLIT_CH4),
        "h2": ("h2", "Y_h2", _SPLIT_CH4),
    }
    heat: dict[str, float] = {}
    for process, (substrate, yield_key, split) in splits.items():
        products = sum(share * e[product] for product, share in split.items())
        heat[process] = (1.0 - float(kinetic[yield_key])) * (e[substrate] - products)
    return heat


def reaction_heat_kw(
    rates: Mapping[str, float],
    kinetic: Mapping[str, float],
    fractions: Mapping[str, float],
    V_liq: float,
) -> float:
    """Heat released by the conversion in a digester.

    Args:
        rates: Process rates [kg COD/(m³·d)] by name, as returned by
            :meth:`pyadm1.core.adm1.ADM1.process_diagnostics`.
        kinetic: Kinetic parameters of the model (biomass yields).
        fractions: Product fractions of sugar and amino-acid uptake.
        V_liq: Liquid volume [m³].

    Returns:
        Heat flow [kW]; positive when the conversion releases heat.
    """
    per_cod = process_heat_per_cod(kinetic, fractions)
    heat_mj_per_day = sum(per_cod[name] * float(rates[name]) for name in per_cod) * float(V_liq)
    return heat_mj_per_day * _MJ_PER_DAY_TO_KW
