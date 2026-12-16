"""Elemental composition of substrates and the gas expected from their stoichiometry.

A plausibility check of substrate data and an answer to the questions an
operator asks about a feed mix: its C/N ratio, its Kjeldahl nitrogen and the
gas composition its chemistry allows. Nothing here enters the simulation.

The organic dry matter is taken as a mix of carbohydrates, proteins, lipids
and lignin with the sum formulas of the biogas toolbox of Gaida
(``chemistry_get_CHONS_of.cs``); the volatile acids of the fresh matter are
added with their own formulas. The gas follows from the equation of Buswell &
Mueller (1952) in the form extended by nitrogen and sulphur (Boyle 1977):

    ``C_c H_h O_o N_n S_s + (c - h/4 - o/2 + 3n/4 + s/2) H2O ->``
    ``(c/2 + h/8 - o/4 - 3n/8 - s/4) CH4 + (c/2 - h/8 + o/4 + 3n/8 + s/4) CO2``
    ``+ n NH3 + s H2S``

Limits
------
- The equation assumes that all organic matter is converted and none becomes
  biomass. The yields are therefore upper bounds; the methane *share* is what
  carries over to a real plant.
- Ammonia stays in the liquid as ammonium and binds carbon dioxide as
  bicarbonate, and more carbon dioxide dissolves. The raw gas of a plant
  therefore holds less CO2 than the equation gives.
  :attr:`BuswellGas.ch4_share_dry_gas` removes the CO2 bound by ammonia; the
  dissolved share is not estimated.
- Nitrogen is counted twice on purpose. The Kjeldahl nitrogen and the C/N
  ratio use the definition of crude protein (``N = RP / 6.25``), which is what
  a laboratory reports. The gas uses the nitrogen of the protein formula
  ``C5H7O2N`` (12.4 % N), so that the formula stays a molecule.
- The model itself counts carbohydrates as glucose (1.07 g COD/g); the
  formula ``C6H10O5`` used here holds 1.19 g COD/g. The methane potential of
  :meth:`~pyadm1.substrates.Feedstock.bmp_theoretical` is therefore about
  10 % lower for the carbohydrates than the value from this module.

References:
    - Buswell, A.M., Mueller, H.F. (1952): Mechanism of methane fermentation.
      Industrial & Engineering Chemistry 44, 550-552.
    - Boyle, W.C. (1977): Energy recovery from sanitary landfills - a review.
      In: Schlegel, H.G., Barnea, J. (eds.): Microbial Energy Conversion.
      Pergamon Press, Oxford, 119-138.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .feedstock import SubstrateParams

#: Molar masses of the elements [kg/kmol].
ATOMIC_MASS = {"C": 12.011, "H": 1.008, "O": 15.999, "N": 14.007, "S": 32.06}

#: Molar volume of an ideal gas at 0 degree Celsius and 1013.25 hPa [Nm3/kmol].
MOLAR_VOLUME = 22.414

#: Crude protein per Kjeldahl nitrogen [kg protein/kg N] (Weender analysis).
PROTEIN_PER_NITROGEN = 6.25

#: Sum formulas ``(C, H, O, N, S)`` of the organic matter, as in the biogas
#: toolbox: carbohydrates as a glucan unit, protein and lipid as in the ASM/ADM
#: literature, lignin after its mean monomer.
FORMULAS: dict[str, tuple[float, float, float, float, float]] = {
    "carbohydrate": (6.0, 10.0, 5.0, 0.0, 0.0),
    "protein": (5.0, 7.0, 2.0, 1.0, 0.0),
    "lipid": (57.0, 104.0, 6.0, 0.0, 0.0),
    "lignin": (10.92, 14.24, 5.76, 0.0, 0.0),
    "acetic_acid": (2.0, 4.0, 2.0, 0.0, 0.0),
    "propionic_acid": (3.0, 6.0, 2.0, 0.0, 0.0),
    "butyric_acid": (4.0, 8.0, 2.0, 0.0, 0.0),
    "valeric_acid": (5.0, 10.0, 2.0, 0.0, 0.0),
}

_ELEMENTS = ("C", "H", "O", "N", "S")


def molar_mass(formula: tuple[float, float, float, float, float]) -> float:
    """Molar mass of a sum formula ``(C, H, O, N, S)`` [kg/kmol]."""
    return sum(count * ATOMIC_MASS[element] for count, element in zip(formula, _ELEMENTS))


@dataclass(frozen=True)
class BuswellGas:
    """Gas from the complete conversion of organic matter (Buswell, extended).

    The amounts refer to whatever the composition they were computed from
    refers to: one kmol of a molecule for :func:`buswell`, one tonne of fresh
    matter for :meth:`ElementalComposition.buswell`.

    Attributes:
        ch4: Methane [kmol].
        co2: Carbon dioxide [kmol].
        nh3: Ammonia [kmol].
        h2s: Hydrogen sulphide [kmol].
    """

    ch4: float
    co2: float
    nh3: float
    h2s: float

    @property
    def total(self) -> float:
        """All four gases [kmol]."""
        return self.ch4 + self.co2 + self.nh3 + self.h2s

    @property
    def shares(self) -> dict[str, float]:
        """Molar share of each gas in the sum of the four [-]."""
        total = self.total
        if total <= 0.0:
            return {"ch4": 0.0, "co2": 0.0, "nh3": 0.0, "h2s": 0.0}
        return {"ch4": self.ch4 / total, "co2": self.co2 / total, "nh3": self.nh3 / total, "h2s": self.h2s / total}

    @property
    def ch4_share(self) -> float:
        """Methane in the sum of methane and carbon dioxide [-]."""
        gas = self.ch4 + self.co2
        return self.ch4 / gas if gas > 0.0 else 0.0

    @property
    def ch4_share_dry_gas(self) -> float:
        """Methane share when ammonia stays dissolved and binds CO2 as bicarbonate [-].

        ``NH3 + CO2 + H2O -> NH4+ + HCO3-`` takes one CO2 per ammonia out of
        the gas. CO2 dissolved beyond that is not counted, so a plant still
        measures a somewhat higher share.
        """
        co2 = max(self.co2 - self.nh3, 0.0)
        gas = self.ch4 + co2
        return self.ch4 / gas if gas > 0.0 else 0.0

    @property
    def methane_volume(self) -> float:
        """Methane [Nm3]."""
        return self.ch4 * MOLAR_VOLUME

    @property
    def biogas_volume(self) -> float:
        """Methane and carbon dioxide [Nm3]."""
        return (self.ch4 + self.co2) * MOLAR_VOLUME


def buswell(c: float, h: float, o: float, n: float = 0.0, s: float = 0.0) -> BuswellGas:
    """Gas from one kmol of ``C_c H_h O_o N_n S_s`` after Buswell & Mueller (1952) and Boyle (1977).

    Args:
        c: Carbon atoms.
        h: Hydrogen atoms.
        o: Oxygen atoms.
        n: Nitrogen atoms.
        s: Sulphur atoms.

    Returns:
        The gases in kmol per kmol of the molecule.

    Example:
        >>> buswell(6, 10, 5).ch4_share          # cellulose: half methane
        0.5
    """
    ch4 = c / 2.0 + h / 8.0 - o / 4.0 - 3.0 * n / 8.0 - s / 4.0
    co2 = c / 2.0 - h / 8.0 + o / 4.0 + 3.0 * n / 8.0 + s / 4.0
    return BuswellGas(ch4=ch4, co2=co2, nh3=float(n), h2s=float(s))


@dataclass(frozen=True)
class ElementalComposition:
    """Elements of a substrate or a feed mix, per tonne of fresh matter.

    Attributes:
        c: Carbon of the organic matter [kmol/t FM].
        h: Hydrogen of the organic matter [kmol/t FM].
        o: Oxygen of the organic matter [kmol/t FM].
        n: Nitrogen of the organic matter after the protein formula [kmol/t FM].
        s: Sulphur of the organic matter [kmol/t FM].
        organic_matter: Organic matter the elements belong to, acids
            included [kg/t FM].
        vs: Volatile solids of the dried sample [kg/t FM].
        ts: Total solids [kg/t FM].
        organic_n: Organic nitrogen after Kjeldahl, ``RP / 6.25`` [kg N/t FM].
        nh4_n: Ammonium nitrogen [kg N/t FM].
        components: Mass of each organic component [kg/t FM].
    """

    c: float
    h: float
    o: float
    n: float
    s: float
    organic_matter: float
    vs: float
    ts: float
    organic_n: float
    nh4_n: float
    components: Mapping[str, float]

    @property
    def mass(self) -> dict[str, float]:
        """Mass of each element in the organic matter [kg/t FM]."""
        return {element: getattr(self, element.lower()) * ATOMIC_MASS[element] for element in _ELEMENTS}

    @property
    def mass_fractions(self) -> dict[str, float]:
        """Share of each element in the organic matter [kg/kg]."""
        if self.organic_matter <= 0.0:
            return {element: 0.0 for element in _ELEMENTS}
        return {element: value / self.organic_matter for element, value in self.mass.items()}

    @property
    def toc(self) -> float:
        """Total organic carbon [kg C/t FM]."""
        return self.c * ATOMIC_MASS["C"]

    @property
    def tkn(self) -> float:
        """Total Kjeldahl nitrogen: organic and ammonium nitrogen [kg N/t FM]."""
        return self.organic_n + self.nh4_n

    @property
    def c_n_ratio(self) -> float:
        """Organic carbon over Kjeldahl nitrogen [kg/kg]; infinite without nitrogen."""
        return self.toc / self.tkn if self.tkn > 0.0 else float("inf")

    @property
    def thod(self) -> float:
        """Theoretical oxygen demand with nitrogen ending as ammonia [kg O2/t FM]."""
        oxygen = self.c + (self.h - 3.0 * self.n - 2.0 * self.s) / 4.0 - self.o / 2.0
        return oxygen * 2.0 * ATOMIC_MASS["O"]

    def formula(self) -> dict[str, float]:
        """Sum formula normalised to one carbon atom, e.g. ``{"C": 1, "H": 1.6, ...}``."""
        if self.c <= 0.0:
            return {element: 0.0 for element in _ELEMENTS}
        return {element: getattr(self, element.lower()) / self.c for element in _ELEMENTS}

    def buswell(self) -> BuswellGas:
        """Gas from the complete conversion of the organic matter [kmol/t FM]."""
        return buswell(self.c, self.h, self.o, self.n, self.s)

    @property
    def methane_yield_vs(self) -> float:
        """Methane from complete conversion per volatile solids [Nm3 CH4/t VS]; 0 without VS."""
        return self.buswell().methane_volume / self.vs * 1000.0 if self.vs > 0.0 else 0.0

    def summary(self) -> dict[str, float]:
        """The figures an operator asks for, as a flat mapping."""
        gas = self.buswell()
        return {
            "TS_kg_per_t": self.ts,
            "VS_kg_per_t": self.vs,
            "TOC_kg_per_t": self.toc,
            "TKN_kg_per_t": self.tkn,
            "NH4_N_kg_per_t": self.nh4_n,
            "C_N_ratio": self.c_n_ratio,
            "ThOD_kg_per_t": self.thod,
            "CH4_share": gas.ch4_share,
            "CH4_share_dry_gas": gas.ch4_share_dry_gas,
            "CH4_Nm3_per_t": gas.methane_volume,
            "biogas_Nm3_per_t": gas.biogas_volume,
            "CH4_Nm3_per_t_VS": self.methane_yield_vs,
        }


def elemental_composition(
    substrate: SubstrateParams, density: float = 1000.0, protein_sulphur: float = 0.0
) -> ElementalComposition:
    """Elemental composition of one substrate from its Weender analysis.

    Carbohydrates are what remains of the dry matter after ash, crude protein,
    crude lipids and lignin. Lignin is known only from a van Soest analysis
    (``ADL``); without it the lignin counts as carbohydrate, which raises the
    methane from the equation a little.

    Args:
        substrate: The substrate.
        density: Fresh-matter density [kg/m3], to refer acids and ammonium,
            which are given per m3, to the tonne.
        protein_sulphur: Sulphur of the protein [kg S/kg protein]. The
            Weender analysis does not measure it; plant proteins hold about
            0.005 to 0.015. With the default 0 the equation gives no H2S.

    Returns:
        The composition per tonne of fresh matter.
    """
    per_tonne = 1000.0 / float(density)  # m3 per t FM
    ts = float(substrate.TS)
    lignin = float(substrate.ADL) * ts if substrate.ADL is not None else 0.0
    protein = substrate.fRP * ts
    lipid = substrate.fRFe * ts
    vs = ts * (1.0 - substrate.fRA)
    carbohydrate = max(vs - protein - lipid - lignin, 0.0)
    acids = [mass * per_tonne for mass in substrate.vfa_masses]

    components = {
        "carbohydrate": carbohydrate,
        "protein": protein,
        "lipid": lipid,
        "lignin": lignin,
        "acetic_acid": acids[0],
        "propionic_acid": acids[1],
        "butyric_acid": acids[2],
        "valeric_acid": acids[3],
    }
    kmol = dict.fromkeys(_ELEMENTS, 0.0)
    for name, mass in components.items():
        formula = FORMULAS[name]
        amount = mass / molar_mass(formula)  # kmol/t FM
        for count, element in zip(formula, _ELEMENTS):
            kmol[element] += count * amount
    kmol["S"] += protein * float(protein_sulphur) / ATOMIC_MASS["S"]

    return ElementalComposition(
        c=kmol["C"],
        h=kmol["H"],
        o=kmol["O"],
        n=kmol["N"],
        s=kmol["S"],
        organic_matter=sum(components.values()),
        vs=vs,
        ts=ts,
        organic_n=protein / PROTEIN_PER_NITROGEN,
        nh4_n=float(substrate.NH4) * per_tonne,
        components=components,
    )


def blend_compositions(compositions: list[ElementalComposition], masses: list[float]) -> ElementalComposition:
    """Composition of a mix of substrates.

    Args:
        compositions: One composition per substrate.
        masses: Fresh matter of each substrate in the mix [t or t/d].

    Returns:
        The mass-weighted composition per tonne of the mix; all zero for an
        empty mix.

    Raises:
        ValueError: If the two lists differ in length.
    """
    if len(compositions) != len(masses):
        raise ValueError(f"{len(compositions)} compositions but {len(masses)} masses.")
    total = float(sum(masses))
    weights = [float(m) / total for m in masses] if total > 0.0 else [0.0] * len(masses)

    def mixed(name: str) -> float:
        return sum(w * getattr(comp, name) for w, comp in zip(weights, compositions))

    names = sorted({key for comp in compositions for key in comp.components})
    return ElementalComposition(
        **{name: mixed(name) for name in ("c", "h", "o", "n", "s", "organic_matter", "vs", "ts", "organic_n", "nh4_n")},
        components={key: sum(w * comp.components.get(key, 0.0) for w, comp in zip(weights, compositions)) for key in names},
    )


__all__ = [
    "ATOMIC_MASS",
    "FORMULAS",
    "MOLAR_VOLUME",
    "PROTEIN_PER_NITROGEN",
    "BuswellGas",
    "ElementalComposition",
    "blend_compositions",
    "buswell",
    "elemental_composition",
    "molar_mass",
]
