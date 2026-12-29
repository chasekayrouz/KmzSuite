"""Monoisotopic masses, plain molecular formulas and ion adducts for calculated m/z.

Each element mass is that of its most abundant isotope in unified atomic mass
units, from the NIST "Atomic Weights and Isotopic Compositions" table (the 2012
atomic mass evaluation). 1H keeps the 2016 evaluation's last digit, which
Kmz2Viewer has always used. The electron mass is the CODATA 2018 value.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

MONOISOTOPIC = {
    "C": 12.0,
    "H": 1.00782503224,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "S": 31.9720711744,
    "P": 30.97376199842,
    "F": 18.99840316273,
    "Cl": 34.968852682,
    "Br": 78.9183376,
    "I": 126.9044719,
    "Si": 27.97692653465,
    "Na": 22.989769282,
    "K": 38.9637064864,
}
ELECTRON_MASS = 0.000548579909065
MAX_COUNT = 1000  # per element; far beyond any small molecule

_ELEMENT = re.compile(r"([A-Z][a-z]*)([0-9]*)")


@dataclass(frozen=True)
class Adduct:
    """``atoms`` are the net atoms gained (positive) or lost (negative) by ``multimer`` molecules."""

    name: str
    multimer: int
    charge: int
    atoms: tuple[tuple[str, int], ...]

    @property
    def polarity(self) -> str:
        return "positive" if self.charge > 0 else "negative"


ADDUCTS = (
    Adduct("[M+H]+", 1, 1, (("H", 1),)),
    Adduct("[M+NH4]+", 1, 1, (("N", 1), ("H", 4))),
    Adduct("[M+Na]+", 1, 1, (("Na", 1),)),
    Adduct("[M+K]+", 1, 1, (("K", 1),)),
    Adduct("[M+H−H2O]+", 1, 1, (("H", -1), ("O", -1))),
    Adduct("[M]+", 1, 1, ()),
    Adduct("[M+2H]2+", 1, 2, (("H", 2),)),
    Adduct("[2M+H]+", 2, 1, (("H", 1),)),
    Adduct("[M−H]−", 1, -1, (("H", -1),)),
    Adduct("[M+Cl]−", 1, -1, (("Cl", 1),)),
    Adduct("[M+HCOO]−", 1, -1, (("C", 1), ("H", 1), ("O", 2))),
    Adduct("[M+CH3COO]−", 1, -1, (("C", 2), ("H", 3), ("O", 2))),
    Adduct("[M]−", 1, -1, ()),
    Adduct("[M−2H]2−", 1, -2, (("H", -2),)),
    Adduct("[2M−H]−", 2, -1, (("H", -1),)),
)
_BY_NAME = {adduct.name: adduct for adduct in ADDUCTS}


def adduct_named(name: str) -> Adduct:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise ValueError(f"Unknown adduct: {name}") from None


def parse_formula(text: str) -> dict[str, int]:
    """Element counts of a plain formula such as C6H12O6. Repeated elements add up."""
    counts: dict[str, int] = {}
    position = 0
    while position < len(text):
        match = _ELEMENT.match(text, position)
        if match is None:
            raise ValueError(
                f"Could not read '{text[position:]}' in formula '{text}'. "
                "Use element symbols and counts only, such as C6H12O6."
            )
        symbol, digits = match.groups()
        if symbol not in MONOISOTOPIC:
            raise ValueError(f"{symbol} is not a supported element. Use {' '.join(MONOISOTOPIC)}.")
        if digits.startswith("0"):
            raise ValueError(f"The count after {symbol} in formula '{text}' must be 1 or more.")
        counts[symbol] = counts.get(symbol, 0) + int(digits[:5] or 1)  # five digits already exceed the bound
        if counts[symbol] > MAX_COUNT:
            raise ValueError(f"Formula '{text}' has more than {MAX_COUNT} {symbol}.")
        position = match.end()
    if not counts:
        raise ValueError("Enter a formula.")
    return counts


def adduct_mz(formula: str, adduct: Adduct) -> float:
    """m/z = (n·M + adduct atoms − q·electron mass) / |q|, with signed charge q."""
    counts = parse_formula(formula)
    ion = {symbol: count * adduct.multimer for symbol, count in counts.items()}
    for symbol, change in adduct.atoms:
        ion[symbol] = ion.get(symbol, 0) + change
        if ion[symbol] < 0:
            have = counts.get(symbol, 0)
            raise ValueError(f"{formula} has {f'only {have}' if have else 'no'} {symbol} to lose for {adduct.name}.")
    if not any(ion.values()):
        raise ValueError(f"{adduct.name} leaves no atoms of {formula}.")
    terms = [MONOISOTOPIC[symbol] * count for symbol, count in ion.items()]
    return math.fsum([*terms, -adduct.charge * ELECTRON_MASS]) / abs(adduct.charge)
