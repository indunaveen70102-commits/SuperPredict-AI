"""Chemical formula validation, Pymatgen parsing, and Matminer Magpie descriptors.

This module is the single source of truth shared between training and inference
so that parsing, element validation, feature names, and feature ordering match
identically across the entire pipeline.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from matminer.featurizers.composition import (
    ElementProperty,
    Stoichiometry,
    TMetalFraction,
    ValenceOrbital,
)
from pymatgen.core import Composition, Element

MAX_SUPPORTED_Z = 103
MAX_FORMULA_LENGTH = 200
ALLOWED_FORMULA_RE = re.compile(r"^[A-Za-z0-9().\s]+$")


class FormulaValidationError(ValueError):
    """Raised when a chemical formula is empty, malformed, or unsupported."""


@lru_cache(maxsize=1)
def get_magpie_featurizer() -> ElementProperty:
    """Return the singleton Matminer Magpie composition featurizer."""
    return ElementProperty.from_preset("magpie", impute_nan=False)


@lru_cache(maxsize=1)
def get_composition_featurizers() -> tuple[Any, ...]:
    """Return cached Matminer composition featurizers (Stoichiometry + Magpie + ValenceOrbital + TMetalFraction)."""
    return (
        Stoichiometry(),
        get_magpie_featurizer(),
        ValenceOrbital(),
        TMetalFraction(),
    )


def get_magpie_feature_labels() -> list[str]:
    """Return the exact ordered list of 147 compositional feature labels."""
    labels: list[str] = []
    for ft in get_composition_featurizers():
        labels.extend(ft.feature_labels())
    return labels


def parse_and_validate_formula(formula: str) -> dict[str, Any]:
    """Parse and validate a chemical formula using Pymatgen.

    Raises:
        FormulaValidationError: If the formula is empty, malformed, has invalid
            stoichiometry, or contains unsupported elements (e.g. Z > 103 or dummy species).
    """
    if not isinstance(formula, str):
        raise FormulaValidationError("Chemical formula must be provided as text.")

    cleaned = formula.strip()
    if not cleaned:
        raise FormulaValidationError("Please enter a chemical formula before requesting a prediction.")

    if len(cleaned) > MAX_FORMULA_LENGTH:
        raise FormulaValidationError(
            f"Chemical formula exceeds maximum length of {MAX_FORMULA_LENGTH} characters."
        )

    if not ALLOWED_FORMULA_RE.match(cleaned):
        raise FormulaValidationError(
            "Invalid characters detected. Use standard element symbols, numbers, parentheses, and decimals (e.g., YBa2Cu3O7)."
        )

    if not re.search(r"[A-Za-z]", cleaned):
        raise FormulaValidationError("Formula must contain at least one chemical element symbol.")

    if re.search(r"(?<![0-9.])0(?![0-9.])", cleaned):
        raise FormulaValidationError(
            "Stoichiometric amounts must be greater than zero (found explicit '0' count)."
        )

    try:
        raw_comp = Composition(cleaned)
    except Exception as exc:
        raise FormulaValidationError(
            f"Could not parse '{cleaned}' as a valid chemical formula. Check element symbols and parentheses."
        ) from exc

    comp = raw_comp.element_composition
    if len(comp.elements) == 0 or comp.num_atoms <= 0 or not math.isfinite(comp.num_atoms):
        raise FormulaValidationError(f"Formula '{cleaned}' has an empty or non-positive composition.")

    el_amt = comp.get_el_amt_dict()
    total_atoms = sum(el_amt.values())
    if total_atoms <= 0 or not math.isfinite(total_atoms):
        raise FormulaValidationError("Total stoichiometric count must be positive and finite.")

    elements_info: list[dict[str, Any]] = []
    unsupported: list[str] = []

    for sym, amt in el_amt.items():
        if not math.isfinite(amt) or amt <= 0:
            raise FormulaValidationError(
                f"Element '{sym}' has invalid stoichiometric amount ({amt}). Amounts must be positive."
            )
        try:
            el = Element(sym)
        except Exception:
            unsupported.append(sym)
            continue

        if el.Z < 1 or el.Z > MAX_SUPPORTED_Z:
            unsupported.append(f"{el.symbol} (Z={el.Z})")
            continue

        elements_info.append(
            {
                "symbol": el.symbol,
                "name": el.long_name,
                "atomic_number": int(el.Z),
                "atomic_mass": round(float(el.atomic_mass), 4),
                "stoichiometry": round(float(amt), 4),
                "atomic_fraction": round(float(amt / total_atoms), 4),
            }
        )

    if unsupported:
        raise FormulaValidationError(
            "Unsupported chemical element(s): "
            + ", ".join(unsupported)
            + f". Magpie descriptors support elements H (Z=1) through Lr (Z={MAX_SUPPORTED_Z})."
        )

    elements_info.sort(key=lambda item: item["atomic_number"])

    return {
        "input_formula": cleaned,
        "reduced_formula": comp.reduced_formula,
        "alphabetical_formula": comp.alphabetical_formula,
        "composition": comp,
        "elements": elements_info,
        "num_elements": len(elements_info),
        "total_atoms_per_unit": round(float(total_atoms), 4),
    }


def extract_magpie_features(
    composition: Composition,
    expected_features: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, float | None]]:
    """Extract ordered Stoichiometry, Magpie, ValenceOrbital, and TMetalFraction descriptors.

    Returns:
        Tuple of (1-row feature DataFrame aligned to expected_features, summary dict).
    """
    row_dict: dict[str, float] = {}
    all_labels: list[str] = []
    for ft in get_composition_featurizers():
        ft_labels = list(ft.feature_labels())
        values = ft.featurize(composition)
        for label, val in zip(ft_labels, values):
            row_dict[label] = float(val) if val is not None else np.nan
        all_labels.extend(ft_labels)

    df = pd.DataFrame([row_dict], columns=all_labels).replace([np.inf, -np.inf], np.nan)
    if expected_features is not None:
        missing_cols = [c for c in expected_features if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Feature schema mismatch: missing expected descriptor(s) {missing_cols[:5]}."
            )
        df = df[expected_features]

    def _safe_get(col: str) -> float | None:
        val = row_dict.get(col)
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return None
        return round(float(val), 4)

    descriptor_summary = {
        "mean_atomic_number": _safe_get("MagpieData mean Number"),
        "mean_atomic_weight": _safe_get("MagpieData mean AtomicWeight"),
        "mean_electronegativity": _safe_get("MagpieData mean Electronegativity"),
        "mean_valence_electrons": _safe_get("MagpieData mean NValence"),
        "mean_covalent_radius": _safe_get("MagpieData mean CovalentRadius"),
        "mean_d_valence": _safe_get("MagpieData mean NdValence"),
        "missing_descriptor_count": int(df.isna().sum().sum()),
        "total_descriptor_count": int(df.shape[1]),
    }
    return df, descriptor_summary
