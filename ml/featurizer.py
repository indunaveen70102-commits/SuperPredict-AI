"""Chemical formula parsing and Magpie/Stoichiometry featurization for SuperPredict AI.

Uses the exact same Pymatgen + Matminer feature definitions and ordering for both
model training and online inference.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from matminer.featurizers.composition import ElementProperty, Stoichiometry
from pymatgen.core import Composition

# Singleton featurizers so presets are initialized once.
_MAGPIE_FEATURIZER: ElementProperty | None = None
_STOICH_FEATURIZER: Stoichiometry | None = None

_FORMULA_CHAR_PATTERN = re.compile(r"^[A-Za-z0-9().+\-\s]+$")


class FormulaValidationError(ValueError):
    """Raised when a chemical formula cannot be parsed or contains invalid species."""


@dataclass(frozen=True)
class ParsedComposition:
    """Validated composition metadata extracted via Pymatgen."""

    input_formula: str
    normalized_formula: str
    reduced_formula: str
    num_elements: int
    total_atoms: float
    elements: list[dict[str, Any]]
    composition: Composition


def get_featurizers() -> tuple[ElementProperty, Stoichiometry]:
    """Return cached Matminer Magpie and Stoichiometry featurizers."""
    global _MAGPIE_FEATURIZER, _STOICH_FEATURIZER
    if _MAGPIE_FEATURIZER is None:
        _MAGPIE_FEATURIZER = ElementProperty.from_preset("magpie", impute_nan=False)
    if _STOICH_FEATURIZER is None:
        _STOICH_FEATURIZER = Stoichiometry()
    return _MAGPIE_FEATURIZER, _STOICH_FEATURIZER


def get_feature_names() -> list[str]:
    """Return the exact ordered feature list used in training and inference."""
    magpie, stoich = get_featurizers()
    return list(stoich.feature_labels()) + list(magpie.feature_labels())


def parse_chemical_formula(formula: str) -> ParsedComposition:
    """Validate and parse a chemical formula string using Pymatgen."""
    if not isinstance(formula, str):
        raise FormulaValidationError("Chemical formula must be provided as text.")

    cleaned = formula.strip()
    if not cleaned:
        raise FormulaValidationError("Please enter a chemical formula before predicting.")

    if len(cleaned) > 120:
        raise FormulaValidationError("Chemical formula is too long (maximum 120 characters).")

    if not _FORMULA_CHAR_PATTERN.match(cleaned):
        raise FormulaValidationError(
            "Chemical formula contains invalid characters. Use standard element symbols and numbers (e.g., YBa2Cu3O7)."
        )

    # Reject pure numbers or punctuation-only strings
    if not any(ch.isalpha() for ch in cleaned):
        raise FormulaValidationError("Chemical formula must contain at least one valid chemical element.")

    try:
        comp = Composition(cleaned)
    except Exception as exc:
        raise FormulaValidationError(
            f"Could not parse '{cleaned}' as a valid chemical formula. Check element symbols and parentheses."
        ) from exc

    if len(comp.elements) == 0 or comp.num_atoms <= 0:
        raise FormulaValidationError("Chemical formula must contain positive elemental stoichiometry.")

    # Reject dummy/unknown species or invalid atomic numbers
    elements_list: list[dict[str, Any]] = []
    fractional = comp.fractional_composition
    for el in sorted(comp.elements, key=lambda e: e.Z):
        symbol = getattr(el, "symbol", None)
        atomic_num = getattr(el, "Z", None)
        if not symbol or not isinstance(atomic_num, int) or atomic_num < 1 or atomic_num > 118:
            raise FormulaValidationError(f"Unsupported or unknown chemical species in '{cleaned}'.")
        amt = float(comp[el])
        if not math.isfinite(amt) or amt <= 0:
            raise FormulaValidationError(f"Invalid stoichiometric amount for element {symbol}.")
        elements_list.append(
            {
                "symbol": symbol,
                "name": el.long_name,
                "atomic_number": atomic_num,
                "amount": round(amt, 6),
                "atomic_fraction": round(float(fractional[el]), 6),
            }
        )

    return ParsedComposition(
        input_formula=cleaned,
        normalized_formula=comp.alphabetical_formula,
        reduced_formula=comp.reduced_formula,
        num_elements=len(elements_list),
        total_atoms=round(float(comp.num_atoms), 6),
        elements=elements_list,
        composition=comp,
    )


def extract_features_for_composition(
    comp: Composition,
    expected_features: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Extract ordered Stoichiometry + Magpie descriptors for a single Pymatgen Composition.

    Returns (feature_dataframe, missing_feature_names).
    Raises FormulaValidationError if elemental descriptors are completely unavailable
    (e.g., unsupported superheavy or synthetic elements lacking Magpie reference data).
    """
    magpie, stoich = get_featurizers()
    stoich_labels = list(stoich.feature_labels())
    magpie_labels = list(magpie.feature_labels())

    try:
        stoich_vals = stoich.featurize(comp)
        magpie_vals = magpie.featurize(comp)
    except Exception as exc:
        raise FormulaValidationError(
            "Chemical descriptors could not be computed for one or more elements in this formula."
        ) from exc

    row_dict: dict[str, float] = {}
    for label, val in zip(stoich_labels, stoich_vals):
        row_dict[label] = float(val) if val is not None else np.nan
    for label, val in zip(magpie_labels, magpie_vals):
        row_dict[label] = float(val) if val is not None else np.nan

    feature_order = expected_features if expected_features is not None else (stoich_labels + magpie_labels)
    ordered_row = {col: row_dict.get(col, np.nan) for col in feature_order}
    df = pd.DataFrame([ordered_row], columns=feature_order)
    df = df.replace([np.inf, -np.inf], np.nan)

    missing_cols = [col for col in feature_order if pd.isna(df.at[0, col])]
    # If all Magpie descriptors are NaN, the element set is unsupported by Magpie.
    magpie_present = sum(1 for col in magpie_labels if col in df.columns and not pd.isna(df.at[0, col]))
    if magpie_present == 0:
        raise FormulaValidationError(
            "Unsupported chemical element(s): Magpie elemental reference properties are unavailable for this composition."
        )

    return df, missing_cols


def featurize_dataframe(
    df: pd.DataFrame,
    composition_col: str = "composition",
) -> pd.DataFrame:
    """Batch-featurize a DataFrame containing a Pymatgen `composition` column for model training."""
    magpie, stoich = get_featurizers()
    stoich.set_n_jobs(1)
    magpie.set_n_jobs(1)
    work = stoich.featurize_dataframe(df.copy(), composition_col, ignore_errors=True, pbar=False)
    work = magpie.featurize_dataframe(work, composition_col, ignore_errors=True, pbar=False)
    feature_cols = get_feature_names()
    work[feature_cols] = work[feature_cols].replace([np.inf, -np.inf], np.nan)
    return work
