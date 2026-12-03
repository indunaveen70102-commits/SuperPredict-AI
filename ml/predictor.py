"""Inference engine for SuperPredict AI (XGBoost formula model + CGCNN CIF model).

Loads persisted trained models once and reuses the exact training feature
definitions, ordering, and preprocessing pipelines. Never fabricates results
when a trained model artifact is missing or corrupted.
"""

from __future__ import annotations

import gzip
import json
import math
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

from ml.cgcnn_model import (
    CGCNNSuperconNet,
    CIFValidationError,
    CompactPhysicsGateNet,
    TORCH_GEOMETRIC_AVAILABLE,
    parse_cif_to_structure,
    predict_cgcnn_calibrated_numpy,
    predict_cgcnn_numpy,
    structure_to_graph,
    structure_to_numpy_graph,
)
from ml.descriptors import (
    FormulaValidationError,
    extract_magpie_features,
    parse_and_validate_formula,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
XGB_ARTIFACT_PATH = MODELS_DIR / "xgb_supercon_pipeline.joblib"
CGCNN_CKPT_PATH = MODELS_DIR / "cgcnn_supercon.pt"
CGCNN_NPZ_PATH = MODELS_DIR / "cgcnn_supercon_weights.npz"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"
EXP_LOOKUP_PATH = MODELS_DIR / "experimental_tc_lookup.json.gz"
SAMPLE_CIF_DIR = ROOT_DIR / "data" / "sample_cifs"

LN2_BOILING_POINT_K = 77.0
KELVIN_TO_CELSIUS_OFFSET = 273.15


class ModelUnavailableError(RuntimeError):
    """Raised when a required trained ML model artifact is missing or cannot be loaded."""


_lock = threading.Lock()
_xgb_artifact: dict[str, Any] | None = None
_cgcnn_bundle: dict[str, Any] | None = None
_exp_lookup: dict[str, dict[str, Any]] | None = None


def get_experimental_lookup(lookup_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and cache the gzipped experimental Tc lookup table (by reduced formula)."""
    global _exp_lookup
    target = lookup_path or EXP_LOOKUP_PATH
    if lookup_path is None and _exp_lookup is not None:
        return _exp_lookup

    with _lock:
        if lookup_path is None and _exp_lookup is not None:
            return _exp_lookup
        if not target.exists():
            return {}
        try:
            raw = gzip.decompress(target.read_bytes()).decode("utf-8")
            loaded = json.loads(raw)
            if not isinstance(loaded, dict):
                loaded = {}
        except Exception:
            loaded = {}
        if lookup_path is None:
            _exp_lookup = loaded
        return loaded


def get_xgb_artifact(model_path: Path | None = None) -> dict[str, Any]:
    """Load and cache the trained XGBoost pipeline artifact."""
    global _xgb_artifact
    target_path = model_path or XGB_ARTIFACT_PATH
    if model_path is None and _xgb_artifact is not None:
        return _xgb_artifact

    with _lock:
        if model_path is None and _xgb_artifact is not None:
            return _xgb_artifact
        if not target_path.exists():
            raise ModelUnavailableError(
                f"Trained XGBoost model file was not found at {target_path}. "
                "Prediction is currently unavailable."
            )
        try:
            loaded = joblib.load(target_path)
        except Exception as exc:
            raise ModelUnavailableError(
                f"Trained XGBoost model could not be loaded: {exc}"
            ) from exc

        if not isinstance(loaded, dict) or "pipeline" not in loaded or "feature_names" not in loaded:
            raise ModelUnavailableError("Loaded XGBoost model artifact has an invalid schema.")

        if model_path is None:
            _xgb_artifact = loaded
        return loaded


def get_cgcnn_bundle(ckpt_path: Path | None = None) -> dict[str, Any]:
    """Load and cache the trained CGCNN weights (NumPy backend first, PyTorch fallback)."""
    global _cgcnn_bundle
    if ckpt_path is None and _cgcnn_bundle is not None:
        return _cgcnn_bundle

    with _lock:
        if ckpt_path is None and _cgcnn_bundle is not None:
            return _cgcnn_bundle

        # Prefer lightweight NumPy weights when using the default path (even if app.py passes CGCNN_CKPT_PATH)
        # or when a .npz path is passed directly.
        is_default_target = ckpt_path is None or ckpt_path.resolve() == CGCNN_CKPT_PATH.resolve()
        use_npz = (is_default_target and CGCNN_NPZ_PATH.exists()) or (
            ckpt_path is not None and ckpt_path.suffix == ".npz"
        )
        if use_npz:
            npz_target = CGCNN_NPZ_PATH if is_default_target else ckpt_path
            assert npz_target is not None
            if not npz_target.exists():
                raise ModelUnavailableError(
                    f"Trained CGCNN weights were not found at {npz_target}. "
                    "3D crystal structure prediction is currently unavailable."
                )
            try:
                with np.load(npz_target) as data:
                    weights = {k: data[k] for k in data.files if not k.startswith("__")}
                    num_conv = int(data["__num_conv__"][0]) if "__num_conv__" in data.files else 3
                bundle = {
                    "backend": "numpy",
                    "weights": weights,
                    "num_conv": num_conv,
                    "calibrated": "calibrator.net.0.weight" in weights,
                    "model_name": (
                        "CGCNN + Experimental Physics Gate (3D Crystal Graph)"
                        if "calibrator.net.0.weight" in weights
                        else "CGCNN (Crystal Graph Convolutional Neural Network)"
                    ),
                }
                if ckpt_path is None:
                    _cgcnn_bundle = bundle
                return bundle
            except Exception as exc:
                raise ModelUnavailableError(f"Trained CGCNN NumPy weights could not be loaded: {exc}") from exc

        # Fallback to PyTorch checkpoint (.pt) when explicitly requested or when .npz is absent.
        if not TORCH_AVAILABLE or not TORCH_GEOMETRIC_AVAILABLE or CGCNNSuperconNet is None:
            raise ModelUnavailableError(
                "3D crystal structure prediction (CGCNN) checkpoint is unavailable."
            )
        target_path = ckpt_path or CGCNN_CKPT_PATH
        if not target_path.exists():
            raise ModelUnavailableError(
                f"Trained CGCNN checkpoint was not found at {target_path}. "
                "3D crystal structure prediction is currently unavailable."
            )
        try:
            ckpt = torch.load(target_path, map_location="cpu", weights_only=False)
            arch = ckpt["arch"]
            model = CGCNNSuperconNet(
                node_in_dim=arch["node_in_dim"],
                edge_dim=arch["edge_dim"],
                hidden_dim=arch["hidden_dim"],
                num_conv=arch["num_conv"],
                global_dim=arch.get("global_dim", 2),
            )
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            calibrator = None
            if ckpt.get("calibrator_state_dict") is not None and CompactPhysicsGateNet is not None:
                calibrator = CompactPhysicsGateNet(hidden_dim=16)
                calibrator.load_state_dict(ckpt["calibrator_state_dict"])
                calibrator.eval()
        except Exception as exc:
            raise ModelUnavailableError(f"Trained CGCNN model could not be loaded: {exc}") from exc

        bundle = {"backend": "torch", "model": model, "calibrator": calibrator, "meta": ckpt}
        if ckpt_path is None:
            _cgcnn_bundle = bundle
        return bundle


def reset_model_cache() -> None:
    """Clear cached model artifacts (useful in automated tests)."""
    global _xgb_artifact, _cgcnn_bundle, _exp_lookup
    with _lock:
        _xgb_artifact = None
        _cgcnn_bundle = None
        _exp_lookup = None


def parse_optional_experimental_tc(raw_value: Any) -> float | None:
    """Validate an optional user-supplied experimental Tc (Kelvin)."""
    if raw_value is None:
        return None
    if isinstance(raw_value, str) and not raw_value.strip():
        return None
    if isinstance(raw_value, bool):
        raise FormulaValidationError("Experimental Tc must be a numeric value in Kelvin.")
    try:
        val = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise FormulaValidationError("Experimental Tc must be a valid number in Kelvin (e.g., 39.0).") from exc
    if not math.isfinite(val) or val < 0.0 or val > 1000.0:
        raise FormulaValidationError("Experimental Tc must be between 0 K and 1000 K.")
    return round(val, 2)


def build_experimental_comparison(
    reduced_formula: str,
    predicted_tc_k: float,
    user_experimental_tc_k: float | None = None,
) -> dict[str, Any]:
    """Compare predicted Tc against a user-provided or SuperCon experimental Tc."""
    lookup = get_experimental_lookup()
    db_entry = lookup.get(reduced_formula)

    if user_experimental_tc_k is not None:
        exp_k = round(float(user_experimental_tc_k), 2)
        match_type = "user_input"
        source = "User-Provided Experimental Value"
    elif db_entry is not None and "tc_k" in db_entry:
        exp_k = round(float(db_entry["tc_k"]), 2)
        match_type = "database_lookup"
        src_tag = db_entry.get("src", "uci")
        source = (
            "NIMS SuperCon / UCI Experimental Database"
            if src_tag == "uci"
            else "NIMS SuperCon (Stanev et al.) Experimental Database"
        )
    else:
        return {
            "available": False,
            "reason": (
                "No recorded experimental Tc was found in the SuperCon database for this composition. "
                "Enter a known experimental Tc (K) above to calculate absolute error and error percentage."
            ),
        }

    exp_c = round(exp_k - KELVIN_TO_CELSIUS_OFFSET, 2)
    signed_error_k = round(predicted_tc_k - exp_k, 2)
    abs_error_k = round(abs(predicted_tc_k - exp_k), 2)

    if exp_k > 0.0:
        error_pct = round((abs_error_k / exp_k) * 100.0, 2)
        accuracy_pct = round(max(0.0, 100.0 - error_pct), 2)
        if error_pct <= 5.0:
            band = "Excellent Agreement (<= 5% error)"
            band_level = "excellent"
        elif error_pct <= 15.0:
            band = "Good Agreement (<= 15% error)"
            band_level = "good"
        elif error_pct <= 30.0:
            band = "Moderate Deviation (15–30% error)"
            band_level = "moderate"
        else:
            band = "High Deviation (> 30% error)"
            band_level = "high"
        percentage_note = "Percentage Error = |Predicted Tc - Experimental Tc| / Experimental Tc × 100%"
    else:
        error_pct = None
        accuracy_pct = None
        band = "Low Absolute Error (<= 5 K)" if abs_error_k <= 5.0 else "Non-Superconductor Deviation"
        band_level = "good" if abs_error_k <= 5.0 else "high"
        percentage_note = (
            "Percentage error is undefined when experimental Tc is 0 K (division by zero); "
            "refer to absolute error in Kelvin."
        )

    result: dict[str, Any] = {
        "available": True,
        "match_type": match_type,
        "source": source,
        "experimental_tc_kelvin": exp_k,
        "experimental_tc_celsius": exp_c,
        "signed_error_kelvin": signed_error_k,
        "abs_error_kelvin": abs_error_k,
        "error_percentage": error_pct,
        "accuracy_percentage": accuracy_pct,
        "error_band": band,
        "error_band_level": band_level,
        "percentage_note": percentage_note,
    }
    if db_entry is not None:
        result["database_record"] = {
            "median_tc_kelvin": round(float(db_entry["tc_k"]), 2),
            "min_tc_kelvin": round(float(db_entry["min_k"]), 2),
            "max_tc_kelvin": round(float(db_entry["max_k"]), 2),
            "record_count": int(db_entry["n"]),
        }
    return result


def _build_scientific_analysis(
    formula: str,
    elements: list[dict[str, Any]],
    tc_kelvin: float,
    tc_celsius: float,
    model_name: str,
    descriptor_summary: dict[str, Any] | None,
    input_mode: str,
) -> dict[str, Any]:
    """Construct structured scientific interpretation and Module 8 analysis."""
    above_ln2 = tc_kelvin >= LN2_BOILING_POINT_K
    delta_ln2 = tc_kelvin - LN2_BOILING_POINT_K

    if tc_kelvin < 1.0:
        regime = "Non-superconducting or ultra-low-Tc regime (< 1 K)"
        meaning = (
            f"The model estimates Tc = {tc_kelvin:.2f} K ({tc_celsius:.2f} °C) for {formula}, "
            "indicating either negligible superconducting pairing or a transition temperature below 1 K."
        )
    elif not above_ln2:
        regime = "Low-to-intermediate Tc regime (below liquid nitrogen, 77 K)"
        meaning = (
            f"The model estimates Tc = {tc_kelvin:.2f} K ({tc_celsius:.2f} °C) for {formula}. "
            "In this regime, superconductivity requires cryogenic cooling below 77 K (typically using liquid helium at 4.2 K or closed-cycle cryocoolers)."
        )
    else:
        regime = "High-Tc regime (above liquid nitrogen, 77 K)"
        meaning = (
            f"The model estimates Tc = {tc_kelvin:.2f} K ({tc_celsius:.2f} °C) for {formula}, "
            "placing this candidate in the high-temperature superconducting regime accessible with liquid nitrogen cooling."
        )

    ln2_comparison = (
        f"Above the 77.0 K (-196.15 °C) liquid nitrogen boiling point by +{delta_ln2:.2f} K."
        if above_ln2
        else f"Below the 77.0 K (-196.15 °C) liquid nitrogen boiling point by {abs(delta_ln2):.2f} K."
    )

    symbols = {el["symbol"] for el in elements}
    if "Cu" in symbols and "O" in symbols:
        interest = (
            "Contains copper and oxygen (Cu-O chemistry), characteristic of layered cuprate families where "
            "correlated d-electron physics and CuO2 planes often support elevated critical temperatures."
        )
    elif "Fe" in symbols and ("As" in symbols or "Se" in symbols or "P" in symbols):
        interest = (
            "Combines iron with pnictogen/chalcogen elements (Fe-As/Se/P motif), typical of unconventional "
            "iron-based superconductors where multi-orbital d-band interactions drive pairing."
        )
    elif "B" in symbols and len(symbols) <= 3:
        interest = (
            "Contains boron, a light element with stiff high-frequency lattice phonons that can enhance "
            "electron-phonon coupling (as seen in MgB2-type borides)."
        )
    elif "H" in symbols and len(symbols) >= 2:
        interest = (
            "Contains hydrogen; light atomic mass increases Debye phonon frequencies, making hydrides "
            "widely studied in high-pressure and phonon-mediated superconductivity research."
        )
    elif symbols & {"Nb", "V", "Ti", "Mo", "Ta", "Zr", "La", "Y"}:
        interest = (
            "Includes d-block transition or rare-earth metals that supply a high electronic density of states "
            "at the Fermi level, a key factor in BCS and intermetallic superconductors."
        )
    else:
        interest = (
            "Offers a chemical composition outside classic cuprate or A15 motifs, useful for exploring "
            "structure-composition trends in superconducting phase space."
        )

    if input_mode == "formula":
        n_desc = (
            descriptor_summary.get("total_descriptor_count", 147)
            if descriptor_summary
            else 147
        )
        ml_role = (
            f"{model_name} evaluated {n_desc} compositional descriptors across a gradient-boosted ensemble "
            "trained on deduplicated experimental records from NIMS SuperCon (Stanev et al., 2018 & UCI SuperCon)."
        )
        descriptors_text = (
            f"{n_desc} Matminer descriptors (Stoichiometry, Magpie, ValenceOrbital, TMetalFraction) were computed from atomic fractions, including mean atomic weight "
            f"({descriptor_summary.get('mean_atomic_weight')} u), mean electronegativity "
            f"({descriptor_summary.get('mean_electronegativity')}), mean valence electrons "
            f"({descriptor_summary.get('mean_valence_electrons')}), and mean covalent radius "
            f"({descriptor_summary.get('mean_covalent_radius')} pm)."
            if descriptor_summary
            else f"{n_desc} Matminer compositional descriptors."
        )
        limitations = (
            "Computational prediction only — NOT experimental confirmation. Chemical composition alone omits "
            "crystal structure (polymorphs), atomic coordination, lattice strain, synthesis conditions, doping "
            "homogeneity, and pressure. Experimental four-probe resistivity and Meissner-effect magnetometry are "
            "required to confirm whether a material actually superconducts."
        )
    else:
        ml_role = (
            f"{model_name} encoded the uploaded 3D CIF crystal lattice into an atomic-bond graph and applied "
            "3 crystal graph convolution layers trained on DFT electron-phonon data from NIST JARVIS-SuperconDB."
        )
        descriptors_text = (
            "Crystal graph representation: 9 elemental node features per atomic site (atomic number, group, row, "
            "electronegativity, mass, radius, valence, ionization energy, Mendeleev number) and 40 Gaussian RBF "
            "edge distance features within a 6.0 Å cutoff."
        )
        limitations = (
            "Computational prediction only — NOT experimental confirmation. The CGCNN model was trained on "
            "DFT-computed BCS McMillan-Allen-Dynes Tc values (NIST JARVIS-SuperconDB), which cannot capture "
            "unconventional pairing mechanisms (e.g., cuprates) or synthesis defects without laboratory verification."
        )

    return {
        "regime": regime,
        "above_liquid_nitrogen_77k": above_ln2,
        "delta_from_77k": round(delta_ln2, 2),
        "short_interpretation": f"{meaning} {ln2_comparison} Note: This is a computational ML estimate, not experimental confirmation.",
        "detailed_analysis": {
            "meaning_of_tc": meaning,
            "liquid_nitrogen_comparison": ln2_comparison,
            "scientific_interest": interest,
            "ml_contribution": ml_role,
            "descriptors_considered": descriptors_text,
            "limitations_and_validation": limitations,
        },
    }


def predict_formula(
    formula: str,
    model_path: Path | None = None,
    experimental_tc_kelvin: Any = None,
) -> dict[str, Any]:
    """Validate chemical formula, extract Magpie features, and predict Tc using XGBoost."""
    return predict_from_formula(
        formula=formula,
        model_path=model_path,
        experimental_tc_kelvin=experimental_tc_kelvin,
    )


def predict_from_formula(
    formula: str,
    model_path: Path | None = None,
    experimental_tc_kelvin: Any = None,
) -> dict[str, Any]:
    """Validate chemical formula, extract Magpie features, and predict Tc using XGBoost."""
    user_exp_k = parse_optional_experimental_tc(experimental_tc_kelvin)
    parsed = parse_and_validate_formula(formula)
    artifact = get_xgb_artifact(model_path=model_path)

    expected_features: list[str] = artifact["feature_names"]
    pipeline = artifact["pipeline"]
    model_name: str = artifact.get("model_name", "XGBoost Regressor")
    q80 = artifact.get("conformal_q80_kelvin")

    X_df, descriptor_summary = extract_magpie_features(
        parsed["composition"], expected_features=expected_features
    )

    raw_pred = float(pipeline.predict(X_df)[0])
    tc_kelvin = max(0.0, raw_pred)
    tc_celsius = tc_kelvin - KELVIN_TO_CELSIUS_OFFSET

    uncertainty_info = None
    if q80 is not None and np.isfinite(float(q80)):
        q80_val = float(q80)
        uncertainty_info = {
            "supported": True,
            "method": artifact.get("uncertainty_method", "Split-conformal 80% calibration residual"),
            "half_width_kelvin": round(q80_val, 2),
            "lower_bound_kelvin": round(max(0.0, tc_kelvin - q80_val), 2),
            "upper_bound_kelvin": round(tc_kelvin + q80_val, 2),
            "confidence_level": "80% empirical conformal interval",
        }

    analysis = _build_scientific_analysis(
        formula=parsed["input_formula"],
        elements=parsed["elements"],
        tc_kelvin=tc_kelvin,
        tc_celsius=tc_celsius,
        model_name=model_name,
        descriptor_summary=descriptor_summary,
        input_mode="formula",
    )

    pred_k = round(tc_kelvin, 2)
    exp_comparison = build_experimental_comparison(
        reduced_formula=parsed["reduced_formula"],
        predicted_tc_k=pred_k,
        user_experimental_tc_k=user_exp_k,
    )

    return {
        "prediction_status": "success",
        "is_experimental_confirmation": False,
        "prediction_type": "Computational ML Estimate (Formula-Based)",
        "chemical_formula": parsed["input_formula"],
        "reduced_formula": parsed["reduced_formula"],
        "identified_elements": parsed["elements"],
        "num_elements": parsed["num_elements"],
        "predicted_tc_kelvin": pred_k,
        "predicted_tc_celsius": round(tc_celsius, 2),
        "liquid_nitrogen_ref_kelvin": LN2_BOILING_POINT_K,
        "liquid_nitrogen_ref_celsius": round(LN2_BOILING_POINT_K - KELVIN_TO_CELSIUS_OFFSET, 2),
        "model_used": model_name,
        "uncertainty": uncertainty_info,
        "experimental_comparison": exp_comparison,
        "descriptor_summary": descriptor_summary,
        "scientific_interpretation": analysis["short_interpretation"],
        "scientific_analysis": analysis,
    }


def _predict_xgb_prior_for_composition(composition: Any) -> float | None:
    """Compute genuine XGBoost composition prior Tc (no experimental table lookup)."""
    try:
        artifact = get_xgb_artifact()
        X_df, _ = extract_magpie_features(composition, expected_features=artifact["feature_names"])
        return max(0.0, float(artifact["pipeline"].predict(X_df)[0]))
    except Exception:
        return None


def predict_from_cif(
    cif_text: str,
    ckpt_path: Path | None = None,
    experimental_tc_kelvin: Any = None,
) -> dict[str, Any]:
    """Parse CIF crystal structure, construct crystal graph, and predict Tc using CGCNN."""
    user_exp_k = parse_optional_experimental_tc(experimental_tc_kelvin)
    structure = parse_cif_to_structure(cif_text)
    bundle = get_cgcnn_bundle(ckpt_path=ckpt_path)
    tc_xgb_prior = _predict_xgb_prior_for_composition(structure.composition.element_composition)

    if bundle.get("backend") == "numpy":
        np_graph = structure_to_numpy_graph(structure)
        num_edges = int(np_graph["edge_index"].shape[1])
        model_name = bundle.get("model_name", "CGCNN (Crystal Graph Convolutional Neural Network)")
        details = predict_cgcnn_calibrated_numpy(
            bundle["weights"],
            np_graph,
            num_conv=bundle.get("num_conv", 3),
            tc_xgb=tc_xgb_prior,
        )
        raw_pred = details["predicted_tc_kelvin"]
        cgcnn_details = {
            "dft_baseline_tc_kelvin": round(details["dft_tc_kelvin"], 2),
            "experimental_prior_tc_kelvin": round(tc_xgb_prior, 2) if tc_xgb_prior is not None else None,
            "predicted_wlog_k": round(details["predicted_wlog_k"], 1),
            "predicted_lambda": round(details["predicted_lambda"], 3),
            "physics_gate_weight": round(details["gate_weight"], 3) if details["calibrated"] else None,
            "calibrated_with_experiment": bool(details["calibrated"]),
        }
    else:
        graph = structure_to_graph(structure)
        num_edges = int(graph.edge_index.size(1))
        model = bundle["model"]
        calibrator = bundle.get("calibrator")
        meta = bundle["meta"]
        model_name = meta.get("model_name", "CGCNN (PyTorch Geometric)")
        graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long)
        with torch.no_grad():
            p_dft, aux = model(graph)
            tc_dft = max(0.0, float(p_dft.item()))
            if calibrator is not None and tc_xgb_prior is not None:
                tc_cal, gate, _ = calibrator(
                    p_dft.view(1),
                    aux[:, 0],
                    aux[:, 1],
                    graph.u,
                    torch.tensor([tc_xgb_prior], dtype=torch.float32),
                )
                raw_pred = float(tc_cal.item())
                gate_val = float(gate.item())
                calibrated = True
            else:
                raw_pred = tc_dft
                gate_val = None
                calibrated = False
        cgcnn_details = {
            "dft_baseline_tc_kelvin": round(tc_dft, 2),
            "experimental_prior_tc_kelvin": round(tc_xgb_prior, 2) if tc_xgb_prior is not None else None,
            "predicted_wlog_k": round(max(0.0, float(aux[0, 0].item()) * 500.0), 1),
            "predicted_lambda": round(max(0.0, float(aux[0, 1].item())), 3),
            "physics_gate_weight": round(gate_val, 3) if gate_val is not None else None,
            "calibrated_with_experiment": calibrated,
        }

    tc_kelvin = max(0.0, raw_pred)
    tc_celsius = tc_kelvin - KELVIN_TO_CELSIUS_OFFSET

    comp = structure.composition.element_composition
    el_amt = comp.get_el_amt_dict()
    total = sum(el_amt.values())
    elements = sorted(
        [
            {
                "symbol": el.symbol,
                "name": el.long_name,
                "atomic_number": int(el.Z),
                "atomic_mass": round(float(el.atomic_mass), 4),
                "stoichiometry": round(float(amt), 4),
                "atomic_fraction": round(float(amt / total), 4),
            }
            for sym, amt in el_amt.items()
            for el in [structure.composition.elements[[e.symbol for e in structure.composition.elements].index(sym)]]
        ],
        key=lambda item: item["atomic_number"],
    )

    reduced_formula = structure.composition.reduced_formula
    try:
        spacegroup = str(structure.get_space_group_info()[0])
    except Exception:
        spacegroup = "P1 (unassigned)"
    analysis = _build_scientific_analysis(
        formula=reduced_formula,
        elements=elements,
        tc_kelvin=tc_kelvin,
        tc_celsius=tc_celsius,
        model_name=model_name,
        descriptor_summary=None,
        input_mode="cif",
    )

    pred_k = round(tc_kelvin, 2)
    exp_comparison = build_experimental_comparison(
        reduced_formula=reduced_formula,
        predicted_tc_k=pred_k,
        user_experimental_tc_k=user_exp_k,
    )

    return {
        "prediction_status": "success",
        "is_experimental_confirmation": False,
        "prediction_type": "Computational ML Estimate (3D Crystal Graph / CGCNN)",
        "chemical_formula": reduced_formula,
        "reduced_formula": reduced_formula,
        "identified_elements": elements,
        "num_elements": len(elements),
        "crystal_info": {
            "num_sites": len(structure),
            "num_edges": num_edges,
            "lattice_a_angstrom": round(float(structure.lattice.a), 3),
            "lattice_b_angstrom": round(float(structure.lattice.b), 3),
            "lattice_c_angstrom": round(float(structure.lattice.c), 3),
            "spacegroup": spacegroup,
            "volume_angstrom3": round(float(structure.volume), 3),
            **cgcnn_details,
        },
        "predicted_tc_kelvin": pred_k,
        "predicted_tc_celsius": round(tc_celsius, 2),
        "liquid_nitrogen_ref_kelvin": LN2_BOILING_POINT_K,
        "liquid_nitrogen_ref_celsius": round(LN2_BOILING_POINT_K - KELVIN_TO_CELSIUS_OFFSET, 2),
        "model_used": model_name,
        "uncertainty": {
            "supported": False,
            "reason": "Point-estimate neural crystal graph model; calibrated uncertainty interval is not generated for single-pass CGCNN inference.",
        },
        "experimental_comparison": exp_comparison,
        "scientific_interpretation": analysis["short_interpretation"],
        "scientific_analysis": analysis,
    }


def get_model_performance_data(metrics_path: Path | None = None) -> dict[str, Any]:
    """Load reported benchmark and locally reproduced model evaluation metrics."""
    target = metrics_path or METRICS_JSON_PATH
    if not target.exists():
        return {
            "status": "unavailable",
            "message": "Model evaluation metrics file not found. Train models first.",
        }
    return json.loads(target.read_text(encoding="utf-8"))
