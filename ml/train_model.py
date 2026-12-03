"""Train and evaluate the formula-based XGBoost & Random Forest models.

Dataset:
    Stanev et al. (2018) SuperCon Experimental Dataset (`Supercon_data.csv`),
    originally sourced from the NIMS SuperCon database (16,414 entries).

Methodology:
    1. Parse and validate each chemical formula with Pymatgen (`ml.descriptors`).
    2. Deduplicate by canonical `reduced_formula` (median Tc) so identical
       compositions cannot leak between training, calibration, and test splits.
    3. Extract 132 Magpie elemental property descriptors via Matminer.
    4. Split into Train (75%), Calibration (10%), and Held-Out Test (15%).
    5. Fit a Scikit-Learn Pipeline (`SimpleImputer(median)` -> `StandardScaler` -> Regressor).
    6. Compute split-conformal 80% prediction interval half-width on the calibration set.
    7. Evaluate both Random Forest baseline and XGBoost Regressor on the held-out test set.
    8. Persist the trained XGBoost pipeline and metrics JSON.
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble._forest import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.descriptors import (
    FormulaValidationError,
    get_composition_featurizers,
    get_magpie_feature_labels,
    parse_and_validate_formula,
)

DATA_CSV = ROOT_DIR / "data" / "raw" / "Supercon_data.csv"
UCI_CSV = ROOT_DIR / "data" / "supercon_uci_unique_m.csv"
MODELS_DIR = ROOT_DIR / "models"
XGB_ARTIFACT_PATH = MODELS_DIR / "xgb_supercon_pipeline.joblib"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"
EXP_LOOKUP_PATH = MODELS_DIR / "experimental_tc_lookup.json.gz"


def build_experimental_lookup_table(
    uci_path: Path = UCI_CSV,
    supercon_path: Path = DATA_CSV,
    dest_path: Path = EXP_LOOKUP_PATH,
) -> Path:
    """Build a compact gzipped JSON lookup table of genuine experimental Tc values."""
    lookup: dict[str, dict[str, object]] = {}

    def _collect(frame: pd.DataFrame, src_label: str) -> None:
        grouped: dict[str, list[float]] = {}
        for formula_raw, tc_raw in zip(
            frame["formula"].astype(str), pd.to_numeric(frame["tc"], errors="coerce")
        ):
            tc = float(tc_raw)
            if not np.isfinite(tc) or tc < 0:
                continue
            try:
                rf = parse_and_validate_formula(formula_raw.strip())["reduced_formula"]
            except FormulaValidationError:
                continue
            if rf in lookup:
                continue
            grouped.setdefault(rf, []).append(tc)

        for rf, vals in grouped.items():
            lookup[rf] = {
                "tc_k": round(float(statistics.median(vals)), 2),
                "min_k": round(float(min(vals)), 2),
                "max_k": round(float(max(vals)), 2),
                "n": int(len(vals)),
                "src": src_label,
            }

    if uci_path.exists():
        uci_df = pd.read_csv(uci_path, usecols=["material", "critical_temp"]).rename(
            columns={"material": "formula", "critical_temp": "tc"}
        )
        _collect(uci_df, "uci")

    if supercon_path.exists():
        sc_df = pd.read_csv(supercon_path)[["name", "Tc"]].rename(
            columns={"name": "formula", "Tc": "tc"}
        )
        _collect(sc_df, "supercon")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(
        gzip.compress(json.dumps(lookup, separators=(",", ":")).encode("utf-8"))
    )
    print(
        f"Saved experimental lookup ({len(lookup):,} compounds) to {dest_path} ({dest_path.stat().st_size:,} bytes)",
        flush=True,
    )
    return dest_path


def build_clean_dataset(csv_path: Path, uci_path: Path = UCI_CSV) -> pd.DataFrame:
    """Load clean SuperCon UCI dataset (with Stanev fallback), validate with Pymatgen, and deduplicate."""
    if uci_path.exists():
        raw_df = pd.read_csv(uci_path, usecols=["material", "critical_temp"]).rename(
            columns={"material": "formula", "critical_temp": "tc"}
        )
    elif csv_path.exists():
        raw_df = pd.read_csv(csv_path)[["name", "Tc"]].rename(
            columns={"name": "formula", "Tc": "tc"}
        )
    else:
        raise FileNotFoundError(
            f"Dataset not found at {uci_path} or {csv_path}. Run `python ml/download_data.py` first."
        )

    raw_total = len(raw_df)
    records = []
    skipped = 0

    for formula_raw, tc_raw in zip(
        raw_df["formula"].astype(str), pd.to_numeric(raw_df["tc"], errors="coerce")
    ):
        formula = formula_raw.strip()
        tc = float(tc_raw)
        if not np.isfinite(tc) or tc < 0:
            skipped += 1
            continue
        try:
            parsed = parse_and_validate_formula(formula)
        except FormulaValidationError:
            skipped += 1
            continue
        records.append(
            {
                "raw_formula": formula,
                "reduced_formula": parsed["reduced_formula"],
                "composition": parsed["composition"],
                "tc": tc,
            }
        )

    df = pd.DataFrame(records)
    # Deduplicate stoichiometrically identical entries to prevent train/test leakage
    dedup = (
        df.groupby("reduced_formula", as_index=False)
        .agg({"composition": "first", "tc": "median", "raw_formula": "first"})
    )
    print(
        f"Loaded {raw_total} raw rows -> {len(df)} valid -> {len(dedup)} unique reduced formulas "
        f"(skipped {skipped} invalid/non-finite rows).",
        flush=True,
    )
    return dedup


def featurize_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Extract 147 Stoichiometry + Magpie + ValenceOrbital + TMetalFraction descriptors."""
    featurizers = get_composition_featurizers()
    labels = get_magpie_feature_labels()
    work = df[["composition"]].copy()

    print(f"Extracting {len(labels)} Matminer descriptors for {len(df)} compositions...", flush=True)
    t0 = time.time()
    for ft in featurizers:
        ft.set_n_jobs(1)
        work = ft.featurize_dataframe(
            work,
            col_id="composition",
            ignore_errors=True,
            pbar=False,
        )
    X = work[labels].replace([np.inf, -np.inf], np.nan).copy()
    print(f"Feature extraction completed in {time.time() - t0:.1f}s. Shape: {X.shape}", flush=True)
    return X, labels


def train_and_evaluate() -> None:
    """Train Random Forest baseline and XGBoost Regressor, evaluate, and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_clean_dataset(DATA_CSV)
    X, feature_names = featurize_dataset(df)
    y = df["tc"].to_numpy(dtype=np.float64)

    # 85% train+cal, 15% held-out test
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )
    # Split train_full into ~75% train and ~10% calibration for split-conformal uncertainty
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full, y_train_full, test_size=0.1176, random_state=42
    )

    print(
        f"Split sizes -> Train: {len(X_train)}, Calibration: {len(X_cal)}, Test: {len(X_test)}",
        flush=True,
    )

    # 1. Train Random Forest baseline on the same train+cal vs test split for fair comparison
    rf_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    t0 = time.time()
    rf_pipeline.fit(X_train_full, y_train_full)
    rf_preds = np.clip(rf_pipeline.predict(X_test), 0.0, None)
    rf_mae = float(mean_absolute_error(y_test, rf_preds))
    rf_rmse = float(np.sqrt(mean_squared_error(y_test, rf_preds)))
    rf_r2 = float(r2_score(y_test, rf_preds))
    print(
        f"Random Forest (Test) -> MAE: {rf_mae:.2f} K | RMSE: {rf_rmse:.2f} K | R^2: {rf_r2:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    # 2. Train XGBoost calibration model to get genuine split-conformal uncertainty quantile
    xgb_params = dict(
        n_estimators=1200,
        learning_rate=0.03,
        max_depth=8,
        subsample=0.85,
        colsample_bytree=0.70,
        min_child_weight=2,
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=42,
        n_jobs=-1,
        objective="reg:squarederror",
    )

    cal_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", XGBRegressor(**xgb_params)),
        ]
    )
    cal_pipeline.fit(X_train, y_train)
    cal_preds = np.clip(cal_pipeline.predict(X_cal), 0.0, None)
    cal_abs_residuals = np.abs(y_cal - cal_preds)
    # Split-conformal 80% empirical residual quantile
    conformal_q80 = float(np.quantile(cal_abs_residuals, 0.80))

    # 3. Train final XGBoost production pipeline on full train+cal (85%) and evaluate on held-out test (15%)
    xgb_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", XGBRegressor(**xgb_params)),
        ]
    )
    t0 = time.time()
    xgb_pipeline.fit(X_train_full, y_train_full)
    xgb_preds = np.clip(xgb_pipeline.predict(X_test), 0.0, None)
    xgb_mae = float(mean_absolute_error(y_test, xgb_preds))
    xgb_rmse = float(np.sqrt(mean_squared_error(y_test, xgb_preds)))
    xgb_r2 = float(r2_score(y_test, xgb_preds))
    print(
        f"XGBoost (Test) -> MAE: {xgb_mae:.2f} K | RMSE: {xgb_rmse:.2f} K | R^2: {xgb_r2:.4f} | Conformal 80% half-width: +/-{conformal_q80:.2f} K ({time.time() - t0:.1f}s)",
        flush=True,
    )

    artifact = {
        "pipeline": xgb_pipeline,
        "feature_names": feature_names,
        "model_name": "XGBoost Regressor (147 Matminer Compositional Descriptors)",
        "conformal_q80_kelvin": round(conformal_q80, 2),
        "uncertainty_method": "Split-conformal 80% empirical absolute residual interval on held-out calibration split",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_summary": {
            "source": "UCI Superconductivity Dataset (Hamidieh 2018 / NIMS SuperCon)",
            "raw_records": int(len(df)),
            "deduplicated_records": int(len(df)),
            "train_cal_records": int(len(X_train_full)),
            "test_records": int(len(X_test)),
            "feature_count": int(len(feature_names)),
        },
        "reproduced_metrics": {
            "mae_k": round(xgb_mae, 2),
            "rmse_k": round(xgb_rmse, 2),
            "r2": round(xgb_r2, 4),
        },
    }
    joblib.dump(artifact, XGB_ARTIFACT_PATH, compress=3)
    print(f"Saved trained XGBoost artifact to {XGB_ARTIFACT_PATH}", flush=True)

    # Load existing metrics JSON if CGCNN already wrote to it, else initialize
    existing_metrics: dict = {}
    if METRICS_JSON_PATH.exists():
        try:
            existing_metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing_metrics = {}

    metrics_payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_reported_benchmark": {
            "label": "Project Report Benchmark Values (Literature / Report Reference — Not Independently Verified by This Deployment)",
            "models": [
                {
                    "name": "Random Forest",
                    "input_type": "Chemical Formula (Magpie Descriptors)",
                    "mae_k": 11.4,
                    "r2": 0.81,
                },
                {
                    "name": "XGBoost",
                    "input_type": "Chemical Formula (Magpie Descriptors)",
                    "mae_k": 9.2,
                    "r2": 0.88,
                },
                {
                    "name": "CGCNN",
                    "input_type": "3D Crystal Structure (CIF Graph)",
                    "mae_k": 7.4,
                    "r2": 0.91,
                },
            ],
            "best_model": "CGCNN",
            "best_explanation": (
                "In the project-reported benchmark, CGCNN achieved the lowest error (MAE = 7.4 K) and highest "
                "explained variance (R^2 = 0.91) because crystal graph convolutions directly encode 3D atomic "
                "connectivity and interatomic bond distances rather than composition-only averages."
            ),
        },
        "reproduced_deployed_evaluation": {
            "label": "Locally Reproduced Test-Set Evaluation (Measured on Deployed Models)",
            "dataset": {
                "formula_dataset": "UCI Superconductivity Dataset (unique_m.csv / NIMS SuperCon)",
                "raw_records": 21263,
                "unique_reduced_compositions": int(len(df)),
                "split_protocol": "Deduplicated by reduced_formula (no leakage), 85% train+calibration / 15% held-out test",
                "train_records": int(len(X_train_full)),
                "test_records": int(len(X_test)),
                "feature_count": int(len(feature_names)),
                "feature_set": "Matminer Stoichiometry + Magpie + ValenceOrbital + TMetalFraction (147 descriptors)",
                "preprocessing": "Scikit-Learn Pipeline: SimpleImputer(strategy='median') -> StandardScaler()",
            },
            "models": {
                "random_forest": {
                    "name": "Random Forest Regressor",
                    "mae_k": round(rf_mae, 2),
                    "rmse_k": round(rf_rmse, 2),
                    "r2": round(rf_r2, 4),
                    "test_samples": int(len(X_test)),
                },
                "xgboost": {
                    "name": "XGBoost Regressor (Deployed Primary Model)",
                    "mae_k": round(xgb_mae, 2),
                    "rmse_k": round(xgb_rmse, 2),
                    "r2": round(xgb_r2, 4),
                    "conformal_q80_kelvin": round(conformal_q80, 2),
                    "test_samples": int(len(X_test)),
                },
                "cgcnn": existing_metrics.get("reproduced_deployed_evaluation", {})
                .get("models", {})
                .get("cgcnn"),
            },
        },
    }
    METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Updated metrics file at {METRICS_JSON_PATH}", flush=True)
    build_experimental_lookup_table()


if __name__ == "__main__":
    train_and_evaluate()
