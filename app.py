"""Flask web application and scientific API for SUPERPREDICT AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS

from ml.cgcnn_model import CIFValidationError
from ml.descriptors import FormulaValidationError
from ml.predictor import (
    CGCNN_CKPT_PATH,
    METRICS_JSON_PATH,
    SAMPLE_CIF_DIR,
    XGB_ARTIFACT_PATH,
    ModelUnavailableError,
    get_cgcnn_bundle,
    get_model_performance_data,
    get_xgb_artifact,
    predict_from_cif,
    predict_from_formula,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("superpredict_ai")


def create_app(config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the SuperPredict AI Flask application."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    CORS(app)

    if config:
        app.config.update(config)

    app.config.setdefault("MAX_CONTENT_LENGTH", 2 * 1024 * 1024)
    app.config.setdefault("XGB_MODEL_PATH", XGB_ARTIFACT_PATH)
    app.config.setdefault("CGCNN_CKPT_PATH", CGCNN_CKPT_PATH)
    app.config.setdefault("METRICS_JSON_PATH", METRICS_JSON_PATH)

    @app.route("/", methods=["GET"])
    def index() -> str:
        return render_template("index.html")

    @app.route("/health", methods=["GET"])
    def health() -> tuple[Response, int]:
        xgb_ready = False
        cgcnn_ready = False
        try:
            get_xgb_artifact(Path(app.config["XGB_MODEL_PATH"]))
            xgb_ready = True
        except ModelUnavailableError:
            pass
        try:
            get_cgcnn_bundle(Path(app.config["CGCNN_CKPT_PATH"]))
            cgcnn_ready = True
        except ModelUnavailableError:
            pass

        return (
            jsonify(
                {
                    "status": "ok",
                    "service": "SuperPredict AI",
                    "models": {
                        "xgboost_formula": "ready" if xgb_ready else "unavailable",
                        "cgcnn_cif": "ready" if cgcnn_ready else "unavailable",
                    },
                }
            ),
            200,
        )

    @app.route("/predict", methods=["POST"])
    def predict() -> tuple[Response, int]:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify(
                    {
                        "prediction_status": "error",
                        "error": "Request body must be valid JSON containing a 'formula' field.",
                    }
                ),
                400,
            )

        formula = payload.get("formula", "")
        experimental_tc_kelvin = payload.get("experimental_tc_kelvin")
        model_path = Path(app.config["XGB_MODEL_PATH"])

        try:
            result = predict_from_formula(
                formula,
                model_path=model_path,
                experimental_tc_kelvin=experimental_tc_kelvin,
            )
            return jsonify(result), 200
        except FormulaValidationError as exc:
            return (
                jsonify(
                    {
                        "prediction_status": "invalid_input",
                        "error": str(exc),
                    }
                ),
                400,
            )
        except ModelUnavailableError as exc:
            logger.warning("XGBoost prediction unavailable: %s", exc)
            return (
                jsonify(
                    {
                        "prediction_status": "unavailable",
                        "error": (
                            "Prediction is currently unavailable because the trained XGBoost "
                            "model or required chemical descriptors could not be loaded."
                        ),
                    }
                ),
                503,
            )
        except Exception as exc:
            logger.exception("Unexpected error during /predict: %s", exc)
            return (
                jsonify(
                    {
                        "prediction_status": "error",
                        "error": "An unexpected error occurred while processing the chemical formula.",
                    }
                ),
                500,
            )

    @app.route("/predict-cif", methods=["POST"])
    def predict_cif() -> tuple[Response, int]:
        cif_text = ""
        experimental_tc_kelvin = None
        if "file" in request.files:
            uploaded = request.files["file"]
            experimental_tc_kelvin = request.form.get("experimental_tc_kelvin")
            try:
                cif_text = uploaded.read().decode("utf-8", errors="replace")
            except Exception:
                return (
                    jsonify(
                        {
                            "prediction_status": "invalid_input",
                            "error": "Could not read uploaded CIF file as UTF-8 text.",
                        }
                    ),
                    400,
                )
        else:
            payload = request.get_json(silent=True)
            if isinstance(payload, dict):
                experimental_tc_kelvin = payload.get("experimental_tc_kelvin")
                sample_name = payload.get("sample_name")
                if sample_name:
                    safe_name = Path(str(sample_name)).name
                    if not safe_name.endswith(".cif"):
                        safe_name += ".cif"
                    sample_path = SAMPLE_CIF_DIR / safe_name
                    if not sample_path.exists():
                        return (
                            jsonify(
                                {
                                    "prediction_status": "invalid_input",
                                    "error": f"Sample CIF '{safe_name}' was not found.",
                                }
                            ),
                            400,
                        )
                    cif_text = sample_path.read_text(encoding="utf-8")
                else:
                    cif_text = str(payload.get("cif_content", ""))

        ckpt_path = Path(app.config["CGCNN_CKPT_PATH"])
        try:
            result = predict_from_cif(
                cif_text,
                ckpt_path=ckpt_path,
                experimental_tc_kelvin=experimental_tc_kelvin,
            )
            return jsonify(result), 200
        except (CIFValidationError, FormulaValidationError) as exc:
            return (
                jsonify(
                    {
                        "prediction_status": "invalid_input",
                        "error": str(exc),
                    }
                ),
                400,
            )
        except ModelUnavailableError as exc:
            logger.warning("CGCNN prediction unavailable: %s", exc)
            return (
                jsonify(
                    {
                        "prediction_status": "unavailable",
                        "error": (
                            "3D crystal structure prediction is currently unavailable because the "
                            "trained CGCNN checkpoint could not be loaded."
                        ),
                    }
                ),
                503,
            )
        except Exception as exc:
            logger.exception("Unexpected error during /predict-cif: %s", exc)
            return (
                jsonify(
                    {
                        "prediction_status": "error",
                        "error": "An unexpected error occurred while processing the CIF crystal structure.",
                    }
                ),
                500,
            )

    @app.route("/sample-cifs", methods=["GET"])
    def list_sample_cifs() -> tuple[Response, int]:
        if not SAMPLE_CIF_DIR.exists():
            return jsonify({"samples": []}), 200
        samples = sorted(p.stem for p in SAMPLE_CIF_DIR.glob("*.cif"))
        return jsonify({"samples": samples}), 200

    @app.route("/sample-cifs/<name>", methods=["GET"])
    def get_sample_cif(name: str) -> tuple[Response, int]:
        safe_name = Path(name).name
        if not safe_name.endswith(".cif"):
            safe_name += ".cif"
        target = SAMPLE_CIF_DIR / safe_name
        if not target.exists():
            return jsonify({"error": f"Sample CIF '{safe_name}' not found."}), 404
        return jsonify({"name": target.stem, "cif_content": target.read_text(encoding="utf-8")}), 200

    @app.route("/model-performance", methods=["GET"])
    def model_performance() -> tuple[Response, int]:
        metrics_path = Path(app.config["METRICS_JSON_PATH"])
        data = get_model_performance_data(metrics_path=metrics_path)
        if data.get("status") == "unavailable":
            return jsonify(data), 503
        return jsonify(data), 200

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
