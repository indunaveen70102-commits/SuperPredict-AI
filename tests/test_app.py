"""Comprehensive automated test suite for SUPERPREDICT AI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import create_app
from ml.descriptors import extract_magpie_features, parse_and_validate_formula
from ml.predictor import (
    CGCNN_CKPT_PATH,
    METRICS_JSON_PATH,
    SAMPLE_CIF_DIR,
    XGB_ARTIFACT_PATH,
    get_xgb_artifact,
    reset_model_cache,
)


@pytest.fixture()
def client():
    reset_model_cache()
    app = create_app({"TESTING": True})
    with app.test_client() as c:
        yield c


def test_homepage_opens_directly_without_auth(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "SUPERPREDICT AI" in html
    assert "Predict. Analyse. Discover." in html
    assert "Start Prediction" in html
    assert "FINAL SCIENTIFIC CONCLUSION" in html
    assert 'type="password"' not in html.lower()
    assert "sign up" not in html.lower()
    assert "No Login Required" in html


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["models"]["xgboost_formula"] == "ready"
    assert data["models"]["cgcnn_cif"] == "ready"


@pytest.mark.parametrize("formula", ["MgB2", "YBa2Cu3O7", "Nb3Sn", "La1.85Sr0.15CuO4"])
def test_valid_chemical_formulas_and_kelvin_celsius_conversion(client, formula):
    resp = client.post("/predict", json={"formula": formula})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["prediction_status"] == "success"
    assert data["is_experimental_confirmation"] is False
    assert data["chemical_formula"] == formula
    assert len(data["identified_elements"]) >= 2

    tc_k = data["predicted_tc_kelvin"]
    tc_c = data["predicted_tc_celsius"]
    assert tc_k >= 0.0
    assert abs((tc_k - 273.15) - tc_c) <= 0.02
    assert data["liquid_nitrogen_ref_kelvin"] == 77.0
    assert data["uncertainty"]["supported"] is True
    assert "scientific_analysis" in data


def test_prediction_matches_saved_xgboost_pipeline(client):
    formula = "YBa2Cu3O7"
    resp = client.post("/predict", json={"formula": formula})
    assert resp.status_code == 200
    api_tc = resp.get_json()["predicted_tc_kelvin"]

    artifact = get_xgb_artifact(XGB_ARTIFACT_PATH)
    parsed = parse_and_validate_formula(formula)
    X_df, _ = extract_magpie_features(parsed["composition"], expected_features=artifact["feature_names"])
    direct_tc = round(max(0.0, float(artifact["pipeline"].predict(X_df)[0])), 2)
    assert api_tc == direct_tc


def test_consecutive_predictions(client):
    results = []
    for formula in ["MgB2", "YBa2Cu3O7", "Nb3Sn"]:
        resp = client.post("/predict", json={"formula": formula})
        assert resp.status_code == 200
        results.append(resp.get_json()["predicted_tc_kelvin"])
    assert len(set(results)) == 3


@pytest.mark.parametrize("bad_input", ["", "   ", "12345", "@@@###", "Mg(B2", "Fe0O3"])
def test_invalid_or_empty_formulas_rejected(client, bad_input):
    resp = client.post("/predict", json={"formula": bad_input})
    assert resp.status_code == 400
    data = resp.get_json()
    assert data["prediction_status"] == "invalid_input"
    assert "error" in data and len(data["error"]) > 5


@pytest.mark.parametrize("unsupported_formula", ["OgO2", "Fl", "X2O3"])
def test_unsupported_elements_rejected(client, unsupported_formula):
    resp = client.post("/predict", json={"formula": unsupported_formula})
    assert resp.status_code == 400
    data = resp.get_json()
    assert data["prediction_status"] == "invalid_input"


def test_missing_model_file_returns_unavailable(tmp_path):
    reset_model_cache()
    missing_model = tmp_path / "does_not_exist.joblib"
    app = create_app({"TESTING": True, "XGB_MODEL_PATH": str(missing_model)})
    with app.test_client() as c:
        resp = c.post("/predict", json={"formula": "MgB2"})
        assert resp.status_code == 503
        data = resp.get_json()
        assert data["prediction_status"] == "unavailable"
        assert "predicted_tc_kelvin" not in data


def test_missing_descriptors_or_corrupt_schema_handled(tmp_path):
    import joblib

    reset_model_cache()
    bad_artifact = tmp_path / "bad_schema.joblib"
    joblib.dump({"pipeline": None, "feature_names": ["nonexistent_descriptor"]}, bad_artifact)
    app = create_app({"TESTING": True, "XGB_MODEL_PATH": str(bad_artifact)})
    with app.test_client() as c:
        resp = c.post("/predict", json={"formula": "MgB2"})
        assert resp.status_code == 500
        data = resp.get_json()
        assert data["prediction_status"] == "error"
        assert "Traceback" not in data["error"]


def test_model_performance_endpoint(client):
    resp = client.get("/model-performance")
    assert resp.status_code == 200
    data = resp.get_json()
    reported = data["project_reported_benchmark"]["models"]
    by_name = {m["name"]: m for m in reported}
    assert by_name["Random Forest"]["mae_k"] == 11.4
    assert by_name["Random Forest"]["r2"] == 0.81
    assert by_name["XGBoost"]["mae_k"] == 9.2
    assert by_name["XGBoost"]["r2"] == 0.88
    assert by_name["CGCNN"]["mae_k"] == 7.4
    assert by_name["CGCNN"]["r2"] == 0.91

    repro = data["reproduced_deployed_evaluation"]["models"]
    assert repro["xgboost"]["mae_k"] > 0
    assert repro["cgcnn"]["mae_k"] > 0


def test_cgcnn_cif_prediction_and_validation(client):
    sample_resp = client.get("/sample-cifs/MgB2")
    assert sample_resp.status_code == 200
    cif_text = sample_resp.get_json()["cif_content"]

    pred_resp = client.post("/predict-cif", json={"cif_content": cif_text})
    assert pred_resp.status_code == 200
    pred = pred_resp.get_json()
    assert pred["prediction_status"] == "success"
    assert pred["reduced_formula"] == "MgB2"
    assert pred["predicted_tc_kelvin"] >= 0.0
    assert pred["crystal_info"]["num_sites"] > 0

    bad_resp = client.post("/predict-cif", json={"cif_content": "not a valid cif"})
    assert bad_resp.status_code == 400
    assert bad_resp.get_json()["prediction_status"] == "invalid_input"


def test_cgcnn_missing_checkpoint_returns_unavailable(tmp_path):
    reset_model_cache()
    cif_text = (SAMPLE_CIF_DIR / "MgB2.cif").read_text(encoding="utf-8")
    app = create_app({"TESTING": True, "CGCNN_CKPT_PATH": str(tmp_path / "missing.pt")})
    with app.test_client() as c:
        resp = c.post("/predict-cif", json={"cif_content": cif_text})
        assert resp.status_code == 503
        assert resp.get_json()["prediction_status"] == "unavailable"


def test_lightweight_mode_without_torch_works_for_predict_and_health(monkeypatch):
    import ml.predictor as predictor_mod

    reset_model_cache()
    monkeypatch.setattr(predictor_mod, "TORCH_AVAILABLE", False)
    app = create_app({"TESTING": True})
    with app.test_client() as c:
        health = c.get("/health")
        assert health.status_code == 200
        health_data = health.get_json()
        assert health_data["models"]["xgboost_formula"] == "ready"
        assert health_data["models"]["cgcnn_cif"] == "ready"

        pred = c.post("/predict", json={"formula": "MgB2"})
        assert pred.status_code == 200
        assert pred.get_json()["prediction_status"] == "success"

        cif_text = (SAMPLE_CIF_DIR / "MgB2.cif").read_text(encoding="utf-8")
        cif_resp = c.post("/predict-cif", json={"cif_content": cif_text})
        assert cif_resp.status_code == 200
        assert cif_resp.get_json()["prediction_status"] == "success"
        assert cif_resp.get_json()["predicted_tc_kelvin"] >= 0.0


def test_cgcnn_numpy_matches_pytorch_checkpoint():
    import numpy as np
    import torch
    from ml.cgcnn_model import (
        CGCNNSuperconNet,
        parse_cif_to_structure,
        predict_cgcnn_numpy,
        structure_to_graph,
        structure_to_numpy_graph,
    )
    from ml.predictor import CGCNN_NPZ_PATH

    ckpt = torch.load(CGCNN_CKPT_PATH, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    model = CGCNNSuperconNet(**arch)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with np.load(CGCNN_NPZ_PATH) as npz:
        weights = {k: npz[k] for k in npz.files if not k.startswith("__")}

    s = parse_cif_to_structure((SAMPLE_CIF_DIR / "MgB2.cif").read_text(encoding="utf-8"))
    g = structure_to_graph(s)
    g.batch = torch.zeros(g.x.size(0), dtype=torch.long)
    with torch.no_grad():
        torch_tc = float(model(g)[0].item())
    numpy_tc = predict_cgcnn_numpy(weights, structure_to_numpy_graph(s), num_conv=arch["num_conv"])
    assert abs(torch_tc - numpy_tc) < 1e-4


def test_experimental_lookup_and_error_percentage(client):
    resp = client.post("/predict", json={"formula": "MgB2"})
    assert resp.status_code == 200
    data = resp.get_json()
    comp = data["experimental_comparison"]
    assert comp["available"] is True
    assert comp["match_type"] == "database_lookup"
    assert comp["experimental_tc_kelvin"] > 0
    expected_abs = round(abs(data["predicted_tc_kelvin"] - comp["experimental_tc_kelvin"]), 2)
    expected_pct = round((expected_abs / comp["experimental_tc_kelvin"]) * 100.0, 2)
    assert comp["abs_error_kelvin"] == expected_abs
    assert comp["error_percentage"] == expected_pct
    assert comp["database_record"]["record_count"] >= 1


def test_user_supplied_experimental_tc_and_edge_cases(client):
    # Custom experimental Tc override for formula mode
    resp = client.post("/predict", json={"formula": "MgB2", "experimental_tc_kelvin": 39.0})
    assert resp.status_code == 200
    comp = resp.get_json()["experimental_comparison"]
    assert comp["available"] is True
    assert comp["match_type"] == "user_input"
    assert comp["experimental_tc_kelvin"] == 39.0
    assert comp["error_percentage"] is not None

    # Custom experimental Tc override for CGCNN CIF mode
    cif_text = (SAMPLE_CIF_DIR / "MgB2.cif").read_text(encoding="utf-8")
    cif_resp = client.post(
        "/predict-cif",
        json={"cif_content": cif_text, "experimental_tc_kelvin": 39.0},
    )
    assert cif_resp.status_code == 200
    assert cif_resp.get_json()["experimental_comparison"]["experimental_tc_kelvin"] == 39.0

    # Zero experimental Tc avoids division by zero
    zero_resp = client.post("/predict", json={"formula": "Cu", "experimental_tc_kelvin": 0.0})
    assert zero_resp.status_code == 200
    zero_comp = zero_resp.get_json()["experimental_comparison"]
    assert zero_comp["available"] is True
    assert zero_comp["error_percentage"] is None

    # Unrecorded formula returns honest unavailable comparison
    unk_resp = client.post("/predict", json={"formula": "Mg2Al3B4"})
    assert unk_resp.status_code == 200
    assert unk_resp.get_json()["experimental_comparison"]["available"] is False

    # Invalid negative experimental Tc rejected with 400
    bad_resp = client.post("/predict", json={"formula": "MgB2", "experimental_tc_kelvin": -5})
    assert bad_resp.status_code == 400


def test_calibrated_cgcnn_parity_and_geometry_sensitivity():
    import numpy as np
    import torch
    from ml.cgcnn_model import (
        CGCNNSuperconNet,
        CompactPhysicsGateNet,
        parse_cif_to_structure,
        predict_cgcnn_calibrated_numpy,
        structure_to_graph,
        structure_to_numpy_graph,
    )
    from ml.predictor import CGCNN_NPZ_PATH, predict_from_cif

    ckpt = torch.load(CGCNN_CKPT_PATH, map_location="cpu", weights_only=False)
    assert ckpt.get("calibrator_state_dict") is not None

    model = CGCNNSuperconNet(**ckpt["arch"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    cal = CompactPhysicsGateNet(hidden_dim=16)
    cal.load_state_dict(ckpt["calibrator_state_dict"])
    cal.eval()

    with np.load(CGCNN_NPZ_PATH) as npz:
        weights = {k: npz[k] for k in npz.files if not k.startswith("__")}

    cif_text = (SAMPLE_CIF_DIR / "MgB2.cif").read_text(encoding="utf-8")
    s = parse_cif_to_structure(cif_text)
    g = structure_to_graph(s)
    g.batch = torch.zeros(g.x.size(0), dtype=torch.long)
    prior_val = 36.88

    with torch.no_grad():
        p_dft, aux = model(g)
        cal_torch, _, _ = cal(
            p_dft.view(1),
            aux[:, 0],
            aux[:, 1],
            g.u,
            torch.tensor([prior_val], dtype=torch.float32),
        )

    np_details = predict_cgcnn_calibrated_numpy(
        weights,
        structure_to_numpy_graph(s),
        num_conv=ckpt["arch"]["num_conv"],
        tc_xgb=prior_val,
    )
    assert abs(float(cal_torch.item()) - np_details["predicted_tc_kelvin"]) < 1e-4

    # Verify 3D crystal geometry sensitivity (15% lattice expansion changes 3D CGCNN prediction)
    strained_s = s.copy()
    strained_s.scale_lattice(s.volume * (1.15**3))
    np_strained = predict_cgcnn_calibrated_numpy(
        weights,
        structure_to_numpy_graph(strained_s),
        num_conv=ckpt["arch"]["num_conv"],
        tc_xgb=prior_val,
    )
    assert np_strained["dft_tc_kelvin"] != np_details["dft_tc_kelvin"]
    assert np_strained["predicted_tc_kelvin"] != np_details["predicted_tc_kelvin"]

    # End-to-end calibrated response fields
    res = predict_from_cif(cif_text)
    assert res["crystal_info"]["calibrated_with_experiment"] is True
    assert res["crystal_info"]["dft_baseline_tc_kelvin"] > 0
    assert res["crystal_info"]["experimental_prior_tc_kelvin"] > 0
