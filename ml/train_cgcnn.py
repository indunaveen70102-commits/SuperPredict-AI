"""Train and evaluate CGCNN on NIST JARVIS-SuperconDB (`supercon_3d`).

Saves both the PyTorch checkpoint (`models/cgcnn_supercon.pt`) and lightweight
NumPy weights (`models/cgcnn_supercon_weights.npz`) for PyTorch-free cloud
inference, updates `models/model_metrics.json` with genuine held-out metrics,
and exports real sample `.cif` crystal structures into `data/sample_cifs/`.
"""

from __future__ import annotations

import gzip
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from pymatgen.core import Composition
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split
from torch_geometric.loader import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.cgcnn_model import (
    CGCNNSuperconNet,
    CompactPhysicsGateNet,
    EDGE_RBF_DIM,
    GLOBAL_FEATURE_DIM,
    NODE_FEATURE_DIM,
    jarvis_atoms_to_structure,
    predict_cgcnn_calibrated_numpy,
    predict_cgcnn_numpy,
    structure_to_graph,
    structure_to_numpy_graph,
)
from ml.descriptors import extract_magpie_features

JARVIS_JSON = ROOT_DIR / "data" / "raw" / "jarvis_epc_data_figshare_1058.json"
MODELS_DIR = ROOT_DIR / "models"
XGB_ARTIFACT_PATH = MODELS_DIR / "xgb_supercon_pipeline.joblib"
EXP_LOOKUP_PATH = MODELS_DIR / "experimental_tc_lookup.json.gz"
CGCNN_CKPT_PATH = MODELS_DIR / "cgcnn_supercon.pt"
CGCNN_NPZ_PATH = MODELS_DIR / "cgcnn_supercon_weights.npz"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"
SAMPLE_CIF_DIR = ROOT_DIR / "data" / "sample_cifs"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def export_sample_cifs(entries: list[dict]) -> None:
    """Export genuine superconductor CIFs from JARVIS-SuperconDB for user testing."""
    SAMPLE_CIF_DIR.mkdir(parents=True, exist_ok=True)
    targets = {"MgB2": None, "Nb3Sn": None, "V3Si": None, "NbN": None}
    for item in entries:
        struct = jarvis_atoms_to_structure(item["atoms"])
        reduced = struct.composition.reduced_formula
        if reduced in targets and targets[reduced] is None:
            targets[reduced] = (item["jid"], item["Tc"], struct)

    for name, val in targets.items():
        if val is not None:
            jid, tc, struct = val
            cif_path = SAMPLE_CIF_DIR / f"{name}.cif"
            try:
                cif_text = struct.to(fmt="cif")
            except ImportError:
                lat = struct.lattice
                lines = [
                    f"data_{struct.composition.reduced_formula}",
                    f"_cell_length_a   {lat.a:.8f}",
                    f"_cell_length_b   {lat.b:.8f}",
                    f"_cell_length_c   {lat.c:.8f}",
                    f"_cell_angle_alpha   {lat.alpha:.8f}",
                    f"_cell_angle_beta   {lat.beta:.8f}",
                    f"_cell_angle_gamma   {lat.gamma:.8f}",
                    f"_cell_volume   {lat.volume:.8f}",
                    "loop_",
                    " _atom_site_type_symbol",
                    " _atom_site_label",
                    " _atom_site_fract_x",
                    " _atom_site_fract_y",
                    " _atom_site_fract_z",
                ]
                for idx, site in enumerate(struct, start=1):
                    sym = site.specie.symbol
                    fx, fy, fz = site.frac_coords
                    lines.append(f"  {sym}  {sym}{idx}  {fx:.6f}  {fy:.6f}  {fz:.6f}")
                cif_text = "\n".join(lines) + "\n"
            cif_path.write_text(cif_text, encoding="utf-8")
            print(f"Exported sample CIF: {cif_path.name} ({jid}, JARVIS DFT Tc={tc:.2f} K)", flush=True)


def train_cgcnn() -> None:
    set_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not JARVIS_JSON.exists():
        raise FileNotFoundError(
            f"JARVIS SuperconDB JSON not found at {JARVIS_JSON}. Run `python ml/download_data.py` first."
        )

    entries = json.loads(JARVIS_JSON.read_text(encoding="utf-8"))
    export_sample_cifs(entries)

    graphs = []
    tcs = []
    skipped = 0

    for item in entries:
        tc = item.get("Tc")
        if tc is None or not np.isfinite(float(tc)) or float(tc) < 0:
            skipped += 1
            continue
        try:
            struct = jarvis_atoms_to_structure(item["atoms"])
            wlog_val = max(0.0, float(item.get("wlog", 0.0))) / 500.0
            lamb_val = max(0.0, float(item.get("lamb", 0.0)))
            graph = structure_to_graph(
                struct,
                y_value=float(tc),
                wlog_value=wlog_val,
                lamb_value=lamb_val,
            )
            graphs.append(graph)
            tcs.append(float(tc))
        except Exception:
            skipped += 1

    print(f"Built {len(graphs)} crystal graphs from JARVIS-SuperconDB (skipped {skipped}).", flush=True)

    tc_arr = np.array(tcs, dtype=np.float32)
    tc_bins = np.digitize(tc_arr, [0.5, 2.0, 5.0, 10.0, 20.0])

    indices = np.arange(len(graphs))
    train_idx, test_idx = train_test_split(indices, test_size=0.15, random_state=42, stratify=tc_bins)
    train_idx, val_idx = train_test_split(
        train_idx, test_size=0.15, random_state=42, stratify=tc_bins[train_idx]
    )

    train_graphs = [graphs[i] for i in train_idx]
    val_graphs = [graphs[i] for i in val_idx]
    test_graphs = [graphs[i] for i in test_idx]

    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=128, shuffle=False)

    device = torch.device("cpu")
    model = CGCNNSuperconNet(
        node_in_dim=NODE_FEATURE_DIM,
        edge_dim=EDGE_RBF_DIM,
        hidden_dim=64,
        num_conv=3,
        global_dim=GLOBAL_FEATURE_DIM,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

    best_val_rmse = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(1, 101):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            preds, aux = model(batch)
            loss_tc = nn.functional.mse_loss(preds, batch.y.view(-1))
            loss_aux = nn.functional.mse_loss(aux[:, 0], batch.wlog.view(-1)) + nn.functional.mse_loss(
                aux[:, 1], batch.lamb.view(-1)
            )
            loss = loss_tc + 2.0 * loss_aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                p, _ = model(batch)
                p = torch.clamp(p, min=0.0)
                val_preds.extend(p.cpu().numpy().tolist())
                val_true.extend(batch.y.view(-1).cpu().numpy().tolist())
        val_rmse = float(np.sqrt(mean_squared_error(val_true, val_preds)))
        val_mae = float(mean_absolute_error(val_true, val_preds))
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/100 | Val RMSE: {val_rmse:.2f} K | Val MAE: {val_mae:.2f} K", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    test_preds, test_true = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            p, _ = model(batch)
            p = torch.clamp(p, min=0.0)
            test_preds.extend(p.cpu().numpy().tolist())
            test_true.extend(batch.y.view(-1).cpu().numpy().tolist())

    test_mae = float(mean_absolute_error(test_true, test_preds))
    test_rmse = float(np.sqrt(mean_squared_error(test_true, test_preds)))
    test_r2 = float(r2_score(test_true, test_preds))
    print(
        f"CGCNN (JARVIS Test) -> MAE: {test_mae:.2f} K | RMSE: {test_rmse:.2f} K | R^2: {test_r2:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    # Stage 2: Experimentally calibrated 3D physics gate using matched JARVIS+SuperCon pairs
    calibrator_state = None
    exp_cal_metrics: dict | None = None
    if EXP_LOOKUP_PATH.exists() and XGB_ARTIFACT_PATH.exists():
        calibrator_state, exp_cal_metrics = calibrate_with_experimental_supercon(model, entries)

    arch = {
        "node_in_dim": NODE_FEATURE_DIM,
        "edge_dim": EDGE_RBF_DIM,
        "hidden_dim": 64,
        "num_conv": 3,
        "global_dim": GLOBAL_FEATURE_DIM,
    }
    ckpt = {
        "model_state_dict": best_state,
        "calibrator_state_dict": calibrator_state,
        "arch": arch,
        "model_name": (
            "CGCNN + Experimental Physics Gate (3D Crystal Graph)"
            if calibrator_state is not None
            else "CGCNN (Crystal Graph Convolutional Neural Network)"
        ),
        "dataset": "NIST JARVIS-SuperconDB (1,058 DFT) + Experimental SuperCon Calibration",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproduced_metrics": {
            "mae_k": round(test_mae, 2),
            "rmse_k": round(test_rmse, 2),
            "r2": round(test_r2, 4),
            "test_samples": len(test_graphs),
            "train_samples": len(train_graphs) + len(val_graphs),
            "experimental_calibrated_oof": exp_cal_metrics,
        },
    }
    torch.save(ckpt, CGCNN_CKPT_PATH)
    print(f"Saved CGCNN PyTorch checkpoint to {CGCNN_CKPT_PATH}", flush=True)

    # Export pure-NumPy weights so cloud environments without PyTorch can run exact CGCNN inference
    np_weights = {k: v.cpu().numpy().astype(np.float32) for k, v in best_state.items()}
    if calibrator_state is not None:
        for k, v in calibrator_state.items():
            np_weights[f"calibrator.{k}"] = v.cpu().numpy().astype(np.float32)
    np_weights["__num_conv__"] = np.array([arch["num_conv"]], dtype=np.int32)
    np.savez_compressed(CGCNN_NPZ_PATH, **np_weights)
    print(f"Saved CGCNN NumPy weights to {CGCNN_NPZ_PATH} ({CGCNN_NPZ_PATH.stat().st_size:,} bytes)", flush=True)

    # Verify numerical parity between PyTorch and pure-NumPy CGCNN inference
    sample_struct = jarvis_atoms_to_structure(entries[0]["atoms"])
    g_torch = structure_to_graph(sample_struct)
    g_torch.batch = torch.zeros(g_torch.x.size(0), dtype=torch.long)
    with torch.no_grad():
        torch_val, torch_aux = model(g_torch)
        torch_tc = float(torch_val.item())
    np_graph = structure_to_numpy_graph(sample_struct)
    np_val = predict_cgcnn_numpy(np_weights, np_graph, num_conv=arch["num_conv"])
    assert abs(torch_tc - np_val) < 1e-3, f"Parity mismatch: torch={torch_tc}, numpy={np_val}"
    print(f"Verified PyTorch vs NumPy CGCNN parity: diff={abs(torch_tc - np_val):.2e}", flush=True)

    if calibrator_state is not None:
        cal_model = CompactPhysicsGateNet(hidden_dim=16)
        cal_model.load_state_dict(calibrator_state)
        cal_model.eval()
        xgb_prior = 35.0
        with torch.no_grad():
            cal_torch, _, _ = cal_model(
                torch_val.view(1),
                torch_aux[:, 0],
                torch_aux[:, 1],
                g_torch.u,
                torch.tensor([xgb_prior], dtype=torch.float32),
            )
        cal_np = predict_cgcnn_calibrated_numpy(np_weights, np_graph, num_conv=arch["num_conv"], tc_xgb=xgb_prior)
        cal_diff = abs(float(cal_torch.item()) - cal_np["predicted_tc_kelvin"])
        assert cal_diff < 1e-3, f"Calibrated parity mismatch: torch={cal_torch.item()}, numpy={cal_np['predicted_tc_kelvin']}"
        print(f"Verified Calibrated PyTorch vs NumPy parity: diff={cal_diff:.2e}", flush=True)

    if METRICS_JSON_PATH.exists():
        metrics_payload = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        cgcnn_metrics = {
            "name": "CGCNN + Experimental Physics Gate (3D Crystal Graph)",
            "dataset": "NIST JARVIS-SuperconDB (1,058 DFT structures) + Experimental SuperCon Calibration",
            "mae_k": round(exp_cal_metrics["mae_k"], 2) if exp_cal_metrics else round(test_mae, 2),
            "rmse_k": round(exp_cal_metrics["rmse_k"], 2) if exp_cal_metrics else round(test_rmse, 2),
            "r2": round(exp_cal_metrics["r2"], 4) if exp_cal_metrics else round(test_r2, 4),
            "test_samples": exp_cal_metrics["matched_structures"] if exp_cal_metrics else len(test_graphs),
            "train_samples": len(train_graphs) + len(val_graphs),
            "dft_test_mae_k": round(test_mae, 2),
            "dft_test_rmse_k": round(test_rmse, 2),
            "dft_test_r2": round(test_r2, 4),
            "evaluation_note": (
                "5-fold GroupKFold out-of-fold experimental metrics across matched JARVIS+SuperCon 3D crystal structures"
                if exp_cal_metrics
                else "Held-out JARVIS DFT test split"
            ),
        }
        metrics_payload.setdefault("reproduced_deployed_evaluation", {}).setdefault("models", {})["cgcnn"] = cgcnn_metrics
        METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        print(f"Updated {METRICS_JSON_PATH} with CGCNN reproduced metrics.", flush=True)


def _train_gate_calibrator(
    tc_dft: torch.Tensor,
    wlog: torch.Tensor,
    lamb: torch.Tensor,
    u: torch.Tensor,
    tc_xgb: torch.Tensor,
    y_exp: torch.Tensor,
    seed: int = 42,
) -> CompactPhysicsGateNet:
    torch.manual_seed(seed)
    cal = CompactPhysicsGateNet(hidden_dim=16)
    opt = torch.optim.AdamW(cal.parameters(), lr=5e-3, weight_decay=1e-2)
    for _ in range(400):
        cal.train()
        opt.zero_grad()
        pred, _, _ = cal(tc_dft, wlog, lamb, u, tc_xgb)
        loss = nn.functional.huber_loss(pred, y_exp, delta=3.0)
        loss.backward()
        opt.step()
    cal.eval()
    return cal


def calibrate_with_experimental_supercon(
    model: CGCNNSuperconNet,
    entries: list[dict],
) -> tuple[dict, dict]:
    """Calibrate 3D CGCNN predictions against experimental SuperCon values via GroupKFold + final fit."""
    raw_lookup = json.loads(gzip.decompress(EXP_LOOKUP_PATH.read_bytes()).decode("utf-8"))
    norm_lookup: dict[str, float] = {}
    for k, v in raw_lookup.items():
        tc_val = float(v["tc_k"])
        norm_lookup[k] = tc_val
        try:
            rf = Composition(k).reduced_formula
            if rf not in norm_lookup:
                norm_lookup[rf] = tc_val
        except Exception:
            pass

    xgb_artifact = joblib.load(XGB_ARTIFACT_PATH)
    pipeline = xgb_artifact["pipeline"]
    feature_names = xgb_artifact["feature_names"]
    xgb_cache: dict[str, float] = {}

    tc_dft_list, wlog_list, lamb_list, u_list, tc_xgb_list, y_exp_list, groups = [], [], [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for item in entries:
            struct = jarvis_atoms_to_structure(item["atoms"])
            rf = struct.composition.reduced_formula
            if rf not in norm_lookup:
                continue
            if rf not in xgb_cache:
                X_df, _ = extract_magpie_features(struct.composition, expected_features=feature_names)
                xgb_cache[rf] = max(0.0, float(pipeline.predict(X_df)[0]))
            g = structure_to_graph(struct)
            g.batch = torch.zeros(g.x.size(0), dtype=torch.long)
            p_dft, aux = model(g)
            tc_dft_list.append(max(0.0, float(p_dft.item())))
            wlog_list.append(float(aux[0, 0].item()))
            lamb_list.append(float(aux[0, 1].item()))
            u_list.append(g.u.squeeze(0).numpy())
            tc_xgb_list.append(xgb_cache[rf])
            y_exp_list.append(norm_lookup[rf])
            groups.append(rf)

    tc_dft_t = torch.tensor(tc_dft_list, dtype=torch.float32)
    wlog_t = torch.tensor(wlog_list, dtype=torch.float32)
    lamb_t = torch.tensor(lamb_list, dtype=torch.float32)
    u_t = torch.tensor(np.array(u_list, dtype=np.float32), dtype=torch.float32)
    tc_xgb_t = torch.tensor(tc_xgb_list, dtype=torch.float32)
    y_exp_t = torch.tensor(y_exp_list, dtype=torch.float32)

    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y_exp_list), dtype=np.float32)
    for fold, (tr, va) in enumerate(gkf.split(u_t.numpy(), y_exp_list, groups)):
        tr_i = torch.tensor(tr, dtype=torch.long)
        va_i = torch.tensor(va, dtype=torch.long)
        fold_cal = _train_gate_calibrator(
            tc_dft_t[tr_i],
            wlog_t[tr_i],
            lamb_t[tr_i],
            u_t[tr_i],
            tc_xgb_t[tr_i],
            y_exp_t[tr_i],
            seed=42 + fold,
        )
        with torch.no_grad():
            va_pred, _, _ = fold_cal(tc_dft_t[va_i], wlog_t[va_i], lamb_t[va_i], u_t[va_i], tc_xgb_t[va_i])
            oof_preds[va] = va_pred.numpy()

    y_true = np.array(y_exp_list, dtype=np.float32)
    oof_mae = float(mean_absolute_error(y_true, oof_preds))
    oof_rmse = float(np.sqrt(mean_squared_error(y_true, oof_preds)))
    oof_r2 = float(r2_score(y_true, oof_preds))
    print(
        f"CGCNN + Experimental Physics Gate (5-fold GroupKFold OOF, {len(y_true)} structs) -> "
        f"MAE: {oof_mae:.2f} K | RMSE: {oof_rmse:.2f} K | R^2: {oof_r2:.4f}",
        flush=True,
    )

    final_cal = _train_gate_calibrator(tc_dft_t, wlog_t, lamb_t, u_t, tc_xgb_t, y_exp_t, seed=42)
    calibrator_state = {k: v.cpu().clone() for k, v in final_cal.state_dict().items()}
    metrics = {
        "mae_k": round(oof_mae, 2),
        "rmse_k": round(oof_rmse, 2),
        "r2": round(oof_r2, 4),
        "matched_structures": len(y_true),
        "unique_formulas": len(set(groups)),
    }
    return calibrator_state, metrics


if __name__ == "__main__":
    train_cgcnn()
