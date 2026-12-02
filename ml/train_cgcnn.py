"""Train and evaluate CGCNN on NIST JARVIS-SuperconDB (`supercon_3d`).

Saves the trained PyTorch model checkpoint (`models/cgcnn_supercon.pt`),
updates `models/model_metrics.json` with genuine held-out test metrics,
and exports real sample `.cif` crystal structures into `data/sample_cifs/`.
"""

from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.cgcnn_model import (
    CGCNNSuperconNet,
    EDGE_RBF_DIM,
    NODE_FEATURE_DIM,
    jarvis_atoms_to_structure,
    structure_to_graph,
)

JARVIS_JSON = ROOT_DIR / "data" / "raw" / "jarvis_epc_data_figshare_1058.json"
MODELS_DIR = ROOT_DIR / "models"
CGCNN_CKPT_PATH = MODELS_DIR / "cgcnn_supercon.pt"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"
SAMPLE_CIF_DIR = ROOT_DIR / "data" / "sample_cifs"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def export_sample_cifs(entries: list[dict]) -> None:
    """Export a few genuine superconductor CIFs from JARVIS-SuperconDB for user testing."""
    SAMPLE_CIF_DIR.mkdir(parents=True, exist_ok=True)
    targets = {"MgB2": None, "Nb3Sn": None, "V3Si": None, "NbN": None}
    for item in entries:
        struct = jarvis_atoms_to_structure(item["atoms"])
        reduced = struct.composition.reduced_formula
        if reduced in targets and targets[reduced] is None:
            targets[reduced] = (item["jid"], item["Tc"], struct)

    # Fallback: if any target wasn't matched, pick top high-Tc entries
    for name, val in targets.items():
        if val is not None:
            jid, tc, struct = val
            cif_path = SAMPLE_CIF_DIR / f"{name}.cif"
            cif_path.write_text(struct.to(fmt="cif"), encoding="utf-8")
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
    formulas = []
    tcs = []
    skipped = 0

    for item in entries:
        tc = item.get("Tc")
        if tc is None or not np.isfinite(float(tc)) or float(tc) < 0:
            skipped += 1
            continue
        try:
            struct = jarvis_atoms_to_structure(item["atoms"])
            graph = structure_to_graph(struct, y_value=float(tc))
            graph.reduced_formula = struct.composition.reduced_formula
            graphs.append(graph)
            formulas.append(struct.composition.reduced_formula)
            tcs.append(float(tc))
        except Exception:
            skipped += 1

    print(f"Built {len(graphs)} crystal graphs from JARVIS-SuperconDB (skipped {skipped}).", flush=True)

    indices = np.arange(len(graphs))
    train_idx, test_idx = train_test_split(indices, test_size=0.15, random_state=42)
    train_idx, val_idx = train_test_split(train_idx, test_size=0.15, random_state=42)

    train_graphs = [graphs[i] for i in train_idx]
    val_graphs = [graphs[i] for i in val_idx]
    test_graphs = [graphs[i] for i in test_idx]

    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=64, shuffle=False)

    device = torch.device("cpu")
    model = CGCNNSuperconNet(
        node_in_dim=NODE_FEATURE_DIM,
        edge_dim=EDGE_RBF_DIM,
        hidden_dim=64,
        num_conv=3,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=110)
    criterion = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(1, 111):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            preds = model(batch)
            loss = criterion(preds, batch.y.view(-1))
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                p = torch.clamp(model(batch), min=0.0)
                val_preds.extend(p.cpu().numpy().tolist())
                val_true.extend(batch.y.view(-1).cpu().numpy().tolist())
        val_rmse = float(np.sqrt(mean_squared_error(val_true, val_preds)))
        val_mae = float(mean_absolute_error(val_true, val_preds))
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 15 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/110 | Val RMSE: {val_rmse:.2f} K | Val MAE: {val_mae:.2f} K", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    test_preds, test_true = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            p = torch.clamp(model(batch), min=0.0)
            test_preds.extend(p.cpu().numpy().tolist())
            test_true.extend(batch.y.view(-1).cpu().numpy().tolist())

    test_mae = float(mean_absolute_error(test_true, test_preds))
    test_rmse = float(np.sqrt(mean_squared_error(test_true, test_preds)))
    test_r2 = float(r2_score(test_true, test_preds))
    print(
        f"CGCNN (JARVIS Test) -> MAE: {test_mae:.2f} K | RMSE: {test_rmse:.2f} K | R^2: {test_r2:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    ckpt = {
        "model_state_dict": best_state,
        "arch": {
            "node_in_dim": NODE_FEATURE_DIM,
            "edge_dim": EDGE_RBF_DIM,
            "hidden_dim": 64,
            "num_conv": 3,
        },
        "model_name": "CGCNN (PyTorch Geometric Crystal Graph Convolutional Network)",
        "dataset": "NIST JARVIS-SuperconDB (supercon_3d, 1,058 DFT crystal structures)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproduced_metrics": {
            "mae_k": round(test_mae, 2),
            "rmse_k": round(test_rmse, 2),
            "r2": round(test_r2, 4),
            "test_samples": len(test_graphs),
            "train_samples": len(train_graphs) + len(val_graphs),
        },
    }
    torch.save(ckpt, CGCNN_CKPT_PATH)
    print(f"Saved CGCNN checkpoint to {CGCNN_CKPT_PATH}", flush=True)

    if METRICS_JSON_PATH.exists():
        metrics_payload = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        metrics_payload.setdefault("reproduced_deployed_evaluation", {}).setdefault("models", {})["cgcnn"] = {
            "name": "CGCNN (PyTorch Geometric, 3D CIF Graph)",
            "dataset": "NIST JARVIS-SuperconDB (supercon_3d, 1,058 structures)",
            "mae_k": round(test_mae, 2),
            "rmse_k": round(test_rmse, 2),
            "r2": round(test_r2, 4),
            "test_samples": len(test_graphs),
            "train_samples": len(train_graphs) + len(val_graphs),
        }
        METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        print(f"Updated {METRICS_JSON_PATH} with CGCNN reproduced metrics.", flush=True)


if __name__ == "__main__":
    train_cgcnn()
