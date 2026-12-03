"""Genuine Crystal Graph Convolutional Neural Network (CGCNN) with PyTorch training & NumPy inference.

Implements crystal structure validation (CIF parsing via Pymatgen), crystal graph
construction with Gaussian distance expansion, the CGCNN architecture
(Xie & Grossman, Phys. Rev. Lett. 120, 145301, 2018) using `torch_geometric.nn.CGConv`
for offline training, and a mathematically equivalent pure-NumPy inference engine
so lightweight cloud deployments (such as Render's 512 MB tier) can run real
trained CGCNN inference without loading PyTorch into memory.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from pymatgen.core import Element, Lattice, Structure

try:
    import torch
    import torch.nn as nn
    from torch_geometric.data import Data
    from torch_geometric.nn import CGConv, global_max_pool, global_mean_pool

    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Data = Any  # type: ignore[misc,assignment]
    CGConv = None  # type: ignore[assignment]
    global_mean_pool = None  # type: ignore[assignment]
    global_max_pool = None  # type: ignore[assignment]
    TORCH_GEOMETRIC_AVAILABLE = False

NODE_FEATURE_DIM = 15
EDGE_RBF_DIM = 40
GLOBAL_FEATURE_DIM = 2
RADIUS_CUTOFF = 6.0
MAX_NEIGHBORS = 12
MAX_SUPPORTED_Z = 103


class CIFValidationError(ValueError):
    """Raised when an uploaded CIF file is empty, invalid, or cannot be converted to a crystal graph."""


def _safe_float(val: Any, default: float) -> float:
    try:
        if val is None:
            return default
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def element_node_features(el: Element) -> list[float]:
    """Extract 15 normalized atomic & electronic descriptors for a Pymatgen Element."""
    z = float(el.Z)
    group = _safe_float(getattr(el, "group", None), 10.0)
    row = _safe_float(getattr(el, "row", None), 4.0)
    electroneg = _safe_float(getattr(el, "X", None), 1.8)
    mass = _safe_float(getattr(el, "atomic_mass", None), 50.0)
    radius = _safe_float(getattr(el, "atomic_radius", None), 1.4)
    mendeleev = _safe_float(getattr(el, "mendeleev_no", None), 50.0)
    ie = _safe_float(getattr(el, "ionization_energy", None), 7.5)
    ea = _safe_float(getattr(el, "electron_affinity", None), 0.5)

    es = str(getattr(el, "electronic_structure", ""))
    s_e = p_e = d_e = f_e = 0.0
    for token in es.split("."):
        if len(token) >= 3 and token[1] in "spdf":
            cnt = _safe_float(token[2:], 0.0)
            if token[1] == "s":
                s_e = cnt
            elif token[1] == "p":
                p_e = cnt
            elif token[1] == "d":
                d_e = cnt
            elif token[1] == "f":
                f_e = cnt

    return [
        z / 103.0,
        group / 18.0,
        row / 7.0,
        electroneg / 4.0,
        math.log1p(max(0.0, mass)) / 6.0,
        radius / 2.5,
        mendeleev / 103.0,
        ie / 25.0,
        ea / 4.0,
        s_e / 2.0,
        p_e / 6.0,
        d_e / 10.0,
        f_e / 14.0,
        1.0 if getattr(el, "is_metal", False) else 0.0,
        1.0 if getattr(el, "is_transition_metal", False) else 0.0,
    ]


def gaussian_rbf(
    distances: np.ndarray,
    d_min: float = 0.0,
    d_max: float = RADIUS_CUTOFF,
    n_bins: int = EDGE_RBF_DIM,
) -> np.ndarray:
    """Expand interatomic distances into a Gaussian radial basis."""
    centers = np.linspace(d_min, d_max, n_bins, dtype=np.float32)
    sigma = 0.25
    diff = distances[:, None] - centers[None, :]
    return np.exp(-(diff ** 2) / (sigma ** 2)).astype(np.float32)


def structure_to_numpy_graph(structure: Structure) -> dict[str, np.ndarray]:
    """Convert a Pymatgen Structure into NumPy crystal graph arrays (zero PyTorch required)."""
    if len(structure) == 0:
        raise CIFValidationError("Crystal structure contains zero atomic sites.")
    if len(structure) > 500:
        raise CIFValidationError(
            f"Crystal structure has {len(structure)} sites, exceeding the 500-site limit for single-cell inference."
        )

    node_feats: list[list[float]] = []
    for site in structure:
        species = max(site.species.items(), key=lambda kv: kv[1])[0]
        el = Element(species.symbol) if hasattr(species, "symbol") else Element(str(species))
        if el.Z < 1 or el.Z > MAX_SUPPORTED_Z:
            raise CIFValidationError(
                f"Unsupported element {el.symbol} (Z={el.Z}) in crystal structure."
            )
        node_feats.append(element_node_features(el))

    all_nbrs = structure.get_all_neighbors(RADIUS_CUTOFF, include_index=True)
    src_idx: list[int] = []
    dst_idx: list[int] = []
    dists: list[float] = []

    for i, nbrs in enumerate(all_nbrs):
        nbrs_sorted = sorted(nbrs, key=lambda x: x.nn_distance)[:MAX_NEIGHBORS]
        if not nbrs_sorted:
            src_idx.append(i)
            dst_idx.append(i)
            dists.append(0.0)
        else:
            for nbr in nbrs_sorted:
                src_idx.append(i)
                dst_idx.append(int(nbr.index))
                dists.append(float(nbr.nn_distance))

    vol_pa = float(structure.volume) / max(1, len(structure))
    dens = float(structure.density)
    g_feats = [math.log1p(max(0.0, vol_pa)) / 5.0, math.log1p(max(0.0, dens)) / 4.0]

    return {
        "x": np.array(node_feats, dtype=np.float32),
        "edge_index": np.array([src_idx, dst_idx], dtype=np.int64),
        "edge_attr": gaussian_rbf(np.array(dists, dtype=np.float32)),
        "u": np.array([g_feats], dtype=np.float32),
    }


def structure_to_graph(
    structure: Structure,
    y_value: float | None = None,
    wlog_value: float | None = None,
    lamb_value: float | None = None,
) -> Data:
    """Convert a Pymatgen Structure into a PyTorch Geometric crystal graph Data object."""
    if not TORCH_GEOMETRIC_AVAILABLE:
        raise RuntimeError(
            "PyTorch and PyTorch Geometric are required to construct PyG Data graphs."
        )
    np_graph = structure_to_numpy_graph(structure)
    data = Data(
        x=torch.tensor(np_graph["x"], dtype=torch.float32),
        edge_index=torch.tensor(np_graph["edge_index"], dtype=torch.long),
        edge_attr=torch.tensor(np_graph["edge_attr"], dtype=torch.float32),
        u=torch.tensor(np_graph["u"], dtype=torch.float32),
    )
    if y_value is not None:
        data.y = torch.tensor([float(y_value)], dtype=torch.float32)
    if wlog_value is not None:
        data.wlog = torch.tensor([float(wlog_value)], dtype=torch.float32)
    if lamb_value is not None:
        data.lamb = torch.tensor([float(lamb_value)], dtype=torch.float32)
    return data


def _strip_cif_num(token: str) -> float:
    cleaned = re.sub(r"\([^)]*\)", "", token.strip())
    return float(cleaned)


def _parse_cif_pure_python(cif_text: str) -> Structure:
    """Fallback CIF parser using pymatgen.core (used if spglib C-extension is unavailable)."""
    cell_params: dict[str, float] = {}
    tag_patterns = {
        "a": r"_cell_length_a\s+([^\s#]+)",
        "b": r"_cell_length_b\s+([^\s#]+)",
        "c": r"_cell_length_c\s+([^\s#]+)",
        "alpha": r"_cell_angle_alpha\s+([^\s#]+)",
        "beta": r"_cell_angle_beta\s+([^\s#]+)",
        "gamma": r"_cell_angle_gamma\s+([^\s#]+)",
    }
    for key, pat in tag_patterns.items():
        m = re.search(pat, cif_text)
        if not m:
            raise CIFValidationError(f"Missing required CIF cell parameter for '{key}'.")
        cell_params[key] = _strip_cif_num(m.group(1))

    lattice = Lattice.from_parameters(
        cell_params["a"],
        cell_params["b"],
        cell_params["c"],
        cell_params["alpha"],
        cell_params["beta"],
        cell_params["gamma"],
    )

    lines = cif_text.splitlines()
    headers: list[str] = []
    species: list[str] = []
    coords: list[list[float]] = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.lower() == "loop_":
            i += 1
            loop_headers: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("_"):
                loop_headers.append(lines[i].strip().split()[0].lower())
                i += 1
            if any(h.startswith("_atom_site_") for h in loop_headers):
                headers = loop_headers
                while i < len(lines):
                    row_line = lines[i].strip()
                    if (
                        not row_line
                        or row_line.startswith("#")
                        or row_line.startswith("_")
                        or row_line.lower() == "loop_"
                        or row_line.lower().startswith("data_")
                    ):
                        break
                    parts = row_line.split()
                    if len(parts) >= len(headers):
                        row_map = dict(zip(headers, parts))
                        sym_raw = row_map.get("_atom_site_type_symbol") or row_map.get("_atom_site_label", "")
                        sym_clean = re.match(r"^[A-Za-z]{1,2}", sym_raw)
                        if not sym_clean:
                            raise CIFValidationError(f"Invalid atom symbol in CIF: '{sym_raw}'.")
                        fx = _strip_cif_num(row_map["_atom_site_fract_x"])
                        fy = _strip_cif_num(row_map["_atom_site_fract_y"])
                        fz = _strip_cif_num(row_map["_atom_site_fract_z"])
                        species.append(sym_clean.group(0))
                        coords.append([fx, fy, fz])
                    i += 1
                break
        i += 1

    if not species:
        raise CIFValidationError("No valid _atom_site_ coordinates found in CIF input.")

    return Structure(lattice=lattice, species=species, coords=coords)


def parse_cif_to_structure(cif_text: str) -> Structure:
    """Parse and validate CIF file text into a Pymatgen Structure."""
    if not isinstance(cif_text, str) or not cif_text.strip():
        raise CIFValidationError("CIF input is empty. Upload or paste a valid .cif crystal structure file.")
    if len(cif_text) > 1_000_000:
        raise CIFValidationError("CIF file is too large (maximum 1 MB).")
    try:
        structure = Structure.from_str(cif_text, fmt="cif")
    except ImportError:
        structure = _parse_cif_pure_python(cif_text)
    except Exception as exc:
        raise CIFValidationError(
            f"Could not parse CIF crystal structure: {exc}"
        ) from exc
    if len(structure) == 0:
        raise CIFValidationError("Parsed CIF contains zero atomic sites.")
    return structure


def jarvis_atoms_to_structure(atoms_dict: dict[str, Any]) -> Structure:
    """Convert a JARVIS-SuperconDB `atoms` dictionary into a Pymatgen Structure."""
    lattice = Lattice(atoms_dict["lattice_mat"])
    coords_are_cartesian = bool(atoms_dict.get("cartesian", False))
    return Structure(
        lattice=lattice,
        species=atoms_dict["elements"],
        coords=atoms_dict["coords"],
        coords_are_cartesian=coords_are_cartesian,
    )


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _layer_norm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _cgcnn_numpy_forward(
    weights: dict[str, np.ndarray],
    graph_np: dict[str, np.ndarray],
    num_conv: int = 3,
) -> tuple[float, float, float]:
    """Pure-NumPy forward pass returning (raw_tc_dft, wlog_scaled, lamb)."""
    x = graph_np["x"] @ weights["node_embedding.0.weight"].T + weights["node_embedding.0.bias"]
    x = _silu_np(x)

    src = graph_np["edge_index"][0]
    dst = graph_np["edge_index"][1]
    edge_attr = graph_np["edge_attr"]
    num_nodes = x.shape[0]
    counts = np.bincount(dst, minlength=num_nodes).astype(np.float32)[:, None]
    counts = np.maximum(counts, 1.0)

    for idx in range(num_conv):
        # PyG CGConv concatenates [x_i (target=dst), x_j (source=src), edge_attr]
        z = np.concatenate([x[dst], x[src], edge_attr], axis=-1)
        f_lin = z @ weights[f"convs.{idx}.lin_f.weight"].T + weights[f"convs.{idx}.lin_f.bias"]
        s_lin = z @ weights[f"convs.{idx}.lin_s.weight"].T + weights[f"convs.{idx}.lin_s.bias"]
        msg = _sigmoid_np(f_lin) * _softplus_np(s_lin)
        aggr = np.zeros_like(x, dtype=np.float32)
        np.add.at(aggr, dst, msg)
        aggr = aggr / counts  # aggr="mean"
        # PyG CGConv.forward returns (aggr + x), and CGCNNSuperconNet adds another residual (+ x)
        x = _layer_norm_np(
            2.0 * x + aggr,
            weights[f"norms.{idx}.weight"],
            weights[f"norms.{idx}.bias"],
        )

    p_mean = x.mean(axis=0, keepdims=True)
    p_max = x.max(axis=0, keepdims=True)
    feat = np.concatenate([p_mean, p_max, graph_np["u"]], axis=-1)

    h = feat @ weights["head_tc.0.weight"].T + weights["head_tc.0.bias"]
    h = _silu_np(h)
    h = h @ weights["head_tc.2.weight"].T + weights["head_tc.2.bias"]
    h = _silu_np(h)
    out_tc = h @ weights["head_tc.4.weight"].T + weights["head_tc.4.bias"]

    if "head_aux.weight" in weights and "head_aux.bias" in weights:
        aux = feat @ weights["head_aux.weight"].T + weights["head_aux.bias"]
        wlog_scaled = float(aux[0, 0])
        lamb = float(aux[0, 1])
    else:
        wlog_scaled = 0.0
        lamb = 0.0

    return float(out_tc.squeeze()), wlog_scaled, lamb


def predict_cgcnn_numpy(
    weights: dict[str, np.ndarray],
    graph_np: dict[str, np.ndarray],
    num_conv: int = 3,
) -> float:
    """Pure-NumPy forward pass matching CGCNNSuperconNet.eval() identically."""
    tc_raw, _, _ = _cgcnn_numpy_forward(weights, graph_np, num_conv=num_conv)
    return tc_raw


def predict_cgcnn_calibrated_numpy(
    weights: dict[str, np.ndarray],
    graph_np: dict[str, np.ndarray],
    num_conv: int = 3,
    tc_xgb: float | None = None,
) -> dict[str, float]:
    """Run 3D CGCNN forward pass plus optional physics-gated experimental calibration."""
    tc_raw, wlog_scaled, lamb = _cgcnn_numpy_forward(weights, graph_np, num_conv=num_conv)
    tc_dft = max(0.0, tc_raw)

    has_calibrator = "calibrator.net.0.weight" in weights and "calibrator.net.2.weight" in weights
    if has_calibrator and tc_xgb is not None and math.isfinite(float(tc_xgb)):
        prior_tc = max(0.0, float(tc_xgb))
        u0 = float(graph_np["u"][0, 0])
        u1 = float(graph_np["u"][0, 1])
        cal_in = np.array(
            [[tc_dft / 20.0, wlog_scaled, lamb, u0, u1, prior_tc / 30.0]],
            dtype=np.float32,
        )
        cal_h = _silu_np(cal_in @ weights["calibrator.net.0.weight"].T + weights["calibrator.net.0.bias"])
        cal_out = cal_h @ weights["calibrator.net.2.weight"].T + weights["calibrator.net.2.bias"]
        gate = float(_sigmoid_np(cal_out[0, 0]))
        res = float(cal_out[0, 1]) * 3.0
        tc_cal = max(0.0, gate * prior_tc + (1.0 - gate) * tc_dft + res)
        calibrated = True
    else:
        gate = 0.0
        res = 0.0
        tc_cal = tc_dft
        calibrated = False

    return {
        "predicted_tc_kelvin": tc_cal,
        "dft_tc_kelvin": tc_dft,
        "predicted_wlog_k": max(0.0, wlog_scaled * 500.0),
        "predicted_lambda": max(0.0, lamb),
        "gate_weight": gate,
        "structural_residual_k": res,
        "calibrated": 1.0 if calibrated else 0.0,
    }


if TORCH_GEOMETRIC_AVAILABLE:

    class CGCNNSuperconNet(nn.Module):
        """Crystal Graph Convolutional Neural Network for Tc regression."""

        def __init__(
            self,
            node_in_dim: int = NODE_FEATURE_DIM,
            edge_dim: int = EDGE_RBF_DIM,
            hidden_dim: int = 64,
            num_conv: int = 3,
            global_dim: int = GLOBAL_FEATURE_DIM,
        ) -> None:
            super().__init__()
            self.node_embedding = nn.Sequential(
                nn.Linear(node_in_dim, hidden_dim),
                nn.SiLU(),
            )
            self.convs = nn.ModuleList(
                [
                    CGConv(channels=hidden_dim, dim=edge_dim, aggr="mean", batch_norm=False)
                    for _ in range(num_conv)
                ]
            )
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_conv)])
            self.head_tc = nn.Sequential(
                nn.Linear(hidden_dim * 2 + global_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            self.head_aux = nn.Linear(hidden_dim * 2 + global_dim, 2)

        def forward(self, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
            x = self.node_embedding(data.x)
            for conv, norm in zip(self.convs, self.norms):
                x = norm(x + conv(x, data.edge_index, data.edge_attr))
            feat = torch.cat(
                [global_mean_pool(x, data.batch), global_max_pool(x, data.batch), data.u],
                dim=-1,
            )
            return self.head_tc(feat).squeeze(-1), self.head_aux(feat)

    class CompactPhysicsGateNet(nn.Module):
        """Lightweight physics calibrator fusing 3D CGCNN signals with experimental composition prior."""

        def __init__(self, hidden_dim: int = 16) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(6, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 2),
            )
            nn.init.constant_(self.net[-1].bias[0], 0.5)
            nn.init.constant_(self.net[-1].bias[1], 0.0)

        def forward(
            self,
            tc_dft: torch.Tensor,
            wlog_scaled: torch.Tensor,
            lamb: torch.Tensor,
            u: torch.Tensor,
            tc_xgb: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            tc_dft_c = torch.clamp(tc_dft, min=0.0)
            tc_xgb_c = torch.clamp(tc_xgb, min=0.0)
            inp = torch.stack(
                [tc_dft_c / 20.0, wlog_scaled, lamb, u[:, 0], u[:, 1], tc_xgb_c / 30.0],
                dim=-1,
            )
            out = self.net(inp)
            gate = torch.sigmoid(out[:, 0])
            res = out[:, 1] * 3.0
            tc_cal = torch.clamp(gate * tc_xgb_c + (1.0 - gate) * tc_dft_c + res, min=0.0)
            return tc_cal, gate, res

else:

    CGCNNSuperconNet = None  # type: ignore[misc,assignment]
    CompactPhysicsGateNet = None  # type: ignore[misc,assignment]
