"""Advanced Crystal Graph Convolutional Neural Network (CGCNN) module for SuperPredict AI.

Provides crystal structure parsing from CIF text using Pymatgen, crystal graph
construction (atomic features + Gaussian-expanded interatomic distance edges), and
a PyTorch CGCNN architecture. Inference only runs when genuinely trained CGCNN
weights exist; otherwise it reports unavailability cleanly without inventing values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Structure

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CGCNN_WEIGHTS = PROJECT_ROOT / "models" / "superpredict_cgcnn.pt"


class CifValidationError(ValueError):
    """Raised when uploaded or pasted CIF crystal structure text is invalid."""


if TORCH_AVAILABLE:

    class CGCNNConvLayer(nn.Module):
        """Crystal Graph Convolutional layer following Xie & Grossman (2018)."""

        def __init__(self, node_dim: int, edge_dim: int) -> None:
            super().__init__()
            self.fc_full = nn.Linear(2 * node_dim + edge_dim, 2 * node_dim)
            self.bn1 = nn.BatchNorm1d(2 * node_dim)
            self.bn2 = nn.BatchNorm1d(node_dim)
            self.sigmoid = nn.Sigmoid()
            self.softplus = nn.Softplus()

        def forward(
            self,
            atom_fea: torch.Tensor,
            nbr_fea: torch.Tensor,
            nbr_fea_idx: torch.Tensor,
        ) -> torch.Tensor:
            n_atoms, n_nbrs = nbr_fea_idx.shape
            atom_nbr_fea = atom_fea[nbr_fea_idx]  # (N, M, node_dim)
            atom_self = atom_fea.unsqueeze(1).expand(n_atoms, n_nbrs, -1)
            total_nbr_fea = torch.cat([atom_self, atom_nbr_fea, nbr_fea], dim=2)
            total_gated = self.bn1(self.fc_full(total_nbr_fea.view(-1, total_nbr_fea.shape[-1]))).view(
                n_atoms, n_nbrs, -1
            )
            nbr_filter, nbr_core = total_gated.chunk(2, dim=2)
            nbr_filter = self.sigmoid(nbr_filter)
            nbr_core = self.softplus(nbr_core)
            nbr_summed = torch.sum(nbr_filter * nbr_core, dim=1)
            return self.softplus(atom_fea + self.bn2(nbr_summed))

    class CrystalGraphConvNet(nn.Module):
        """Crystal Graph Convolutional Neural Network for Tc regression from CIF structures."""

        def __init__(
            self,
            orig_atom_fea_len: int = 4,
            nbr_fea_len: int = 41,
            atom_fea_len: int = 64,
            n_conv: int = 3,
        ) -> None:
            super().__init__()
            self.embedding = nn.Linear(orig_atom_fea_len, atom_fea_len)
            self.convs = nn.ModuleList([CGCNNConvLayer(atom_fea_len, nbr_fea_len) for _ in range(n_conv)])
            self.conv_to_fc = nn.Linear(atom_fea_len, 64)
            self.softplus = nn.Softplus()
            self.fc_out = nn.Linear(64, 1)

        def forward(
            self,
            atom_fea: torch.Tensor,
            nbr_fea: torch.Tensor,
            nbr_fea_idx: torch.Tensor,
        ) -> torch.Tensor:
            h = self.embedding(atom_fea)
            for conv in self.convs:
                h = conv(h, nbr_fea, nbr_fea_idx)
            pooled = torch.mean(h, dim=0, keepdim=True)
            out = self.softplus(self.conv_to_fc(pooled))
            return self.fc_out(out).squeeze()


def parse_cif_to_graph(
    cif_text: str,
    radius: float = 8.0,
    max_num_nbr: int = 12,
) -> dict[str, Any]:
    """Parse CIF text via Pymatgen and construct crystal graph tensors."""
    if not isinstance(cif_text, str) or not cif_text.strip():
        raise CifValidationError("Please provide a valid CIF crystal structure file or text.")

    try:
        structure = Structure.from_str(cif_text, fmt="cif")
    except Exception as exc:
        raise CifValidationError(
            "Could not parse the provided CIF structure. Verify CIF syntax and unit cell parameters."
        ) from exc

    if len(structure) == 0:
        raise CifValidationError("The CIF crystal structure contains no atomic sites.")

    # Node features: atomic number, group, row, Pauling electronegativity (normalized)
    atom_features = []
    for site in structure:
        el = site.specie
        z = float(getattr(el, "Z", 0)) / 100.0
        group = float(getattr(el, "group", 0)) / 18.0
        row = float(getattr(el, "row", 0)) / 7.0
        x = float(getattr(el, "X", 0.0) or 0.0) / 4.0
        atom_features.append([z, group, row, x])

    all_nbrs = structure.get_all_neighbors(radius, include_index=True)
    nbr_fea_idx_list: list[list[int]] = []
    nbr_dists_list: list[list[float]] = []

    for i, nbrs in enumerate(all_nbrs):
        nbrs_sorted = sorted(nbrs, key=lambda x: x[1])[:max_num_nbr]
        if len(nbrs_sorted) < max_num_nbr:
            pad_len = max_num_nbr - len(nbrs_sorted)
            idxs = [n[2] for n in nbrs_sorted] + [i] * pad_len
            dists = [float(n[1]) for n in nbrs_sorted] + [radius + 1.0] * pad_len
        else:
            idxs = [n[2] for n in nbrs_sorted]
            dists = [float(n[1]) for n in nbrs_sorted]
        nbr_fea_idx_list.append(idxs)
        nbr_dists_list.append(dists)

    # Gaussian distance basis expansion (0 to 8 Å, 41 bins)
    centers = np.linspace(0.0, radius, 41)
    gamma = 0.2
    dists_arr = np.array(nbr_dists_list, dtype=np.float32)
    nbr_fea_arr = np.exp(-((dists_arr[..., None] - centers) ** 2) / gamma).astype(np.float32)

    atom_fea_arr = np.array(atom_features, dtype=np.float32)
    nbr_fea_idx_arr = np.array(nbr_fea_idx_list, dtype=np.int64)

    return {
        "formula": structure.composition.reduced_formula,
        "num_sites": len(structure),
        "lattice_abc": [round(float(v), 4) for v in structure.lattice.abc],
        "space_group": structure.get_space_group_info()[0],
        "atom_fea": torch.tensor(atom_fea_arr, dtype=torch.float32) if TORCH_AVAILABLE else atom_fea_arr,
        "nbr_fea": torch.tensor(nbr_fea_arr, dtype=torch.float32) if TORCH_AVAILABLE else nbr_fea_arr,
        "nbr_fea_idx": torch.tensor(nbr_fea_idx_arr, dtype=torch.long) if TORCH_AVAILABLE else nbr_fea_idx_arr,
    }


def predict_from_cif(
    cif_text: str,
    weights_path: Path = DEFAULT_CGCNN_WEIGHTS,
) -> dict[str, Any]:
    """Parse CIF crystal graph and run CGCNN inference only if trained weights exist."""
    graph = parse_cif_to_graph(cif_text)

    if not Path(weights_path).exists() or not TORCH_AVAILABLE:
        return {
            "status": "unavailable",
            "model_name": "CGCNN (Crystal Graph Convolutional Neural Network)",
            "formula": graph["formula"],
            "crystal_summary": {
                "num_sites": graph["num_sites"],
                "lattice_abc": graph["lattice_abc"],
                "space_group": graph["space_group"],
            },
            "message": (
                "CIF crystal graph parsed successfully, but trained CGCNN weights "
                "(models/superpredict_cgcnn.pt) are not deployed because the public SuperCon/UCI "
                "dataset provides chemical compositions without 3D CIF crystal structures. "
                "No fabricated prediction was generated. Use the primary XGBoost formula mode "
                "or supply a trained CGCNN checkpoint."
            ),
        }

    model = CrystalGraphConvNet()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred = float(model(graph["atom_fea"], graph["nbr_fea"], graph["nbr_fea_idx"]).item())
    tc_k = max(0.0, round(pred, 2))
    return {
        "status": "success",
        "model_name": "CGCNN (Crystal Graph Convolutional Neural Network)",
        "formula": graph["formula"],
        "predicted_tc_k": tc_k,
        "predicted_tc_c": round(tc_k - 273.15, 2),
        "crystal_summary": {
            "num_sites": graph["num_sites"],
            "lattice_abc": graph["lattice_abc"],
            "space_group": graph["space_group"],
        },
    }
