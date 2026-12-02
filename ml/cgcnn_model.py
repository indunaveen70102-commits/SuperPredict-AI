"""Genuine Crystal Graph Convolutional Neural Network (CGCNN) using PyTorch Geometric.

Implements crystal structure validation (CIF parsing via Pymatgen), crystal graph
construction with Gaussian distance expansion, and the CGCNN architecture
(Xie & Grossman, Phys. Rev. Lett. 120, 145301, 2018) using `torch_geometric.nn.CGConv`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pymatgen.core import Element, Lattice, Structure

try:
    import torch
    import torch.nn as nn
    from torch_geometric.data import Data
    from torch_geometric.nn import CGConv, global_mean_pool

    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Data = Any  # type: ignore[misc,assignment]
    CGConv = None  # type: ignore[assignment]
    global_mean_pool = None  # type: ignore[assignment]
    TORCH_GEOMETRIC_AVAILABLE = False

NODE_FEATURE_DIM = 9
EDGE_RBF_DIM = 40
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
    """Extract 9 normalized atomic descriptors for a Pymatgen Element."""
    z = float(el.Z)
    group = _safe_float(getattr(el, "group", None), 10.0)
    row = _safe_float(getattr(el, "row", None), 4.0)
    electroneg = _safe_float(getattr(el, "X", None), 1.8)
    mass = _safe_float(getattr(el, "atomic_mass", None), 50.0)
    # covalent_radius may not exist directly on all Element versions; use atomic_radius fallback
    radius = _safe_float(getattr(el, "atomic_radius", None), 1.4)
    # Approximate valence electrons from electronic structure or group
    try:
        val_electrons = sum(el.valence[1] if isinstance(el.valence, tuple) else 0 for _ in [0])
        if val_electrons <= 0:
            val_electrons = min(group, 12.0)
    except Exception:
        val_electrons = min(group, 12.0)
    ie = _safe_float(getattr(el, "ionization_energy", None), 7.5)
    mendeleev = _safe_float(getattr(el, "mendeleev_no", None), 50.0)

    return [
        z / 103.0,
        group / 18.0,
        row / 7.0,
        electroneg / 4.0,
        mass / 250.0,
        radius / 2.5,
        float(val_electrons) / 18.0,
        ie / 25.0,
        mendeleev / 103.0,
    ]


def gaussian_rbf(distances: np.ndarray, d_min: float = 0.0, d_max: float = RADIUS_CUTOFF, n_bins: int = EDGE_RBF_DIM) -> np.ndarray:
    """Expand interatomic distances into a Gaussian radial basis."""
    centers = np.linspace(d_min, d_max, n_bins, dtype=np.float32)
    sigma = 0.25
    diff = distances[:, None] - centers[None, :]
    return np.exp(-(diff ** 2) / (sigma ** 2)).astype(np.float32)


def structure_to_graph(structure: Structure, y_value: float | None = None) -> Data:
    """Convert a Pymatgen Structure into a PyTorch Geometric crystal graph Data object."""
    if not TORCH_GEOMETRIC_AVAILABLE:
        raise RuntimeError(
            "PyTorch and PyTorch Geometric are required for 3D crystal graph construction."
        )
    if len(structure) == 0:
        raise CIFValidationError("Crystal structure contains zero atomic sites.")
    if len(structure) > 500:
        raise CIFValidationError(
            f"Crystal structure has {len(structure)} sites, exceeding the 500-site limit for single-cell inference."
        )

    node_feats: list[list[float]] = []
    for site in structure:
        # Handle disordered sites by taking the majority occupancy species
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
            # Self-loop fallback for isolated site
            src_idx.append(i)
            dst_idx.append(i)
            dists.append(0.0)
        else:
            for nbr in nbrs_sorted:
                src_idx.append(i)
                dst_idx.append(int(nbr.index))
                dists.append(float(nbr.nn_distance))

    x_tensor = torch.tensor(node_feats, dtype=torch.float32)
    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
    edge_attr = torch.tensor(gaussian_rbf(np.array(dists, dtype=np.float32)), dtype=torch.float32)

    data = Data(x=x_tensor, edge_index=edge_index, edge_attr=edge_attr)
    if y_value is not None:
        data.y = torch.tensor([float(y_value)], dtype=torch.float32)
    return data


def parse_cif_to_structure(cif_text: str) -> Structure:
    """Parse and validate CIF file text into a Pymatgen Structure."""
    if not isinstance(cif_text, str) or not cif_text.strip():
        raise CIFValidationError("CIF input is empty. Upload or paste a valid .cif crystal structure file.")
    if len(cif_text) > 1_000_000:
        raise CIFValidationError("CIF file is too large (maximum 1 MB).")
    try:
        structure = Structure.from_str(cif_text, fmt="cif")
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


if TORCH_GEOMETRIC_AVAILABLE:

    class CGCNNSuperconNet(nn.Module):
        """Crystal Graph Convolutional Neural Network for Tc regression."""

        def __init__(
            self,
            node_in_dim: int = NODE_FEATURE_DIM,
            edge_dim: int = EDGE_RBF_DIM,
            hidden_dim: int = 64,
            num_conv: int = 3,
        ) -> None:
            super().__init__()
            self.node_embedding = nn.Sequential(
                nn.Linear(node_in_dim, hidden_dim),
                nn.Softplus(),
            )
            self.convs = nn.ModuleList(
                [
                    CGConv(channels=hidden_dim, dim=edge_dim, aggr="add", batch_norm=True)
                    for _ in range(num_conv)
                ]
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, 32),
                nn.Softplus(),
                nn.Linear(32, 1),
            )

        def forward(self, data: Data) -> torch.Tensor:
            x = self.node_embedding(data.x)
            for conv in self.convs:
                x = x + conv(x, data.edge_index, data.edge_attr)
            pooled = global_mean_pool(x, data.batch)
            out = self.head(pooled)
            return out.squeeze(-1)

else:

    CGCNNSuperconNet = None  # type: ignore[misc,assignment]
