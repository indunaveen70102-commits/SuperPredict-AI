"""Download and verify genuine public superconductivity datasets.

Datasets:
1. Stanev et al. (2018) SuperCon Experimental Dataset (`Supercon_data.csv`):
   16,414 experimental superconductivity records from the NIMS SuperCon database,
   including non-superconducting measurements (Tc = 0 K).
   Reference: V. Stanev et al., npj Computational Materials 4, 29 (2018).
   Source: https://github.com/vstanev1/Supercon
2. NIST JARVIS-SuperconDB (`supercon_3d`, Choudhary & Garrity 2022):
   1,058 3D crystal structures with DFT electron-phonon Tc values for CGCNN.
   Reference: K. Choudhary & K. Garrity, npj Computational Materials 8, 244 (2022).
   Source: https://figshare.com/articles/dataset/JARVIS-SuperconDB/21370572
"""

from __future__ import annotations

import zipfile
from pathlib import Path
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"

STANEV_SUPERCON_URL = "https://raw.githubusercontent.com/vstanev1/Supercon/master/Supercon_data.csv"
JARVIS_SUPERCON_URL = "https://ndownloader.figshare.com/files/38307921"


def download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    """Download a file via streaming HTTP GET."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}", flush=True)
    resp = requests.get(
        url,
        stream=True,
        timeout=timeout,
        headers={"User-Agent": "SuperPredictAI/1.0"},
    )
    resp.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
    print(f"Saved {dest} ({dest.stat().st_size:,} bytes)", flush=True)
    return dest


def fetch_stanev_supercon() -> Path:
    """Download Stanev et al. (2018) NIMS SuperCon CSV."""
    csv_path = DATA_RAW_DIR / "Supercon_data.csv"
    if csv_path.exists() and csv_path.stat().st_size > 200_000:
        print(f"Found existing {csv_path}", flush=True)
        return csv_path
    return download_file(STANEV_SUPERCON_URL, csv_path, timeout=60)


def fetch_jarvis_supercon() -> Path:
    """Download and extract JARVIS-SuperconDB (supercon_3d) JSON."""
    json_files = list(DATA_RAW_DIR.glob("jarvis_epc_data*.json"))
    if json_files:
        print(f"Found existing {json_files[0]}", flush=True)
        return json_files[0]

    zip_path = DATA_RAW_DIR / "jarvis_epc_data_figshare_1058.json.zip"
    download_file(JARVIS_SUPERCON_URL, zip_path, timeout=120)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_RAW_DIR)
    json_files = list(DATA_RAW_DIR.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"JSON file not found after extracting {zip_path}")
    print(f"Extracted {json_files[0]} ({json_files[0].stat().st_size:,} bytes)", flush=True)
    return json_files[0]


if __name__ == "__main__":
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    supercon_path = fetch_stanev_supercon()
    jarvis_path = fetch_jarvis_supercon()
    print(f"SuperCon CSV: {supercon_path}")
    print(f"JARVIS SuperconDB JSON: {jarvis_path}")
