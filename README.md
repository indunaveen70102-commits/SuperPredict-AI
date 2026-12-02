# SUPERPREDICT AI

**Predict. Analyse. Discover.**

**AI-Powered Prediction of Critical Temperatures (*T<sub>c</sub>*) in Superconducting Materials**

SuperPredict AI is an open-access Chemistry + Artificial Intelligence & Machine Learning web platform. Visitors can immediately explore superconductivity concepts, enter inorganic chemical formulas or 3D crystal structures (`.cif`), receive genuine machine learning predictions of critical temperature (*T<sub>c</sub>*), compare results against the 77 K boiling point of liquid nitrogen, and inspect both project-reported benchmarks and locally reproduced model metrics — with **no login, signup, or personal information required**.

---

## Features & Modules

1. **Home Dashboard**: Project overview, superconductivity introduction, ML in materials discovery, custom scientific SVG illustration, and direct **Start Prediction** navigation.
2. **About Superconductivity**: Accessible BTech-level explanations of superconductivity, zero resistance, *T<sub>c</sub>*, the Meissner effect, LTS vs. HTS, and room-temperature superconductivity.
3. **How SuperPredict AI Works**: 6-step pipeline flowchart from Chemical Formula Input → Pymatgen Parsing → Matminer Magpie Feature Extraction → XGBoost ML → *T<sub>c</sub>* Prediction → Scientific Interpretation.
4. **Chemical Formula Prediction**: Interactive form with validation, example chips (`MgB2`, `YBa2Cu3O7`, `Nb3Sn`), loading states, meaningful errors, and an advanced **3D Crystal Structure (CGCNN / CIF)** mode.
5. **Prediction Results**: Displays identified elements, *T<sub>c</sub>* in Kelvin & Celsius, model name, split-conformal 80% uncertainty interval (when supported), short interpretation, and a Chart.js comparison against 77 K liquid nitrogen.
6. **Genuine AI/ML Models**:
   - **Primary**: `XGBoost Regressor` inside a `Scikit-Learn` preprocessing pipeline (`SimpleImputer` + `StandardScaler`) over 132 Matminer Magpie descriptors.
   - **Baseline**: `RandomForestRegressor` evaluated on the identical split.
   - **Advanced**: `CGCNN` (`torch_geometric.nn.CGConv`) trained on 3D crystal graphs parsed from CIF files.
7. **Model Performance & Validation**: Separate comparison tables and interactive Chart.js bar charts distinguishing **project-reported benchmark values** from **locally reproduced test-set metrics**.
8. **Post-Prediction Scientific Analysis**: 6-card explanation covering physical meaning, 77 K threshold, chemical interest, ML contribution, descriptors used, and experimental limitations.
9. **Chemistry & Materials Science**: Composition families, crystal motifs, chemical bonding, and computational materials discovery.
10. **Final Scientific Conclusion & References**: Overall synthesis and academic citations.

---

## Datasets & Validation

1. **Stanev et al. (2018) NIMS SuperCon Experimental Dataset (`Supercon_data.csv`)**
   - 16,414 experimental chemical compositions and measured *T<sub>c</sub>* values (0 K – 143 K), including non-superconducting records (*T<sub>c</sub>* = 0 K).
   - **Data Leakage Prevention**: Parsed with `pymatgen.core.Composition` and deduplicated by canonical `reduced_formula` (median *T<sub>c</sub>*) yielding 16,062 unique compositions prior to an 85% train+calibration / 15% held-out test split (2,410 test compounds).
   - Source: `https://github.com/vstanev1/Supercon` (V. Stanev et al., *npj Computational Materials* 4, 29, 2018).

2. **NIST JARVIS-SuperconDB (`supercon_3d`)**
   - 1,058 3D crystal structures with DFT electron-phonon coupling and McMillan-Allen-Dynes *T<sub>c</sub>* values used to train the PyTorch Geometric CGCNN model.
   - Source: `https://figshare.com/articles/dataset/JARVIS-SuperconDB/21370572` (K. Choudhary & K. Garrity, *npj Computational Materials* 8, 244, 2022).

---

## Project Structure

```text
superpredict-ai/
├── app.py                     # Flask server & REST API (/predict, /predict-cif, /model-performance, /health)
├── ml/
│   ├── descriptors.py         # Shared Pymatgen validation & 132 Matminer Magpie feature extraction
│   ├── download_data.py       # Downloads Stanev SuperCon & JARVIS-SuperconDB datasets
│   ├── train_model.py         # Trains Random Forest & XGBoost pipelines + conformal calibration
│   ├── cgcnn_model.py         # PyTorch Geometric CGCNN architecture & CIF crystal graph builder
│   ├── train_cgcnn.py         # Trains CGCNN on JARVIS-SuperconDB & exports sample CIFs
│   └── predictor.py           # Cached inference engine & scientific analysis generator
├── models/
│   ├── xgb_supercon_pipeline.joblib
│   ├── cgcnn_supercon.pt
│   └── model_metrics.json
├── data/
│   └── sample_cifs/           # MgB2.cif, Nb3Sn.cif, V3Si.cif, NbN.cif
├── templates/index.html
├── static/
│   ├── css/styles.css
│   └── js/app.js
├── tests/test_app.py          # Pytest integration & validation test suite
├── requirements.txt
├── Dockerfile
├── Procfile
├── render.yaml
├── DEPLOYMENT.md
└── TESTING.md
```

---

## Local Installation & Running

```bash
# 1. Create and activate Python 3.11+ virtual environment
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS/Linux:
# source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Re-download datasets & retrain models from scratch
python ml/download_data.py
python ml/train_model.py
python ml/train_cgcnn.py

# 4. Run tests
pytest -v

# 5. Start the web server
python app.py
# Or using Waitress on Windows:
# python -m waitress --host=127.0.0.1 --port=5000 app:app
```

Open `http://127.0.0.1:5000` in any browser.

---

## API Endpoints

- `GET /` — Serves the SuperPredict AI web application.
- `GET /health` — Reports server and model readiness (`xgboost_formula`, `cgcnn_cif`).
- `POST /predict` — JSON `{"formula": "YBa2Cu3O7"}` → returns parsed elements, predicted *T<sub>c</sub>* (K & °C), conformal uncertainty, 77 K comparison, and scientific analysis.
- `POST /predict-cif` — JSON `{"cif_content": "..."}` or multipart `.cif` file upload → returns CGCNN 3D crystal structure *T<sub>c</sub>* estimate.
- `GET /model-performance` — Returns project-reported benchmarks and locally reproduced evaluation metrics.
- `GET /sample-cifs` & `GET /sample-cifs/<name>` — Lists and retrieves sample `.cif` crystal structures.

---

## Scientific References

1. V. Stanev et al., *npj Computational Materials* **4**, 29 (2018).
2. K. Hamidieh, *Computational Materials Science* **154**, 346–354 (2018).
3. L. Ward et al., *npj Computational Materials* **2**, 16028 (2016).
4. S. P. Ong et al., *Computational Materials Science* **68**, 314–319 (2013).
5. T. Xie & J. C. Grossman, *Physical Review Letters* **120**, 145301 (2018).
6. K. Choudhary & K. Garrity, *npj Computational Materials* **8**, 244 (2022).
