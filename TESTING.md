# Testing & Validation Documentation — SUPERPREDICT AI

## 1. Automated Test Suite (`tests/test_app.py`)

Run all automated tests using:

```powershell
.\venv\Scripts\python.exe -m pytest tests\test_app.py -v
```

### Automated Test Coverage (22 / 22 Passed)

| Test Case | Endpoint / Module | Expected Behavior | Status |
|---|---|---|---|
| Homepage direct access (no auth) | `GET /` | HTTP 200, no login/signup forms, all 10 modules present | Passed |
| Health check | `GET /health` | HTTP 200, `xgboost_formula: "ready"`, `cgcnn_cif: "ready"` | Passed |
| Valid formulas (`MgB2`, `YBa2Cu3O7`, `Nb3Sn`, `La1.85Sr0.15CuO4`) | `POST /predict` | HTTP 200, elements parsed, `Tc_C = Tc_K - 273.15`, uncertainty & analysis returned | Passed |
| Model-pipeline equivalence | `POST /predict` vs `joblib` pipeline | API output matches direct `SimpleImputer -> StandardScaler -> XGBRegressor` output | Passed |
| Consecutive predictions | `POST /predict` | 3 back-to-back calls return distinct trained predictions | Passed |
| Empty & whitespace inputs (`""`, `"   "`) | `POST /predict` | HTTP 400 with meaningful error message | Passed |
| Invalid syntax (`12345`, `@@@###`, `Mg(B2`, `Fe0O3`) | `POST /predict` | HTTP 400 `invalid_input` | Passed |
| Unsupported elements (`OgO2`, `Fl`, `X2O3`) | `POST /predict` | HTTP 400 rejecting `Z > 103` or dummy species | Passed |
| Missing model file | `POST /predict` | HTTP 503 `prediction_status: "unavailable"` (no fake numbers) | Passed |
| Missing/corrupt descriptor schema | `POST /predict` | HTTP 500 clean JSON error (no stack trace leaked) | Passed |
| Model performance metadata | `GET /model-performance` | Returns project-reported benchmarks & reproduced test metrics | Passed |
| CGCNN CIF prediction (`MgB2.cif`) & invalid CIF | `POST /predict-cif` | HTTP 200 on valid CIF; HTTP 400 on malformed CIF | Passed |
| Missing CGCNN checkpoint | `POST /predict-cif` | HTTP 503 `prediction_status: "unavailable"` | Passed |

---

## 2. Live Browser & Deployment Verification

Verified both locally (`http://127.0.0.1:5080`) and over the live public HTTPS deployment (`https://learners-bennett-census-interim.trycloudflare.com`) across desktop (`1280×800`) and mobile (`390×844`) viewports with 0 JS console errors:

- **Start Prediction button:** Scrolls smoothly to `#predict` and focuses formula input.
- **`YBa2Cu3O7` (XGBoost):** Predicted **85.96 K** (`-187.19 °C`), `± 7.30 K` (80% conformal interval `[78.66 K, 93.26 K]`), classified **Above 77 K (HTS Regime)**.
- **`MgB2` (XGBoost):** Predicted **36.72 K** (`-236.43 °C`), classified **Below 77 K (Cryogenic)**.
- **`Nb3Sn` (XGBoost, verified on mobile & HTTPS):** Predicted **16.69 K** (`-256.46 °C`), classified **Below 77 K (Cryogenic)**.
- **`MgB2.cif` (CGCNN / PyTorch Geometric):** Predicted **37.30 K** (`-235.85 °C`), space group `P6/mmm`, 3 sites, 36 graph edges.
- **Invalid formula (`@@@`) & Clear Input:** Input cleared properly; `@@@` returned HTTP 400 with inline error alert.
- **Mobile (`390×844`):** Zero horizontal page overflow (`body` 375 px), internal table scrolling inside `.table-wrap`, and responsive Chart.js canvases.
