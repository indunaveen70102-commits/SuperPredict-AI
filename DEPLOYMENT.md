# Deployment Guide — SUPERPREDICT AI

SuperPredict AI is packaged as a unified Flask + WSGI application (`app.py`) serving both the frontend UI and the REST prediction API (`/predict`, `/predict-cif`, `/model-performance`, `/health`) from the same origin, with trained model artifacts (`models/xgb_supercon_pipeline.joblib` and `models/cgcnn_supercon.pt`) bundled cleanly.

---

## Option 1: Free Persistent Cloud Hosting on Render (Recommended)

A ready-to-use `render.yaml` and `Procfile` are included in the repository root.

1. Push the `superpredict-ai` project folder to a GitHub repository.
2. Sign in to [Render](https://render.com) (free tier available, no credit card required for free web services).
3. Click **New +** → **Blueprint** (or **Web Service**) and connect your repository.
4. Render automatically reads `render.yaml`:
   - **Build Command:** `pip install -r requirements.txt && pip install gunicorn`
   - **Start Command:** `gunicorn --bind 0.0.0.0:$PORT --workers 2 --timeout 120 app:app`
   - **Health Check Path:** `/health`
5. Once deployed, Render provides a permanent `https://superpredict-ai.onrender.com` HTTPS URL accessible from laptops and smartphones.

> **Memory Note for Free Tier (512 MB RAM):** On Render's 512 MB free tier, if PyTorch + XGBoost exceeds 512 MB during simultaneous loading, use `requirements-formula.txt` or `--workers 1` (`gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 app:app`) so only the formula XGBoost model loads cleanly under 512 MB, or deploy on Hugging Face Spaces (16 GB RAM free!).

---

## Option 2: Free Persistent Cloud Hosting on Hugging Face Spaces (16 GB RAM Free)

A production `Dockerfile` configured for port `7860` is included in the repository root.

1. Create a free account at [Hugging Face](https://huggingface.co) and click **New Space**.
2. Choose **Space SDK: Docker** (Blank template) and **Free CPU Basic (2 vCPU, 16 GB RAM)**.
3. Upload all project files (or push via `git`), ensuring `models/xgb_supercon_pipeline.joblib`, `models/cgcnn_supercon.pt`, and `models/model_metrics.json` are included (use Git LFS for binary `.joblib` / `.pt` files if needed).
4. Hugging Face Spaces builds the `Dockerfile` and exposes your app at a permanent public HTTPS URL: `https://<username>-superpredict-ai.hf.space`.

---

## Option 3: Instant Public HTTPS URL from Local Machine (Zero Account Needed)

To expose your locally running SuperPredict AI server over HTTPS immediately for a live college demonstration (from mobile or another laptop):

1. Start the local Waitress WSGI server:
   ```powershell
   .\venv\Scripts\python.exe -m waitress --host=127.0.0.1 --port=5000 app:app
   ```
2. In a second terminal, open a Cloudflare Quick Tunnel (or OpenSSH tunnel):
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:5000
   ```
   *(Or via OpenSSH: `ssh -R 80:127.0.0.1:5000 nokey@localhost.run`)*
3. Copy the generated `https://...` URL and open it on any mobile or laptop browser. Note that local tunnels remain live only while your local machine and server process stay running.

---

## Post-Deployment Verification Checklist

1. `GET https://<your-url>/health` returns HTTP `200` with `"xgboost_formula": "ready"`.
2. `GET https://<your-url>/model-performance` returns HTTP `200` with benchmark and reproduced metrics.
3. `POST https://<your-url>/predict` with `{"formula": "YBa2Cu3O7"}` returns HTTP `200` with valid *T<sub>c</sub>* in Kelvin & Celsius.
4. Homepage loads directly without any login wall on desktop and mobile viewports.
