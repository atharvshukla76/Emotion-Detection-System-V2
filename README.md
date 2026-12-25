# Quadra Multimodal Emotion & Sarcasm Recognition — Mental Wellness System V2

Privacy-preserving, offline-first multimodal affective computing & mental wellness recommendation engine built around six SHA-256 verified PyTorch checkpoints (`ControlledProsodyNet`, `MiniXceptionFER`, `RegularizedTextClassifier`, `SpatialTemporalApexLRCN`, `QuadraFusionNet`, and `MustardSarcasmDetector`).

---

## Repository Structure

```
Emotion-Detection-System-V2/
├── recommendation_engine.ipynb      # Main live inference, counselor & recommendation engine
├── app_requirements.txt             # Primary dependencies (ML + FastAPI + Uvicorn + WebSockets)
├── .env.example                     # Environment variable template (copy to .env locally)
├── .gitignore                       # Excludes .env, *.db, .venv/, datasets & PDFs
├── README.md                        # Setup, FastAPI/UI handoff & collaboration guide
├── checkpoints/                     # 6 SHA-256 verified .pth checkpoints + metric figures
├── requirements/
│   └── requirements-freeze.txt      # Exact pinned environment snapshot
└── notebooks/
    ├── training/                    # 6 training notebooks (Audio, Face, Text, Video, Quadra, Sarcasm)
    ├── evaluation/                  # Live Quadra+Sarcasm studio eval & paper visualization notebooks
    └── data_pipeline/               # Data collection, cleaning, audit, splits & preprocessing
```

*(Raw/preprocessed datasets, `.env` secrets, `.venv/`, local `counselor_memory.db`, and project PDFs are intentionally excluded via `.gitignore`.)*

---

## Quick Setup (For FastAPI & UI Development)

```powershell
# 1. Clone the repository
git clone https://github.com/atharvshukla76/Emotion-Detection-System-V2.git
cd Emotion-Detection-System-V2

# 2. Create & activate Python 3.10+ virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies (includes PyTorch, Transformers, FastAPI, Uvicorn, WebSockets)
pip install -r app_requirements.txt

# 4. Create your local environment file (NEVER commit .env!)
copy .env.example .env
```

Open your local `.env` and paste your **YouTube Data API v3 key** (`YOUTUBE_API_KEY=...`, shared privately by the repo owner). Optional cloud LLM keys (`GROQ_API_KEY`, `GEMINI_API_KEY`) can be left blank—the system runs completely offline using embedded `Qwen/Qwen2.5-0.5B-Instruct` (or `Ollama` if running) and in-RAM offline wellness support cards/audio.

> **First Run Note:** On a fresh machine with internet connected, HuggingFace caches `facebook/wav2vec2-base`, `sentence-transformers/all-MiniLM-L6-v2`, `openai/whisper-base.en`, and `Qwen/Qwen2.5-0.5B-Instruct` locally once. Subsequent runs work offline seamlessly.

---

## FastAPI & Frontend Integration Guide

When building modular FastAPI endpoints + UI around `recommendation_engine.ipynb`:

1. **Core Entrypoints (`WellnessRecommender`):**
   - `rec = WellnessRecommender(verify_sha=True, load_hf=True, load_local_chat=True)`
   - **Auth (Password-only, no OTP):** `rec.auth.register(...)`, `rec.auth.login(...)`, `rec.auth.reset_password(...)`
   - **Session Lifecycle:** `rec.start_session(...)` → per-turn `rec.recommend_from_buffers(...)` / `rec.process_turn(...)` → `rec.end_session(...)`
2. **Strict UI Privacy Contract:**
   - Return **only** `result["ui_payload"]` (per turn), `end_result["ui_summary"]` (session close), and `rec.get_public_trajectory(...)` to frontend clients.
   - **Never** expose `internal_diagnostics` or `internal_metrics` (internal emotion labels, stress scores, confidence values, sarcasm flags) to UI endpoints.
3. **Offline / Online Resilience:**
   - Keep `MediaService.recommend(..., include_online="auto")` so FastAPI works cleanly online (YouTube counseling videos + calming music) and offline (`offline_card` + in-RAM audio + `counselor_memory.db` schedule queue) with zero errors.

---

## Team Collaboration Workflow

- **Same Repository (Recommended):** Owner invites collaborator in **Settings → Collaborators**, and both work on feature branches (`git checkout -b feature/fastapi-ui` → Pull Request → `main`).
- **Or Fork Workflow:** Collaborator forks on GitHub and opens Pull Requests back to `atharvshukla76/Emotion-Detection-System-V2`.
- **Never commit `.env`, `*.db`, `.venv/`, or datasets** (protected by `.gitignore`).
