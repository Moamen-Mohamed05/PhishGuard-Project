# PhishGuard — Email Phishing Detection Web Application

PhishGuard is a Python + Streamlit cybersecurity web application that analyzes suspicious email text (and optional URLs) to classify emails as **Phishing** or **Legitimate**, while tracking detection analytics in a local SQLite database.

> **Current Status:** Runs in **DEMO MODE – NOT THE FINAL AI MODEL** using an isolated rule-based heuristic module (`utils/demo_predictor.py`). It is architected so the trained LSTM Deep Learning model can be plugged into `utils/prediction.py` later without changing any UI pages, charts, or database code.

---

## Project Folder Structure

```text
project/
│
├── .streamlit/
│   └── config.toml            # Dark navy Streamlit theme configuration
│
├── assets/
│   └── styles.css             # Custom cybersecurity SaaS styling
│
├── database/
│   ├── .gitkeep               # Keeps database directory tracked in Git
│   └── phishguard.db          # Auto-created SQLite database at runtime
│
├── model/
│   └── README.md              # Instructions for placing the trained LSTM model files
│
├── pages/
│   ├── 1_Email_Analyzer.py    # Email + optional URL inspection page
│   ├── 2_Statistics.py        # Live KPIs, Plotly charts, and recent activity table
│   └── 3_About.py             # Project overview and architecture explanation
│
├── utils/
│   ├── __init__.py
│   ├── database.py            # SQLite connection, schema init, and query helpers
│   ├── demo_predictor.py      # Isolated temporary heuristic predictor (DEMO MODE)
│   ├── prediction.py          # Stable predict_email(email_text) interface + LSTM hook
│   ├── statistics.py          # Dynamic KPI and chart DataFrame builders
│   ├── ui.py                  # Shared UI components, sidebar, and CSS loader
│   └── url_analyzer.py        # Optional heuristic URL risk assessment helper
│
├── app.py                     # Main Streamlit entry point (Home / Overview)
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## Installation

1. Create and activate a Python virtual environment (recommended):

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / EC2:
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Application

Run the Streamlit app from the project root directory:

```bash
streamlit run app.py
```

For deployment on an AWS EC2 instance (without Docker):

```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

---

## How the Demo Predictor Works

- `utils/demo_predictor.py` implements a temporary, deterministic keyword- and pattern-based heuristic (`predict_email(email_text)`).
- It checks for common phishing cues (urgency phrases, account suspension threats, credential/financial lures, raw IP links, shortened URLs, excessive punctuation) and outputs:
  - `prediction`: `"Phishing"` or `"Legitimate"`
  - `confidence`: percentage between `0.0` and `100.0`
  - `explanation`: short summary of matched heuristic cues
  - `is_demo`: `True`
- All UI pages clearly display **DEMO MODE – NOT THE FINAL AI MODEL** whenever the demo engine is active.

---

## How Prediction Results Are Stored & Retrieved

- **Storage (`utils/database.py`):**
  - Automatically creates `database/phishguard.db` and the `predictions` table on startup.
  - After a successful prediction on the **Email Analyzer** page, `save_prediction(...)` records:
    - `id`
    - `prediction` (`Phishing` or `Legitimate`)
    - `confidence`
    - `email_length` (character count only)
    - `url_risk` (`Not Provided`, `Low`, `Medium`, or `High`)
    - `model_mode` (`DEMO` or `LSTM`)
    - `created_at` (timestamp)
  - **Privacy:** Full email text and submitted URL strings are **never** written to SQLite.
- **Retrieval (`utils/statistics.py` & `pages/2_Statistics.py`):**
  - The **Statistics Dashboard** queries the exact same `database/phishguard.db` file via `get_kpi_metrics()`, `get_distribution_df()`, `get_activity_over_time_df()`, and `get_recent_activity_df()`.
  - Empty database states are handled gracefully with zeroed KPIs and a guided message.

---

## Integrating the Real LSTM Model Later

### Files Mohamed Shaker Will Need to Provide

Place the trained model artifacts inside `model/`:
1. Trained `.keras` model file (e.g., `model/phishguard_lstm.keras`).
2. Saved tokenizer file (e.g., `model/tokenizer.pkl` or `model/tokenizer.json`, depending on how it was saved).
3. Exact training configuration details:
   - Text preprocessing steps
   - Tokenizer loading format
   - Sequence `maxlen`, `padding`, and `truncating` parameters
   - Output shape and class label mapping (`Phishing` vs. `Legitimate`)

### Exact File to Modify

Modify **only** `utils/prediction.py`:
1. Implement `_predict_with_lstm_model(email_text)` following the documented checklist inside `utils/prediction.py` (load `.keras` model + tokenizer -> preprocess -> tokenize -> pad -> `model.predict()` -> map output to `Phishing`/`Legitimate` + confidence).
2. Set `USE_REAL_MODEL = True` in `utils/prediction.py`.
3. Add `tensorflow` to `requirements.txt`.

No changes are required in `app.py`, `pages/*.py`, `utils/database.py`, or `utils/statistics.py`.
