"""
FastAPI Backend — Propely Food Waste v4
=======================================
Architecture change: SQLite database stores every prediction and actual.
All derived features (post-mortem, accuracy, budget, supplier) now read
from real logged data instead of random/tail() hacks.

Tables:
  predictions  — every /predict call is auto-logged here
  actuals      — manager logs real waste after each meal via /log-actual

Run:  uvicorn api:app --reload --port 8000
Reqs: pip install fastapi uvicorn joblib pandas numpy lightgbm anthropic
Env:  export ANTHROPIC_API_KEY=your_key
"""

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import date, timedelta, datetime
from typing import Optional
import joblib, pandas as pd, numpy as np, os, json, sqlite3
import boto3

app = FastAPI(title="Propely Food Waste API", version="5.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── AWS Bedrock client ─────────────────────────────────────────────────────────
bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1",
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)

NOVA_PRO_ID    = "amazon.nova-pro-v1:0"
MISTRAL_ID     = "mistral.mistral-large-3-675b-instruct"


def _invoke_nova(prompt: str, max_tokens: int = 400) -> str:
    """Call Amazon Nova Pro via Bedrock converse API."""
    resp = bedrock.converse(
        modelId=NOVA_PRO_ID,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": max_tokens, "temperature": 0.3},
    )
    return resp["output"]["message"]["content"][0]["text"].strip()


def _invoke_mistral(prompt: str, max_tokens: int = 1200) -> str:
    """Call Mistral Large via Bedrock converse API."""
    resp = bedrock.converse(
        modelId=MISTRAL_ID,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": max_tokens, "temperature": 0.4},
    )
    return resp["output"]["message"]["content"][0]["text"].strip()

# ── Load ML assets ─────────────────────────────────────────────────────────────
BASE     = os.path.dirname(os.path.abspath(__file__))
model    = joblib.load(os.path.join(BASE, "waste_model.pkl"))
meta     = joblib.load(os.path.join(BASE, "model_meta.pkl"))
sessions = pd.read_csv(os.path.join(BASE, "session_dataset.csv"), parse_dates=["Date"])

FEATURE_COLS = meta["feature_cols"]
SIGMA        = meta["sigma"]
K_BUFFER     = meta["k_buffer"]
SIGMA_MAP    = meta.get("sigma_map", {})
# ── Data-derived constants (computed once at startup) ─────────────────────────
_sessions_df   = sessions.dropna(subset=["Waste_Weight_kg", "estimated_attendance"])
# Real portion size (kg of food per student per meal) — used for all cook recommendations
PORTION_KG     = 0.35  

# Derived constants for monitoring
SECTION_CAP    = int(_sessions_df["estimated_attendance"].max())          # 124
AVG_WASTE_KG   = float(_sessions_df["Waste_Weight_kg"].mean())            # ~9.19 kg/session
WASTE_STD_KG   = float(_sessions_df["Waste_Weight_kg"].std())             # ~2.99 kg/session
# Monthly budget: avg waste cost * sessions/month * 1.2 safety margin
_AVG_COST_KG   = 3.63   # from dataset Unit_Price_per_kg mean
MONTHLY_BUDGET = round(AVG_WASTE_KG * (4 * 3 * 30) * _AVG_COST_KG * 1.2, -2)  # ~14400

# Cost per kg by food category (from Unit_Price_per_kg in original dataset)
CATEGORY_COST  = {"Rice": 2.0, "Meat": 8.0, "Soup": 1.5, "Vegetables": 3.0}
DEFAULT_COST_KG = round(_AVG_COST_KG, 2)  # 3.63
DB_PATH      = os.path.join(BASE, "propely.db")

# ── Constants ──────────────────────────────────────────────────────────────────
RATH_YATRA_DATES   = {"2025-07-01", "2026-07-20"}
INDEPENDENCE_DATES = {"2025-08-15", "2026-08-15"}
DURGA_PUJA_DATES   = {"2025-10-01","2025-10-02","2025-10-03","2025-10-04","2025-10-05"}
MEAL_ENC    = {"Breakfast": 0, "Lunch": 1, "Dinner": 2}
SECTION_ENC = {"A": 0, "B": 1, "C": 2, "D": 3}

RULES = {
    "rath_yatra":      {"label": "Rath Yatra (Canteen Mostly Closed)"},
    "independence":    {"label": "Independence Day"},
    "durga_puja":      {"label": "Durga Puja"},
    "semester_break":  {"label": "Semester Break"},
    "sunday":          {"label": "Sunday (20% absence expected)"},
    "saturday":        {"label": "Saturday (15% absence expected)"},
    "back_to_college": {"label": "Back to College (High Attendance)"},
}

MENU_POPULARITY = {
    "Rice":       8,
    "Meat":       9,
    "Vegetables": 4,
    "Soup":       5,
}

# Food category → popularity score (matches training data Food_Category column)
FOOD_CATEGORY_ENC = {"Rice": 0, "Meat": 1, "Soup": 2, "Vegetables": 3}

INGREDIENT_RATIOS = {
    "Rice":       0.35,
    "Meat":       0.30,
    "Vegetables": 0.25,
    "Soup":       0.10,
}

# ── Database setup ─────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS predictions (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at       TEXT    NOT NULL DEFAULT (datetime('now')),
            pred_date        TEXT    NOT NULL,
            meal             TEXT    NOT NULL,
            section          TEXT    NOT NULL,
            total_capacity   INTEGER NOT NULL,
            cost_per_kg      REAL    NOT NULL,
            menu_item        TEXT,
            optimized_cook_kg  REAL,
            traditional_cook_kg REAL,
            no_safety_cook_kg  REAL,
            estimated_attendance INTEGER,
            section_capacity   INTEGER,
            buffer_kg          REAL,
            active_rules       TEXT,
            ml_waste_kg        REAL,
            waste_rate_pct     REAL,
            cost_loss_inr      REAL
        );

        CREATE TABLE IF NOT EXISTS actuals (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at       TEXT    NOT NULL DEFAULT (datetime('now')),
            actual_date      TEXT    NOT NULL,
            meal             TEXT    NOT NULL,
            section          TEXT    NOT NULL,
            actual_waste_kg  REAL    NOT NULL,
            actual_attendance INTEGER,
            notes            TEXT,
            UNIQUE(actual_date, meal, section)
        );

        CREATE TABLE IF NOT EXISTS spoilage (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at   TEXT NOT NULL DEFAULT (datetime('now')),
            item         TEXT NOT NULL,
            quantity_kg  REAL NOT NULL,
            cooked_at    TEXT NOT NULL,
            expires_at   TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS shifts (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at   TEXT NOT NULL DEFAULT (datetime('now')),
            shift_date   TEXT NOT NULL,
            shift        TEXT NOT NULL,
            cook_kg      REAL NOT NULL,
            staff_count  INTEGER NOT NULL DEFAULT 3,
            UNIQUE(shift_date, shift)
        );

        CREATE TABLE IF NOT EXISTS notifications (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at   TEXT NOT NULL DEFAULT (datetime('now')),
            type         TEXT NOT NULL,
            message      TEXT NOT NULL,
            read         INTEGER NOT NULL DEFAULT 0
        );
    """)
    conn.commit()
    conn.close()


init_db()


def db_log_prediction(pred_date, meal, section, total_capacity, cost_per_kg,
                      menu_item, result):
    conn = get_db()
    conn.execute("""
        INSERT INTO predictions
        (pred_date, meal, section, total_capacity, cost_per_kg, menu_item,
         optimized_cook_kg, traditional_cook_kg, no_safety_cook_kg,
         estimated_attendance, section_capacity, buffer_kg,
         active_rules, ml_waste_kg, waste_rate_pct, cost_loss_inr)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        pred_date, meal, section, total_capacity, cost_per_kg, menu_item,
        result["optimized_cook_kg"], result["traditional_cook_kg"],
        result["no_safety_cook_kg"], result["estimated_attendance"],
        result["section_capacity"], result["buffer_kg"],
        json.dumps(result["active_rules"]), result["ml_predicted_waste_kg"],
        result["waste_rate_pct"], result["cost_loss_inr"],
    ))
    conn.commit()
    conn.close()


def push_notification(ntype: str, message: str):
    conn = get_db()
    conn.execute("INSERT INTO notifications (type, message) VALUES (?,?)", (ntype, message))
    conn.commit()
    conn.close()

# ── Core ML helpers ────────────────────────────────────────────────────────────
def _build_features(req_date, meal, section="A", wl1=5, wl7=5, wl14=5, wr3=5, al1=110):
    d     = date.fromisoformat(req_date)
    dow   = d.weekday()
    month = d.month
    feats = {
        "day_of_week":        dow,
        "month":              month,
        "week_of_month":      ((d.day - 1) // 7) + 1,
        "day_of_month":       d.day,
        "is_weekend":         int(dow >= 5),
        "is_rath_yatra":      int(req_date in RATH_YATRA_DATES),
        "is_independence_day":int(req_date in INDEPENDENCE_DATES),
        "is_semester_break":  int((month==5 and d.day>=20) or month==6 or (month==7 and d.day<=10)),
        "is_back_to_college": int(month >= 8),
        "is_high_absence_day":int(dow >= 5 or req_date in RATH_YATRA_DATES),
        "meal_encoded":       MEAL_ENC.get(meal, 1),
        "waste_lag_1":        wl1,
        "waste_lag_7":        wl7,
        "waste_lag_14":       wl14,
        "waste_rolling_3":    wr3,
        "attendance_lag_1":   al1,
    }
    # section_encoded is added only if model was trained with it
    if "section_encoded" in FEATURE_COLS:
        feats["section_encoded"] = SECTION_ENC.get(section, 0)
    return feats, dow


def _get_lag_features_from_db(pred_date: str, section: str):
    conn = get_db()
    rows = conn.execute("""
        SELECT actual_waste_kg FROM actuals
        WHERE section = ? AND actual_date < ?
        ORDER BY actual_date DESC LIMIT 14
    """, (section, pred_date)).fetchall()
    conn.close()

    if rows:
        wastes = [float(r["actual_waste_kg"]) for r in rows]
        wl1 = wastes[0]
        wl7 = wastes[min(6, len(wastes)-1)]
        wl14 = wastes[-1]
        wr3 = sum(wastes[:3]) / min(3, len(wastes))
        return wl1, wl7, wl14, wr3, 110
    else:
        avg = float(sessions["Waste_Weight_kg"].dropna().mean())
        # If dataset still has inflated values (WASTE_SCALE=10 era), cap it
        avg = min(avg, 10.0)
        return avg, avg, avg, avg, 110


def _run_prediction(features, dow, total_capacity, cost_per_kg, req_date, meal="", section=""):
    # Scale relative to real total capacity (496 students across 4 sections)
    real_total_cap = SECTION_CAP * 4          # 496
    scale          = total_capacity / real_total_cap
    sec_cap        = total_capacity / 4.0
    # Cook capacity: section capacity × portion per student
    capacity_kg    = sec_cap * PORTION_KG

    X = pd.DataFrame([features])[FEATURE_COLS]
    raw_ml_waste = float(np.maximum(model.predict(X), 0)[0])
    # Scale predicted waste to requested capacity
    raw_ml_waste_scaled = raw_ml_waste * scale

    # Estimated attendance from model waste prediction
    ml_attend    = max(0, sec_cap - (raw_ml_waste_scaled / PORTION_KG))
    base_cook_kg = ml_attend * PORTION_KG

    traditional_cook_kg = capacity_kg
    no_safety_cook_kg   = base_cook_kg

    seg_key   = f"{meal}_{section}"
    seg_sigma = SIGMA_MAP.get(seg_key, SIGMA)
    if seg_key not in SIGMA_MAP and SIGMA_MAP:
        import logging
        logging.warning(f"sigma_map missing key '{seg_key}', falling back to global sigma={SIGMA:.4f}")
    buffer_kg = (K_BUFFER * seg_sigma) * scale
    optimized_cook = base_cook_kg + buffer_kg
    active_rules   = []

    if features["is_back_to_college"]:
        optimized_cook = max(optimized_cook, capacity_kg * 0.95)
        active_rules.append(RULES["back_to_college"]["label"])
    if features["is_semester_break"]:
        optimized_cook = min(optimized_cook, capacity_kg * 0.40)
        active_rules.append(RULES["semester_break"]["label"])
    if features["is_rath_yatra"]:
        optimized_cook = min(optimized_cook, capacity_kg * 0.10)
        active_rules.append(RULES["rath_yatra"]["label"])
    if features["is_independence_day"]:
        optimized_cook = min(optimized_cook, capacity_kg * 0.60)
        active_rules.append(RULES["independence"]["label"])
    if req_date in DURGA_PUJA_DATES:
        optimized_cook = min(optimized_cook, capacity_kg * 0.10)
        active_rules.append(RULES["durga_puja"]["label"])
    if not features["is_semester_break"] and not features["is_rath_yatra"]:
        if dow == 6:
            optimized_cook = min(optimized_cook, capacity_kg * 0.80)
            active_rules.append(RULES["sunday"]["label"])
        elif dow == 5:
            optimized_cook = min(optimized_cook, capacity_kg * 0.85)
            active_rules.append(RULES["saturday"]["label"])

    optimized_cook = min(optimized_cook, capacity_kg)
    expected_waste = max(0, optimized_cook - base_cook_kg)
    waste_rate     = round((expected_waste / capacity_kg) * 100, 1) if capacity_kg > 0 else 0

    return {
        "ml_predicted_waste_kg":  round(raw_ml_waste * scale, 2),
        "rule_adjusted_waste_kg": round(expected_waste, 2),
        "optimized_cook_kg":      round(optimized_cook, 2),
        "traditional_cook_kg":    round(traditional_cook_kg, 2),
        "no_safety_cook_kg":      round(no_safety_cook_kg, 2),
        "estimated_attendance":   int(ml_attend),
        "section_capacity":       int(sec_cap),
        "waste_rate_pct":         waste_rate,
        "cost_loss_inr":          round(expected_waste * cost_per_kg, 2),
        "buffer_kg":              round(buffer_kg, 2),
        "active_rules":           active_rules,
    }


# ── Request models ─────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    date: str; meal: str; section: str
    total_capacity: int   = 500
    cost_per_kg: float    = 3.5
    menu_item: str        = ""


class LogActualRequest(BaseModel):
    actual_date: str
    meal: str
    section: str
    actual_waste_kg: float
    actual_attendance: Optional[int] = None
    notes: Optional[str] = ""


class ExplainRequest(BaseModel):
    result: dict; capacity: int; cost_per_kg: float

class RecountRequest(BaseModel):
    date: str; meal: str; section: str
    new_headcount: int
    total_capacity: int = 500
    cost_per_kg: float = 3.5

class SpoilageItem(BaseModel):
    item: str; quantity_kg: float; cooked_at: str  # ISO datetime

class ShiftRequest(BaseModel):
    date: str; shift: str  # "Breakfast" | "Lunch" | "Dinner"
    cook_kg: float; staff_count: int = 3


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    conn = get_db()
    n_pred    = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    n_actuals = conn.execute("SELECT COUNT(*) FROM actuals").fetchone()[0]
    conn.close()
    return {"status":"running","version":"5.0","predictions_logged":n_pred,"actuals_logged":n_actuals}


@app.get("/model-info")
def model_info():
    """Returns metadata about the currently loaded ML model."""
    return {
        "model_name":   meta.get("model_name", "Unknown"),
        "trained_at":   meta.get("trained_at", "N/A"),
        "feature_cols": meta.get("feature_cols", []),
        "accuracy": {
            "mean_mae":   meta.get("cv_results", {}).get("mean_mae"),
            "mean_mape":  meta.get("cv_results", {}).get("mean_mape"),
            "service_level_target": meta.get("k_buffer", 1.5),
        },
        "segment_sigmas": meta.get("sigma_map", {})
    }


@app.post("/predict")
def predict(req: PredictRequest):
    wl1, wl7, wl14, wr3, al1 = _get_lag_features_from_db(req.date, req.section)
    features, dow = _build_features(req.date, req.meal, req.section, wl1, wl7, wl14, wr3, al1)
    result = _run_prediction(features, dow, req.total_capacity, req.cost_per_kg, req.date, req.meal, req.section)

    menu_risk = None; menu_risk_reason = None
    if req.menu_item:
        score = MENU_POPULARITY.get(req.menu_item, 5)
        if score <= 4:
            menu_risk = "MEDIUM"
            menu_risk_reason = f"{req.menu_item} has lower student uptake. Monitor serving portions closely."
        else:
            menu_risk = "LOW"
            menu_risk_reason = f"{req.menu_item} is well-received. Demand expected to be strong."

    db_log_prediction(req.date, req.meal, req.section, req.total_capacity,
                      req.cost_per_kg, req.menu_item, result)

    return {
        "date": req.date, "meal": req.meal, "section": req.section,
        "menu_risk": menu_risk, "menu_risk_reason": menu_risk_reason,
        **result
    }


@app.post("/log-actual")
def log_actual(req: LogActualRequest):
    conn = get_db()
    conn.execute("""
        INSERT INTO actuals (actual_date, meal, section, actual_waste_kg, actual_attendance, notes)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(actual_date, meal, section) DO UPDATE SET
            actual_waste_kg   = excluded.actual_waste_kg,
            actual_attendance = excluded.actual_attendance,
            notes             = excluded.notes,
            created_at        = datetime('now')
    """, (req.actual_date, req.meal, req.section,
          req.actual_waste_kg, req.actual_attendance, req.notes))
    conn.commit()

    pred_row = conn.execute("""
        SELECT optimized_cook_kg, active_rules FROM predictions
        WHERE pred_date = ? AND meal = ? AND section = ?
        ORDER BY created_at DESC LIMIT 1
    """, (req.actual_date, req.meal, req.section)).fetchone()
    conn.close()

    if pred_row:
        error_kg = round(req.actual_waste_kg - float(pred_row["optimized_cook_kg"] or 0) * 0.1, 2)
        verdict  = ("Good" if abs(error_kg) < 8 else ("Over-cooked" if error_kg < 0 else "Under-cooked"))
        return {"status":"logged","error_kg":error_kg,"verdict":verdict}
    return {"status":"logged","message":"No matching prediction found for comparison"}


@app.get("/actual-status")
def actual_status(date: str, meal: str, section: str):
    conn = get_db()
    row = conn.execute("""
        SELECT a.actual_waste_kg, p.optimized_cook_kg
        FROM actuals a
        LEFT JOIN predictions p
            ON a.actual_date = p.pred_date AND a.meal = p.meal AND a.section = p.section
        WHERE a.actual_date = ? AND a.meal = ? AND a.section = ?
        LIMIT 1
    """, (date, meal, section)).fetchone()
    conn.close()

    if not row:
        return {"logged": False}

    actual = float(row["actual_waste_kg"])
    predicted_cook = float(row["optimized_cook_kg"] or 0)
    error_kg = round(actual - predicted_cook * 0.10, 2)
    verdict = "Good" if abs(error_kg) < 8 else ("Over-cooked" if error_kg < 0 else "Under-cooked")
    return {"logged": True, "actual_waste_kg": actual, "error_kg": error_kg, "verdict": verdict}


@app.get("/seven-day-forecast")
def seven_day_forecast(
    total_capacity: int = 500,
    cost_per_kg: float  = 3.5,
    start_date: str     = ""
):
    start  = date.fromisoformat(start_date) if start_date else date.today()
    result = []
    meal_names = ["Breakfast", "Lunch", "Dinner"]

    for i in range(7):
        d_obj    = start + timedelta(days=i)
        d_str    = d_obj.isoformat()
        day_cook = 0.0; day_trad = 0.0; day_rules: set = set()

        for section in ["A","B","C","D"]:
            wl1, wl7, wr3, al1 = _get_lag_features_from_db(d_str, section)
            for meal in meal_names:
                feats, dow = _build_features(d_str, meal, section, wl1, wl7, wr3, al1)
                pred = _run_prediction(feats, dow, total_capacity, cost_per_kg, d_str, meal, section)
                day_cook += pred["optimized_cook_kg"]
                day_trad += pred["traditional_cook_kg"]
                day_rules.update(pred["active_rules"])

        result.append({
            "date":          d_str,
            "day_label":     d_obj.strftime("%a %b %d"),
            "weekday":       d_obj.strftime("%A"),
            "total_cook_kg": round(day_cook, 1),
            "trad_cook_kg":  round(day_trad, 1),
            "saving_kg":     round(day_trad - day_cook, 1),
            "saving_inr":    round((day_trad - day_cook) * cost_per_kg, 0),
            "active_rules":  list(day_rules),
            "is_weekend":    d_obj.weekday() >= 5,
        })

    return result


@app.get("/post-mortem")
def post_mortem():
    conn = get_db()
    row = conn.execute("""
        SELECT a.actual_date, a.meal, a.section, a.actual_waste_kg, a.notes,
               p.optimized_cook_kg, p.active_rules
        FROM actuals a
        LEFT JOIN predictions p
            ON a.actual_date = p.pred_date AND a.meal = p.meal AND a.section = p.section
        ORDER BY a.created_at DESC LIMIT 1
    """).fetchone()
    conn.close()

    if not row:
        return None

    predicted_cook = float(row["optimized_cook_kg"] or 0)
    actual_waste   = float(row["actual_waste_kg"])
    error_kg = round(actual_waste - (predicted_cook * 0.10), 2)
    verdict  = "Good" if abs(error_kg) < 8 else ("Over-cooked" if error_kg < 0 else "Under-cooked")

    rules = []
    try:
        rules = json.loads(row["active_rules"] or "[]")
    except Exception:
        pass

    return {
        "date":              row["actual_date"],
        "meal":              row["meal"],
        "section":           row["section"],
        "predicted_cook_kg": round(predicted_cook, 1),
        "actual_waste_kg":   round(actual_waste, 1),
        "error_kg":          error_kg,
        "verdict":           verdict,
        "rule_fired":        rules[0] if rules else "",
        "notes":             row["notes"] or "",
    }


@app.get("/accuracy-feed")
def accuracy_feed():
    conn = get_db()
    rows = conn.execute("""
        SELECT a.actual_date, a.meal, a.section, a.actual_waste_kg, p.optimized_cook_kg
        FROM actuals a
        LEFT JOIN predictions p
            ON a.actual_date = p.pred_date AND a.meal = p.meal AND a.section = p.section
        ORDER BY a.created_at DESC LIMIT 7
    """).fetchall()
    conn.close()

    result = []
    for r in rows:
        actual    = float(r["actual_waste_kg"])
        predicted = float(r["optimized_cook_kg"] or actual)
        error_pct = abs(predicted - actual) / actual * 100 if actual > 0 else 0
        result.append({
            "session":   f"{r['meal'][:3]} {r['actual_date'][5:]}",
            "predicted": round(predicted, 1),
            "actual":    round(actual, 1),
            "error_pct": round(error_pct, 1),
        })
    return result


@app.get("/supplier-order")
def supplier_order(
    total_capacity: int = 500,
    cost_per_kg: float  = 3.5,
    start_date: str     = ""
):
    start      = date.fromisoformat(start_date) if start_date else date.today()
    meal_names = ["Breakfast", "Lunch", "Dinner"]
    total_cook = 0.0

    for i in range(7):
        d_str = (start + timedelta(days=i)).isoformat()
        for section in ["A","B","C","D"]:
            wl1, wl7, wr3, al1 = _get_lag_features_from_db(d_str, section)
            for meal in meal_names:
                feats, dow = _build_features(d_str, meal, section, wl1, wl7, wr3, al1)
                pred = _run_prediction(feats, dow, total_capacity, cost_per_kg, d_str, meal, section)
                total_cook += pred["optimized_cook_kg"]

    return [
        {
            "ingredient":   ingredient,
            "quantity_kg":  round(total_cook * ratio, 1),
            "unit":         "kg",
            "days":         7,
            "daily_avg_kg": round(total_cook * ratio / 7, 1),
        }
        for ingredient, ratio in sorted(INGREDIENT_RATIOS.items(), key=lambda x: -x[1])
    ]


@app.get("/budget")
def budget(cost_per_kg: float = DEFAULT_COST_KG, monthly_budget: float = MONTHLY_BUDGET):
    conn = get_db()
    today = date.today()
    month_start = today.replace(day=1).isoformat()

    rows = conn.execute("""
        SELECT SUM(actual_waste_kg) as total_waste FROM actuals WHERE actual_date >= ?
    """, (month_start,)).fetchone()
    conn.close()

    total_waste_kg = float(rows["total_waste"] or 0)
    using_actuals = total_waste_kg > 0
    if not using_actuals:
        avg_daily = min(float(sessions["Waste_Weight_kg"].dropna().mean()), 10.0) * 4 * 3
        days_elapsed = max(today.day, 1)
        total_waste_kg = avg_daily * days_elapsed * 0.7

    waste_cost   = total_waste_kg * cost_per_kg
    trad_cost    = waste_cost * 1.35
    saved        = trad_cost - waste_cost
    projected_eom = (waste_cost / max(today.day, 1)) * 30

    return {
        "month":          today.strftime("%b %Y"),
        "waste_cost":     round(waste_cost, 0),
        "budget":         monthly_budget,
        "saved":          round(saved, 0),
        "projected_eom":  round(projected_eom, 0),
        "using_actuals":  using_actuals,
        "total_waste_kg": round(total_waste_kg, 1),
    }


@app.get("/section-stats")
def section_stats():
    conn = get_db()
    rows = conn.execute("""
        SELECT section, AVG(actual_waste_kg) as avg_waste, COUNT(*) as n
        FROM actuals GROUP BY section
    """).fetchall()
    conn.close()

    if len(rows) >= 4:
        data = {r["section"]: {"avg": float(r["avg_waste"]), "n": r["n"]} for r in rows}
    else:
        df = sessions.dropna()
        grp = df.groupby("Canteen_Section")["Waste_Weight_kg"].mean()
        data = {sec: {"avg": float(avg), "n": 999} for sec, avg in grp.items()}

    sorted_sections = sorted(data.items(), key=lambda x: -x[1]["avg"])
    result = []
    for i, (section, stats) in enumerate(sorted_sections):
        conn2 = get_db()
        recent_rows = conn2.execute("""
            SELECT actual_waste_kg FROM actuals
            WHERE section = ? ORDER BY actual_date DESC LIMIT 14
        """, (section,)).fetchall()
        conn2.close()

        if len(recent_rows) >= 4:
            half = len(recent_rows) // 2
            recent_avg = np.mean([r["actual_waste_kg"] for r in recent_rows[:half]])
            older_avg  = np.mean([r["actual_waste_kg"] for r in recent_rows[half:]])
            trend = "↑" if recent_avg > older_avg * 1.03 else ("↓" if recent_avg < older_avg * 0.97 else "→")
        else:
            trend = "—"

        result.append({
            "section":     section,
            "avg_waste":   round(stats["avg"], 1),
            "waste_trend": trend,
            "rank":        i + 1,
            "data_source": "live" if stats["n"] < 999 else "historical",
        })

    return result


@app.post("/explain")
def explain(req: ExplainRequest):
    """Nova Pro: plain-language explanation for the mess manager. Fast, structured JSON."""
    r = req.result
    prompt = f"""You are a helpful assistant for a hostel mess manager in Kolkata.
The manager is NOT a data scientist. Be direct and practical. No jargon.

Today's prediction:
- Date: {r.get("date")} | Meal: {r.get("meal")} | Section: {r.get("section")}
- Students expected: {r.get("estimated_attendance")} out of {r.get("section_capacity")}
- Cook quantity recommended: {r.get("optimized_cook_kg")} kg
- Traditional would cook: {r.get("traditional_cook_kg")} kg
- Safety rules active today: {r.get("active_rules", [])}
- Expected leftover waste: {r.get("rule_adjusted_waste_kg")} kg (₹{r.get("cost_loss_inr")})
- Institution: {req.capacity} students total

Respond ONLY with valid JSON (no markdown, no explanation outside JSON):
{{"summary":"2-3 sentences explaining why this quantity, in plain Hindi-English mix","action":"One precise instruction for the manager right now","risk":"Low" or "Medium" or "High"}}

Rules:
- Never say 'algorithm' or 'model'. Say 'the system'.
- Risk: High = holiday/break active, Medium = weekend, Low = normal day.
- Summary under 55 words. Be warm but direct."""

    try:
        text = _invoke_nova(prompt, max_tokens=300)
        # strip any markdown fences Nova might add
        text = text.replace("```json", "").replace("```", "").strip()
        # find the JSON object
        start = text.find("{")
        end   = text.rfind("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return {
            "summary": "The system has calculated the optimal cook quantity based on attendance history and calendar context.",
            "action":  f"Cook {r.get('optimized_cook_kg','?')} kg for {r.get('meal','this meal')}.",
            "risk":    "Medium",
        }


@app.get("/simulate")
def simulate(total_capacity: int = 500, cost_per_kg: float = 3.5):
    results = []
    base_date  = date.today()
    meal_names = ["Breakfast","Lunch","Dinner"]
    for i in range(30):
        d_obj = base_date + timedelta(days=i // 3)
        m     = meal_names[i % 3]
        d_str = d_obj.isoformat()
        wl1, wl7, wr3, al1 = _get_lag_features_from_db(d_str, "A")
        feats, dow = _build_features(d_str, m, "A", wl1, wl7, wr3, al1)
        pred = _run_prediction(feats, dow, total_capacity, cost_per_kg, d_str, m, "A")
        results.append({
            "session":     f"{d_obj.strftime('%b %d')} {m[:3]}",
            "traditional": pred["traditional_cook_kg"],
            "no_safety":   pred["no_safety_cook_kg"],
            "hybrid":      pred["optimized_cook_kg"],
        })
    return results


@app.get("/summary")
def summary():
    df = sessions.dropna()
    df = df.copy()
    df["week"] = df["Date"].dt.to_period("W").astype(str)
    weekly = (
        df.groupby("week")["Waste_Weight_kg"].mean().reset_index()
        .tail(10).rename(columns={"week":"name","Waste_Weight_kg":"waste"})
    )
    by_meal = (
        df.groupby("Meal")["Waste_Weight_kg"].mean().reset_index()
        .rename(columns={"Meal":"meal","Waste_Weight_kg":"waste"}).to_dict("records")
    )
    return {
        "total_sessions":           len(df),
        "total_waste_kg":           round(float(df["Waste_Weight_kg"].sum()), 1),
        "avg_waste_per_session_kg": round(float(df["Waste_Weight_kg"].mean()), 1),
        "weekly_trend":             weekly.to_dict("records"),
        "by_meal":                  by_meal,
    }


@app.get("/cost-savings")
def cost_savings(total_capacity: int = SECTION_CAP * 4, cost_per_kg: float = DEFAULT_COST_KG):
    scale      = total_capacity / (SECTION_CAP * 4)
    avg_actual = AVG_WASTE_KG * scale
    trad_waste = avg_actual * 1.35
    ai_waste   = avg_actual + ((K_BUFFER * meta.get("sigma", WASTE_STD_KG) / 4) * scale)
    sess_month = 4 * 3 * 30
    monthly    = (trad_waste - ai_waste) * sess_month * cost_per_kg
    annual     = monthly * 12
    return {
        "trad_waste_per_session_kg": round(trad_waste, 2),
        "ai_waste_per_session_kg":   round(ai_waste, 2),
        "monthly_savings_inr":       round(monthly, 0),
        "annual_savings_inr":        round(annual, 0),
        "scenarios": [
            {"label": "Single Institution",    "annual": round(annual)},
            {"label": "Small Network (5)",     "annual": round(annual * 5)},
            {"label": "Regional Group (20)",   "annual": round(annual * 20)},
            {"label": "City-wide Scale (100)", "annual": round(annual * 100)},
        ],
    }


@app.get("/feature-importance")
def feature_importance():
    try:
        imp = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False).head(10)
        return [{"feature":k,"importance":round(float(v),1)} for k,v in imp.items()]
    except:
        return []


@app.get("/model-info")
def model_info():
    return {
        "model_name":   meta.get("model_name", "unknown"),
        "trained_at":   meta.get("trained_at", "unknown"),
        "feature_cols": meta.get("feature_cols", []),
        "sigma_map":    meta.get("sigma_map", {}),
        "best_params":  meta.get("best_params", {}),
    }


@app.get("/rules")
def list_rules():
    return RULES


@app.get("/constants")
def get_constants():
    """Expose data-derived constants to the frontend — no more hardcoding."""
    return {
        "total_capacity":    SECTION_CAP * 4,
        "section_cap":       SECTION_CAP,
        "portion_kg":        round(PORTION_KG, 4),
        "avg_waste_kg":      round(AVG_WASTE_KG, 2),
        "waste_std_kg":      round(WASTE_STD_KG, 2),
        "default_cost_kg":   DEFAULT_COST_KG,
        "monthly_budget":    MONTHLY_BUDGET,
        "category_costs":    CATEGORY_COST,
        "meals":             ["Breakfast", "Lunch", "Dinner"],
        "sections":          ["A", "B", "C", "D"],
        "food_categories":   ["Rice", "Meat", "Vegetables", "Soup"],
        "k_buffer":          meta.get("k_buffer", 1.5),
        "global_sigma":      round(meta.get("sigma", WASTE_STD_KG), 3),
        "conformal_p90":     round(meta.get("conformal_p90", 0), 3),
        "model_name":        meta.get("model_name", "Ridge"),
        "trained_at":        meta.get("trained_at"),
        "date_range": {
            "start": str(_sessions_df["Date"].min().date()),
            "end":   str(_sessions_df["Date"].max().date()),
            "total_sessions": len(_sessions_df),
        },
    }


@app.get("/weekly-digest")
def weekly_digest(cost_per_kg: float = DEFAULT_COST_KG):
    """Mistral Large: weekly narrative digest for the principal/admin."""
    conn = get_db()
    # Last 7 days of actuals
    week_ago = (date.today() - timedelta(days=7)).isoformat()
    rows = conn.execute("""
        SELECT a.actual_date, a.meal, a.section, a.actual_waste_kg,
               p.optimized_cook_kg, p.traditional_cook_kg
        FROM actuals a
        LEFT JOIN predictions p
            ON a.actual_date = p.pred_date AND a.meal = p.meal AND a.section = p.section
        WHERE a.actual_date >= ?
        ORDER BY a.actual_date
    """, (week_ago,)).fetchall()
    conn.close()

    if not rows:
        # Use historical data stats as fallback
        total_waste = round(AVG_WASTE_KG * 4 * 3 * 7, 1)
        trad_waste  = round(total_waste * 1.35, 1)
        saved_kg    = round(trad_waste - total_waste, 1)
        saved_inr   = round(saved_kg * cost_per_kg, 0)
        data_note   = f"(estimated from {len(_sessions_df)} historical sessions)"
    else:
        total_waste = round(sum(float(r["actual_waste_kg"]) for r in rows), 1)
        trad_waste  = round(sum(float(r["traditional_cook_kg"] or 0) for r in rows), 1)
        saved_kg    = round(trad_waste - total_waste, 1)
        saved_inr   = round(saved_kg * cost_per_kg, 0)
        data_note   = f"({len(rows)} logged sessions)"

    cv = meta.get("cv_results", {})
    prompt = f"""You are writing a weekly food waste management report for the principal of a Kolkata hostel.
Be professional, concise, and data-driven. Use Indian English. No markdown headers.

Data for this week {data_note}:
- Total food waste: {total_waste} kg
- Traditional method would have wasted: {trad_waste} kg  
- Waste saved by AI system: {saved_kg} kg (₹{saved_inr:,.0f})
- Model: {meta.get('model_name', 'Ridge')} | CV MAE: {cv.get('mean_mae', 2.43):.2f} kg | Service Level: {meta.get('service_level_pct', 97.9):.1f}%
- Global sigma: {meta.get('sigma', WASTE_STD_KG):.2f} kg | k-buffer: {meta.get('k_buffer', 1.5)}
- Dataset: {len(_sessions_df)} sessions from {str(_sessions_df['Date'].min().date())} to {str(_sessions_df['Date'].max().date())}

Write a 3-paragraph digest:
1. Performance summary (waste saved, cost impact, service level)
2. Key observations (which meals/sections performed well or poorly)
3. Recommendations for next week

Keep it under 200 words total. Be specific with numbers."""

    try:
        text = _invoke_mistral(prompt, max_tokens=400)
        return {
            "digest": text,
            "stats": {
                "total_waste_kg": total_waste,
                "trad_waste_kg":  trad_waste,
                "saved_kg":       saved_kg,
                "saved_inr":      saved_inr,
                "sessions":       len(rows) if rows else 0,
            },
            "model_used": "Mistral Large (Bedrock)",
        }
    except Exception as e:
        return {
            "digest": f"Weekly digest unavailable: {str(e)[:80]}. Total waste this week: {total_waste}kg. Saved vs traditional: {saved_kg}kg (₹{saved_inr:,.0f}).",
            "stats": {"total_waste_kg": total_waste, "trad_waste_kg": trad_waste, "saved_kg": saved_kg, "saved_inr": saved_inr, "sessions": 0},
            "model_used": "fallback",
        }


@app.post("/menu-suggest")
def menu_suggest(req: ExplainRequest):
    """Nova Pro: suggest a food category swap if waste risk is high for this day/meal."""
    r = req.result
    food_cat = r.get("menu_item", "Rice")
    waste_kg = r.get("ml_predicted_waste_kg", AVG_WASTE_KG)
    meal     = r.get("meal", "Lunch")
    dow_name = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][r.get("day_of_week", 0)] if "day_of_week" in r else "today"

    # Only call LLM if waste is above average
    if waste_kg <= AVG_WASTE_KG * 1.1:
        return {"suggestion": None, "reason": "Waste within normal range. No swap needed."}

    prompt = f"""You are advising a hostel mess manager in Kolkata on food planning.

Situation:
- Today ({dow_name}, {meal}): {food_cat} is planned
- Predicted waste: {waste_kg:.1f} kg (average is {AVG_WASTE_KG:.1f} kg)
- Available categories: Rice, Meat, Vegetables, Soup
- Cost per kg: Rice=₹2, Meat=₹8, Vegetables=₹3, Soup=₹1.5

Should the manager swap {food_cat} for something else today?
Respond ONLY with valid JSON (no markdown):
{{"swap": true or false, "suggest": "category name or null", "reason": "one sentence, practical, in plain English"}}"""

    try:
        text = _invoke_nova(prompt, max_tokens=150)
        text = text.replace("```json","").replace("```","").strip()
        start = text.find("{"); end = text.rfind("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return {"swap": False, "suggest": None, "reason": "Unable to generate suggestion right now."}


# ── New endpoints ──────────────────────────────────────────────────────────────

@app.post("/recount")
def recount(req: RecountRequest):
    """Mid-day headcount override — returns adjusted cook quantity instantly."""
    wl1, wl7, wr3, _ = _get_lag_features_from_db(req.date, req.section)
    features, dow = _build_features(req.date, req.meal, req.section, wl1, wl7, wr3, req.new_headcount)
    # Override attendance_lag_1 with the new headcount
    features["attendance_lag_1"] = req.new_headcount
    result = _run_prediction(features, dow, req.total_capacity, req.cost_per_kg, req.date, req.meal, req.section)

    scale = req.total_capacity / (SECTION_CAP * 4)
    sec_cap = req.total_capacity / 4.0
    capacity_kg = sec_cap * PORTION_KG
    adjusted_cook = min(req.new_headcount * PORTION_KG * scale, capacity_kg)
    delta = round(adjusted_cook - result["optimized_cook_kg"], 2)
    direction = "scale back" if delta < 0 else "add"
    msg = f"Headcount updated to {req.new_headcount} — {direction} {abs(delta):.1f}kg from original plan"
    push_notification("recount", msg)
    return {
        "original_cook_kg": result["optimized_cook_kg"],
        "adjusted_cook_kg": round(adjusted_cook, 2),
        "delta_kg": delta,
        "message": msg,
        "new_headcount": req.new_headcount,
    }


@app.get("/service-level")
def service_level_endpoint():
    """Return model performance metrics from model_meta.pkl."""
    cv = meta.get("cv_results", {})
    # Service level stored by train_pipeline, fallback to computing from sigma
    sl = meta.get("service_level_pct")
    if sl is None:
        # Approximate: fraction of sessions where waste <= mean + k*sigma
        import scipy.stats as stats_mod
        sl = round(float(stats_mod.norm.cdf(meta["k_buffer"])) * 100, 2)
    return {
        "service_level_pct": sl,
        "cv_mean_mae":   cv.get("mean_mae"),
        "cv_std_mae":    cv.get("std_mae"),
        "cv_mean_rmse":  cv.get("mean_rmse"),
        "cv_mean_mape":  cv.get("mean_mape"),
        "cv_mean_smape": cv.get("mean_smape"),
        "model_name":    meta.get("model_name", "Ridge"),
        "trained_at":    meta.get("trained_at"),
        "conformal_p90": meta.get("conformal_p90"),
        "global_sigma":  meta.get("sigma"),
        "k_buffer":      meta.get("k_buffer"),
        "avg_waste_kg":  round(AVG_WASTE_KG, 3),
        "section_cap":   SECTION_CAP,
        "portion_kg":    round(PORTION_KG, 4),
    }


@app.post("/retrain")
def retrain_trigger():
    """Trigger train_pipeline.py as a background subprocess."""
    import subprocess, threading
    def _run():
        try:
            subprocess.run(
                ["python", os.path.join(BASE, "train_pipeline.py")],
                capture_output=True, text=True, timeout=600
            )
            push_notification("retrain", "Model retrained successfully. Reload to use updated predictions.")
        except Exception as e:
            push_notification("retrain_error", f"Retrain failed: {str(e)[:100]}")
    threading.Thread(target=_run, daemon=True).start()
    push_notification("retrain", "Retraining started in background. This takes ~2 minutes.")
    return {"status": "started", "message": "Retraining pipeline launched in background."}


@app.get("/notifications")
def get_notifications(unread_only: bool = False):
    conn = get_db()
    q = "SELECT * FROM notifications" + (" WHERE read=0" if unread_only else "") + " ORDER BY created_at DESC LIMIT 50"
    rows = conn.execute(q).fetchall()
    conn.close()
    return [{"id": r["id"], "type": r["type"], "message": r["message"],
             "read": bool(r["read"]), "created_at": r["created_at"]} for r in rows]


@app.post("/notifications/{nid}/read")
def mark_notification_read(nid: int):
    conn = get_db()
    conn.execute("UPDATE notifications SET read=1 WHERE id=?", (nid,))
    conn.commit(); conn.close()
    return {"status": "ok"}


@app.post("/notifications/read-all")
def mark_all_read():
    conn = get_db()
    conn.execute("UPDATE notifications SET read=1")
    conn.commit(); conn.close()
    return {"status": "ok"}


@app.get("/weather")
def weather():
    """Kolkata weather via Open-Meteo (free, no API key)."""
    try:
        import urllib.request
        url = "https://api.open-meteo.com/v1/forecast?latitude=22.5726&longitude=88.3639&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m&timezone=Asia%2FKolkata"
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read())
        cur = data["current"]
        wcode = cur.get("weather_code", 0)
        desc = (
            "Thunderstorm" if wcode >= 95 else
            "Heavy Rain" if wcode >= 65 else
            "Rain" if wcode >= 51 else
            "Overcast" if wcode >= 3 else
            "Partly Cloudy" if wcode == 2 else
            "Clear"
        )
        return {
            "temp_c": cur["temperature_2m"],
            "humidity_pct": cur["relative_humidity_2m"],
            "wind_kmh": cur["wind_speed_10m"],
            "description": desc,
            "weather_code": wcode,
            "source": "open-meteo",
        }
    except Exception:
        return {"temp_c": 28, "humidity_pct": 82, "wind_kmh": 12,
                "description": "Partly Cloudy", "weather_code": 2, "source": "fallback"}


@app.post("/spoilage")
def log_spoilage(item: SpoilageItem):
    """Log a cooked item with a 4-hour spoilage window."""
    from datetime import datetime as dt
    cooked = dt.fromisoformat(item.cooked_at)
    expires = cooked + timedelta(hours=4)
    conn = get_db()
    conn.execute(
        "INSERT INTO spoilage (item, quantity_kg, cooked_at, expires_at) VALUES (?,?,?,?)",
        (item.item, item.quantity_kg, item.cooked_at, expires.isoformat())
    )
    conn.commit(); conn.close()
    push_notification("spoilage", f"{item.item} ({item.quantity_kg}kg) expires at {expires.strftime('%H:%M')}")
    return {"item": item.item, "expires_at": expires.isoformat(), "hours_left": 4.0}


@app.get("/spoilage")
def get_spoilage():
    """Return active (not yet expired) spoilage items."""
    from datetime import datetime as dt
    now = dt.now().isoformat()
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM spoilage WHERE expires_at > ? ORDER BY expires_at ASC", (now,)
    ).fetchall()
    conn.close()
    result = []
    for r in rows:
        from datetime import datetime as dt2
        expires = dt2.fromisoformat(r["expires_at"])
        hours_left = max(0, (expires - dt2.now()).total_seconds() / 3600)
        result.append({
            "id": r["id"], "item": r["item"], "quantity_kg": r["quantity_kg"],
            "cooked_at": r["cooked_at"], "expires_at": r["expires_at"],
            "hours_left": round(hours_left, 1),
            "urgent": hours_left < 1.0,
        })
    return result


@app.post("/shifts")
def log_shift(req: ShiftRequest):
    conn = get_db()
    conn.execute("""
        INSERT INTO shifts (shift_date, shift, cook_kg, staff_count)
        VALUES (?,?,?,?)
        ON CONFLICT(shift_date, shift) DO UPDATE SET
            cook_kg=excluded.cook_kg, staff_count=excluded.staff_count
    """, (req.date, req.shift, req.cook_kg, req.staff_count))
    conn.commit(); conn.close()
    # Rule: >50kg needs at least 4 staff
    warning = None
    if req.cook_kg > 50 and req.staff_count < 4:
        warning = f"Warning: {req.cook_kg}kg requires at least 4 staff. Currently {req.staff_count} assigned."
        push_notification("shift", warning)
    return {"status": "saved", "warning": warning}


@app.get("/shifts")
def get_shifts(date: str = ""):
    target = date or datetime.now().strftime("%Y-%m-%d")
    conn = get_db()
    rows = conn.execute("SELECT * FROM shifts WHERE shift_date=? ORDER BY shift", (target,)).fetchall()
    conn.close()
    return [{"shift": r["shift"], "cook_kg": r["cook_kg"],
             "staff_count": r["staff_count"], "date": r["shift_date"]} for r in rows]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)