"""
ShiftKavach - metrics module.

Answers five questions in code:
  1. WHAT do we measure?            -> METRICS (catalogue) + run_kpis()
  2. HOW do we know it is accurate? -> check_invariants() (engine) + fuzz_safety() (random stress test)
                                       + verify_forecast() (data vs reality)
  3. WHAT is the error budget?      -> SLOS + slo_report()
  4. WHEN do we raise alerts?       -> ALERT_THRESHOLDS + system_alerts() + product_alerts()
  5. WHO uses it and how?           -> see METRICS_SPEC.pdf (personas and usage playbook)

All numbers marked "proposed" are STARTING targets. Re-calibrate them after about 30 days of real use.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

import agent as ag

LOG_PATH = os.environ.get("SK_METRICS_LOG", "metrics_log.jsonl")        # one line per agent run
VERIFY_PATH = os.environ.get("SK_VERIFY_LOG", "verification_log.jsonl")  # one line per forecast check


# =========================================================================
# 1. WHAT WE MEASURE - the metric catalogue
# =========================================================================
@dataclass(frozen=True)
class MetricDef:
    id: str
    name: str
    category: str       # Impact | Safety invariant | Accuracy | Reliability | Adoption
    what: str           # plain-language definition
    formula: str
    unit: str
    source: str         # where the number comes from
    target: str         # proposed target
    instrumented: bool  # True = computed by this module today


METRICS = [
    # ---- Impact: did the plan reduce risk without destroying work? --------------
    MetricDef("I1", "Danger person-hours avoided", "Impact",
              "Person-hours that were in RED hours in the original roster and are not in the new plan.",
              "sum(people x red minutes / 60) before  -  same after", "person-hours", "plan_day()", "> 0 on any RED day", True),
    MetricDef("I2", "Exposure reduction", "Impact", "Share of the day's danger exposure removed by the plan.",
              "I1 / danger person-hours before", "%", "plan_day()", ">= 95% (100% unless a task had to be stopped)", True),
    MetricDef("I3", "Paid hours protected", "Impact", "Work that was moved or swapped indoors instead of cancelled.",
              "sum(people x duration) of Moved + Moved-indoor tasks", "person-hours", "plan_day()", "maximise", True),
    MetricDef("I4", "Wages protected", "Impact", "I3 x the wage rate entered by the supervisor.", "I3 x Rs/hour", "Rs", "plan_day()", "maximise", True),
    MetricDef("I5", "GRAP breaches prevented", "Impact", "Dust-making tasks stopped because a GRAP Stage 3+ ban was in force.",
              "count(Status = Banned (GRAP))", "tasks", "plan_day()", "informational", True),
    MetricDef("I6", "Plan disruption", "Impact", "How much of the roster had to change. Lower is better for the same safety.",
              "tasks changed / total tasks", "%", "run_kpis()", "<= 60% typical; flag > 80%", True),
    MetricDef("I7", "Average shift of moved tasks", "Impact", "How far (in minutes) moved tasks travel from their planned time.",
              "mean(|new start - old start|)", "minutes", "run_kpis()", "<= 180 min", True),
    # ---- Safety invariants: must be exactly zero ----------------------------------
    MetricDef("S1", "Residual danger person-hours", "Safety invariant", "RED-hour exposure still left in the NEW plan.",
              "danger person-hours after", "person-hours", "check_invariants()", "= 0 (zero budget)", True),
    MetricDef("S2", "Residual GRAP violations", "Safety invariant", "Outdoor dust-making tasks still scheduled under GRAP Stage 3+.",
              "count", "tasks", "check_invariants()", "= 0 (zero budget)", True),
    MetricDef("S3", "New double-bookings", "Safety invariant", "A group given two tasks at the same time that the original roster did not have.",
              "overlaps(new) - overlaps(original)", "count", "check_invariants()", "= 0 (zero budget)", True),
    MetricDef("S4", "Window / shift-limit violations", "Safety invariant", "Moved task outside the working day or beyond the max shift.",
              "count", "tasks", "check_invariants()", "= 0 (zero budget)", True),
    # ---- Accuracy: does the data match reality? ------------------------------------
    MetricDef("A1", "Feels-like temperature error", "Accuracy", "Average gap between forecast and observed feels-like temperature.",
              "MAE = mean(|forecast - observed|); also bias = mean(forecast - observed)", "deg C", "verify_forecast()", "MAE <= 2.0, |bias| <= 1.0", True),
    MetricDef("A2", "Heat hit-rate", "Accuracy", "Hours where the feels-like error is within 2 deg C.", "hours with |error| <= 2 / all hours",
              "%", "verify_forecast()", ">= 80%", True),
    MetricDef("A3", "PM2.5 error and bias", "Accuracy", "Gap between modelled and measured PM2.5 (model usually under-reads in Indian winters).",
              "MAE and bias = mean(forecast - observed)", "ug/m3", "verify_forecast()", "bias reported; if < -25% add a safety margin", True),
    MetricDef("A4", "AQI category agreement", "Accuracy", "Hours where forecast AQI category is the same or one step from the observed one.",
              "hours with |category gap| <= 1 / all hours", "%", "verify_forecast()", ">= 85%", True),
    MetricDef("A5", "Danger recall (missed-danger rate)", "Accuracy", "Of the hours that were truly RED, how many did we flag RED. The most important accuracy number.",
              "RED caught / RED observed", "%", "verify_forecast()", ">= 90%", True),
    MetricDef("A6", "Danger precision (false-alarm control)", "Accuracy", "Of the hours we flagged RED, how many were truly RED. Low precision wastes work and wages.",
              "RED correct / RED flagged", "%", "verify_forecast()", ">= 70%", True),
    MetricDef("A7", "Rain Brier score", "Accuracy", "Quality of the rain probability (0 = perfect, 0.25 = coin flip).",
              "mean((p - occurred)^2)", "score", "verify_forecast()", "<= 0.15", True),
    MetricDef("A8", "Plan churn (evening vs 6 AM)", "Accuracy", "Share of tasks whose decision changed after the morning re-check.",
              "changed tasks / tasks", "%", "plan_churn()", "<= 15%", True),
    # ---- Reliability ------------------------------------------------------------------
    MetricDef("R1", "Run success rate", "Reliability", "Runs that finished without an error screen.", "successful runs / all runs", "%", "run log", ">= 99%", True),
    MetricDef("R2", "Live-data share", "Reliability", "Runs that asked for live data and actually got it (not the demo fallback).",
              "live runs / runs requesting live", "%", "run log", ">= 95%", True),
    MetricDef("R3", "Core latency p95", "Reliability", "Time to read, fetch, score and plan (AI writing excluded).", "95th percentile", "ms", "run log", "<= 5000 ms", True),
    MetricDef("R4", "AI fallback rate", "Reliability", "Runs where an AI key existed but the app had to use templates.", "AI failures / AI-enabled runs", "%", "run log", "<= 5%", True),
    # ---- Adoption / benefit ------------------------------------------------------------
    MetricDef("U1", "Runs per active site per week", "Adoption", "How habitual the tool is.", "runs / distinct (city, mode) / week", "runs", "run log", ">= 5 (daily use)", True),
    MetricDef("U2", "Morning re-check rate", "Adoption", "Tentative (tomorrow) plans that were re-run on the day.", "re-runs on the day / tomorrow plans", "%", "run log", ">= 70%", False),
    MetricDef("U3", "Alert share rate", "Adoption", "Runs where alerts were copied or downloaded.", "runs with copy/download / runs", "%", "UI events (to add)", ">= 60%", False),
    MetricDef("U4", "Supervisor time saved", "Adoption", "Estimated minutes saved versus doing it by hand (assumes 20 min manual baseline).",
              "runs x (20 - 1) min", "minutes", "run log", "estimate only - confirm by survey", True),
]
METRIC_BY_ID = {m.id: m for m in METRICS}


# =========================================================================
# 2a. ACCURACY LAYER 1 - is the ENGINE right? (deterministic invariants)
# =========================================================================
def _overlap_pairs(intervals: list[tuple[int, int]]) -> int:
    n = 0
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            (s1, e1), (s2, e2) = intervals[i], intervals[j]
            if s1 < e2 and s2 < e1:
                n += 1
    return n


def check_invariants(result: dict, roster: pd.DataFrame) -> dict:
    """Rules that must hold for EVERY plan. Any non-zero count is a bug, not a statistic."""
    plan, m = result["plan"], result["metrics"]
    cfg = ag.MODES[result["mode"]]
    roster = roster.reset_index(drop=True)

    residual = float(m["danger_ph_after"])

    grap_viol = 0
    if result["mode"] == "Construction Site" and result["grap_stage"] >= 3:
        grap_viol = int(sum(
            1 for i, r in plan.iterrows()
            if roster.loc[i, "Dust"] == "Yes" and r["_loc0"] == "Outdoor" and r["Status"] not in ag.BANNED_STATUSES))

    double_new = 0
    for _, g in plan.groupby("Group"):
        orig = [(int(r["_s0"]), int(r["_e0"])) for _, r in g.iterrows()]
        new = [(int(r["_s1"]), int(r["_e1"])) for _, r in g.iterrows() if not pd.isna(r["_s1"])]
        double_new += max(0, _overlap_pairs(new) - _overlap_pairs(orig))

    window_viol = 0
    lim = result.get("limits") or {"day_start": cfg["day_start"], "day_end": cfg["day_end"],
                                   "max_shift_min": cfg["max_shift_min"]}
    hard_lo, hard_hi = cfg["hard_hours"]
    for _, r in plan[plan["Status"].isin(ag.MOVED_STATUSES)].iterrows():
        if (r["_s1"] < max(lim["day_start"], hard_lo) * 60 or r["_e1"] > min(lim["day_end"], hard_hi) * 60
                or abs(r["_s1"] - r["_s0"]) > min(lim["max_shift_min"], ag.MAX_SHIFT_HOURS * 60)):
            window_viol += 1

    ban = result.get("ban")
    if ban:  # a dated government ban counts as a rule breach too
        grap_viol += int(sum(1 for _, r in plan.iterrows() if (ban["scope"] == "all" or r["_loc0"] == "Outdoor")
                             and r["Status"] not in ag.BANNED_STATUSES))

    inv = {"residual_danger_ph": residual, "grap_residual_violations": grap_viol,
           "new_double_bookings": int(double_new), "window_or_shift_violations": int(window_viol)}
    inv["ok"] = all(v == 0 for v in inv.values())
    return inv


def fuzz_safety(n: int = 40, seed: int | None = None) -> dict:
    """Stress test. Plans n random days - random rosters, weather, GRAP stages, government bans and
    settings such as an AI model might ask for, sensible or absurd - and counts the plans that break any of
    the 4 safety rules. The answer must be 0. The dashboard runs this live so anyone can check the claim."""
    rng = np.random.default_rng(seed)
    t0, failed, examples, stopped, moved = time.perf_counter(), 0, [], 0, 0
    day = date(2026, 6, 1)
    names = ["Team A", "Team B", "Team C", "Class 5", "Class 8"]
    junk = ["banana", "99:99", "-4", "", None, 7, "25:00"]

    def clock(lo: int, hi: int) -> str:
        return f"{int(rng.integers(lo, hi)):02d}:{int(rng.choice([0, 15, 30, 45])):02d}"

    for i in range(n):
        mode = list(ag.MODES)[int(rng.integers(0, 2))]
        rows = []
        for j in range(int(rng.integers(2, 9))):
            start = int(rng.integers(5 * 60, 17 * 60)) // 15 * 15
            end = min(start + int(rng.integers(2, 21)) * 15, 21 * 60)
            rows.append([str(rng.choice(names)), f"Task {j}", ag.fmt_min(start), ag.fmt_min(end),
                         str(rng.choice(["Heavy", "Light"])), "Outdoor" if rng.random() < 0.8 else "Indoor",
                         "Yes" if rng.random() < 0.3 else "No", int(rng.integers(1, 60))])
        roster, _ = ag.normalise_roster(pd.DataFrame(rows, columns=ag.REQUIRED_COLS))
        h = np.arange(24)
        bump = np.clip(np.sin(np.pi * (h - 7) / 14), 0, None)
        temp = rng.uniform(5, 34) + rng.uniform(4, 16) * bump
        pm25 = np.clip(rng.uniform(10, 260) + rng.uniform(-150, 150) * bump + rng.normal(0, 20, 24), 3, 480)
        rain = np.clip(rng.uniform(-40, 70) + rng.uniform(0, 60) * bump + rng.normal(0, 10, 24), 0, 100)
        hourly = ag._finish_hourly(pd.DataFrame({"hour": h, "temp": temp, "humidity": 60.0, "apparent": temp + rng.uniform(-1, 6) * bump,
                                                 "rain_prob": rain, "pm25": pm25}), day, "random test day")
        grap = int(rng.integers(0, 5))
        ban = None if rng.random() < 0.8 else {"scope": str(rng.choice(["all", "outdoor"])), "until": day}
        options = None
        if rng.random() < 0.7:
            rules = [{"match": str(rng.choice(["*", "team", "task 1", "class 5", "zzz", ""])),
                      "earliest": clock(4, 16) if rng.random() < 0.5 else rng.choice(junk),
                      "latest": clock(9, 22) if rng.random() < 0.5 else rng.choice(junk)}
                     for _ in range(int(rng.integers(0, 4)))]
            options = {"start_hour": rng.choice([None, int(rng.integers(-5, 30)), "x"]),
                       "end_hour": rng.choice([None, int(rng.integers(-5, 30)), "y"]),
                       "max_shift_hours": rng.choice([None, float(rng.uniform(-3, 40))]),
                       "allow_partial": bool(rng.random() < 0.5), "task_rules": rules}
        try:
            res = ag.plan_day(roster, hourly, mode, grap, 100, ban=ban, options=options)
            inv = check_invariants(res, roster)
            stopped += int(res["plan"]["Status"].isin(["Paused", *ag.BANNED_STATUSES]).sum())
            moved += int(res["plan"]["Status"].isin([*ag.MOVED_STATUSES, "Moved indoor"]).sum())
            ok = inv["ok"]
        except Exception as exc:  # a crash is a failure too
            ok, inv = False, {"crash": type(exc).__name__}
        if not ok:
            failed += 1
            if len(examples) < 3:
                examples.append({"case": i, "mode": mode, "checks": inv})
    return {"plans": n, "failed": failed, "passed": n - failed, "tasks_moved": moved, "tasks_stopped": stopped,
            "seconds": round(time.perf_counter() - t0, 1), "examples": examples}


def run_kpis(result: dict, roster: pd.DataFrame) -> dict:
    """Per-run numbers shown to the user and written to the log."""
    plan, m = result["plan"], result["metrics"]
    cfg = ag.MODES[result["mode"]]
    changed = int(plan["Status"].isin([*ag.MOVED_STATUSES, "Moved indoor", "Paused", *ag.BANNED_STATUSES]).sum())
    moved = plan[plan["Status"].isin(ag.MOVED_STATUSES)]
    shifts = (moved["_s1"] - moved["_s0"]).abs()
    before = float(m["danger_ph_before"])
    heavy = result["tables"]["Heavy"]
    lim = result.get("limits") or cfg
    hrs = list(range(lim["day_start"], lim["day_end"]))
    inv = check_invariants(result, roster)
    stopped = int(m["paused"] + m["banned"])
    return {
        "danger_ph_before": before, "danger_ph_after": float(m["danger_ph_after"]),
        "danger_ph_avoided": float(m["danger_ph_avoided"]),
        "exposure_reduction_pct": round(100 * m["danger_ph_avoided"] / before, 1) if before > 0 else 100.0,
        "paid_hours_protected": float(m["paid_hours_protected"]), "wage_protected": float(m["wage_protected"]),
        "grap_prevented": int((plan["Status"] == "Banned (GRAP)").sum()),
        "tasks_total": int(len(plan)), "tasks_changed": changed,
        "tasks_changed_pct": round(100 * changed / max(1, len(plan)), 1),
        "tasks_stopped": stopped, "tasks_stopped_pct": round(100 * stopped / max(1, len(plan)), 1),
        "mean_shift_min": round(float(shifts.mean()), 0) if len(shifts) else 0.0,
        "red_hours_share": round(float((heavy.loc[hrs, "overall"] == 2).mean()), 3),
        "peak_feels_like": float(m["peak_feels_like"]), "peak_aqi": float(m["peak_aqi"]), "peak_rain": float(m["peak_rain"]),
        "invariants": inv, "invariants_ok": bool(inv["ok"]),
    }


def plan_churn(prev_plan: pd.DataFrame, new_plan: pd.DataFrame) -> float:
    """A8: share of tasks whose decision changed between two runs of the same roster (evening vs 6 AM)."""
    a = prev_plan.set_index(["Group", "Task"])[["Status", "New"]]
    b = new_plan.set_index(["Group", "Task"])[["Status", "New"]]
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return 0.0
    diff = (a.loc[common] != b.loc[common]).any(axis=1)
    return round(float(diff.mean()), 3)


# =========================================================================
# 2b. ACCURACY LAYER 2 - is the DATA right? (forecast vs what really happened)
# =========================================================================
_CATS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def verify_forecast(forecast: pd.DataFrame, observed: pd.DataFrame, mode: str, intensity: str = "Heavy") -> dict:
    """
    Compare one day's forecast with the observed day (both 24 rows, columns below).
      forecast: hour, apparent, pm25, rain_prob            (what ShiftKavach used)
      observed: hour, apparent, pm25, rain_mm              (what actually happened)
    Ground truth you should use (best to worst):
      PM2.5  -> CPCB / state-board monitoring-station readings (via OpenAQ or the CPCB portal)
      Heat   -> IMD station observations, or a reanalysis such as ERA5 (a model, so only a rough truth)
      Rain   -> station or radar rain gauge totals (>= 0.5 mm in the hour counts as rain)
    Returns raw COUNTS (so SLOs can be summed over many days) plus ready-made rates.
    """
    cfg = ag.MODES[mode]
    hrs = list(range(cfg["day_start"], cfg["day_end"]))
    f = forecast.set_index("hour").loc[hrs].copy()
    o = observed.set_index("hour").loc[hrs].copy()

    def table(df, rain):
        t = pd.DataFrame({"hour": df.index, "apparent": df["apparent"].values,
                          "aqi": df["pm25"].map(ag.pm25_to_aqi).values, "rain_prob": rain}).set_index("hour", drop=False)
        return ag.build_risk_table(t.assign(time=0, temp=0, humidity=0, pm25=df["pm25"].values), mode, intensity)

    f_rain = f["rain_prob"].values
    o_rain = np.where(o["rain_mm"].values >= 0.5, 100.0, 0.0)
    ft, ot = table(f, f_rain), table(o, o_rain)

    n = len(hrs)
    herr = f["apparent"].values - o["apparent"].values
    perr = f["pm25"].values - o["pm25"].values
    fcat = np.array([_CATS.index(ag.aqi_category(ag.pm25_to_aqi(v))) for v in f["pm25"].values])
    ocat = np.array([_CATS.index(ag.aqi_category(ag.pm25_to_aqi(v))) for v in o["pm25"].values])
    f_red, o_red = (ft["overall"] == 2).values, (ot["overall"] == 2).values
    occurred = (o["rain_mm"].values >= 0.5).astype(float)

    s = {
        "n_hours": n,
        "heat_within2": int((np.abs(herr) <= 2).sum()),
        "aqi_within1": int((np.abs(fcat - ocat) <= 1).sum()),
        "red_obs": int(o_red.sum()), "red_flagged": int(f_red.sum()), "red_caught": int((f_red & o_red).sum()),
        "red_missed_completely": int((o_red & (ft["overall"].values == 0)).sum()),  # observed RED, we said GREEN
        "level_exact": int((ft["overall"].values == ot["overall"].values).sum()),
        "heat_mae": round(float(np.abs(herr).mean()), 2), "heat_bias": round(float(herr.mean()), 2),
        "pm25_mae": round(float(np.abs(perr).mean()), 1), "pm25_bias": round(float(perr.mean()), 1),
        "pm25_bias_pct": round(100 * float(perr.mean()) / max(1e-9, float(o["pm25"].mean())), 1),
        "rain_brier": round(float(np.mean((f_rain / 100.0 - occurred) ** 2)), 3),
    }
    s["danger_recall"] = round(s["red_caught"] / s["red_obs"], 3) if s["red_obs"] else None
    s["danger_precision"] = round(s["red_caught"] / s["red_flagged"], 3) if s["red_flagged"] else None
    return s


def log_verification(stats: dict, city: str, day: date, path: str | None = None) -> None:
    rec = {"ts": datetime.now(timezone.utc).isoformat(), "event": "verification", "city": city, "day": day.isoformat(), **stats}
    with open(path or VERIFY_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


# =========================================================================
# Logging of agent runs (telemetry)
# =========================================================================
def build_run_record(result: dict, roster: pd.DataFrame, hourly: pd.DataFrame, *, city: str, day: date,
                     tomorrow: bool, outputs: dict, core_ms: float, total_ms: float,
                     requested_live: bool, data_fallback: bool, ai_enabled: bool) -> dict:
    k = run_kpis(result, roster)
    src = str(hourly.attrs.get("source", ""))
    return {
        "ts": datetime.now(timezone.utc).isoformat(), "event": "run", "success": True,
        "mode": result["mode"], "city": city, "day": day.isoformat(), "tentative": bool(tomorrow),
        "grap_stage": int(result["grap_stage"]), "requested_live": bool(requested_live),
        "data_kind": "fallback" if data_fallback else ("live" if src.startswith("Live") else "demo"),
        "core_ms": round(core_ms), "total_ms": round(total_ms),
        "ai_enabled": bool(ai_enabled), "ai_used": bool(outputs.get("used_ai")),
        "invariants_ok": k["invariants_ok"], "invariants": k["invariants"],
        "kpis": {x: k[x] for x in ("danger_ph_before", "danger_ph_after", "danger_ph_avoided", "exposure_reduction_pct",
                                    "paid_hours_protected", "wage_protected", "tasks_total", "tasks_changed_pct",
                                    "tasks_stopped_pct", "mean_shift_min", "red_hours_share")},
    }


def log_run(record: dict, path: str | None = None) -> None:
    with open(path or LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def log_failure(mode: str, city: str, error_type: str, total_ms: float, requested_live: bool = True, path: str | None = None) -> None:
    log_run({"ts": datetime.now(timezone.utc).isoformat(), "event": "run", "success": False, "mode": mode, "city": city,
             "error_type": error_type, "total_ms": round(total_ms), "requested_live": requested_live}, path)


def load_log(path: str | None = None) -> pd.DataFrame:
    p = path or LOG_PATH
    if not os.path.exists(p):
        return pd.DataFrame()
    rows = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    df = pd.DataFrame(rows)
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


# =========================================================================
# 3. ERROR BUDGET - service-level objectives (SLOs)
# =========================================================================
@dataclass(frozen=True)
class SLO:
    id: str
    name: str
    target: float          # fraction of "good" events required over the window
    why: str


SLOS = [
    SLO("SLO-S1", "Safe plans (all invariants hold)", 1.00, "Zero budget: one unsafe plan is a bug, fix before the next run."),
    SLO("SLO-R1", "Runs succeed", 0.99, "1 failed run in 100 is the most we accept."),
    SLO("SLO-R2", "Live data obtained", 0.95, "5% of live requests may fall back to the demo day."),
    SLO("SLO-R3", "Core latency under 5 s", 0.95, "A judge or supervisor should not wait."),
    SLO("SLO-A1", "Danger recall (RED hours caught)", 0.90, "10% of truly dangerous hours may be missed - the key safety budget."),
    SLO("SLO-A2", "Heat within 2 deg C", 0.80, "Feels-like forecast good enough for colour decisions."),
    SLO("SLO-A3", "AQI category within one step", 0.85, "Estimated AQI is model-based, so some slack is expected."),
]
MIN_SAMPLES = 20  # below this, status is "LOW DATA" (avoid alarming on 1 failure in 3 runs)


def budget_row(slo: SLO, good: int, total: int, fast_good: int | None = None, fast_total: int | None = None) -> dict:
    bad = total - good
    allowed = (1 - slo.target) * total
    if total == 0:
        status, consumed, burn = "NO DATA", None, None
    else:
        burn = (bad / total) / (1 - slo.target) if slo.target < 1 else (float("inf") if bad else 0.0)
        consumed = (bad / allowed) if allowed > 0 else (float("inf") if bad else 0.0)
        if slo.target >= 1:
            status = "CRITICAL" if bad else "OK"
        elif total < MIN_SAMPLES:
            status = "LOW DATA"
        elif burn >= 6 or consumed >= 1:
            status = "CRITICAL"
        elif burn >= 2 or consumed >= 0.75:
            status = "WARN"
        else:
            status = "OK"
    fast = None
    if fast_total:
        fast = (fast_total - fast_good) / fast_total / (1 - slo.target) if slo.target < 1 else (float("inf") if fast_total - fast_good else 0.0)
    return {"SLO": slo.id, "Objective": slo.name, "Target": f"{slo.target:.0%}",
            "Achieved": None if total == 0 else round(good / total, 4), "Good": good, "Total": total,
            "Allowed bad": round(allowed, 1), "Bad": bad,
            "Budget used (1.0 = all)": None if consumed is None else (round(min(consumed, 9.99), 2)),
            "Burn rate": None if burn is None else (round(min(burn, 99.0), 1)),
            "Burn 24h": None if fast is None else round(min(fast, 99.0), 1), "Status": status}


def slo_report(runs: pd.DataFrame | None = None, verif: pd.DataFrame | None = None, window_days: int = 30, now: datetime | None = None) -> pd.DataFrame:
    """Rolling-window error-budget table. runs = load_log(); verif = verification log as DataFrame."""
    now = now or datetime.now(timezone.utc)
    cut, cut24 = now - timedelta(days=window_days), now - timedelta(days=1)
    rows = []
    runs = pd.DataFrame() if runs is None else runs
    if not runs.empty:
        r = runs[(runs["event"] == "run") & (runs["ts"] >= cut)]
        ok = r[r["success"] == True]  # noqa: E712
        def pair(df, cond):
            d24 = df[df["ts"] >= cut24]
            return int(cond(df).sum()), len(df), int(cond(d24).sum()), len(d24)
        rows.append(budget_row(SLOS[0], *pair(ok, lambda d: d["invariants_ok"] == True)))  # noqa: E712
        rows.append(budget_row(SLOS[1], *pair(r, lambda d: d["success"] == True)))  # noqa: E712
        live = ok[ok["requested_live"] == True]  # noqa: E712
        rows.append(budget_row(SLOS[2], *pair(live, lambda d: d["data_kind"] == "live")))
        rows.append(budget_row(SLOS[3], *pair(ok, lambda d: d["core_ms"] <= 5000)))
    else:
        rows += [budget_row(s, 0, 0) for s in SLOS[:4]]
    if verif is not None and not verif.empty:
        v = verif[verif["ts"] >= cut]
        rows.append(budget_row(SLOS[4], int(v["red_caught"].sum()), int(v["red_obs"].sum())))
        rows.append(budget_row(SLOS[5], int(v["heat_within2"].sum()), int(v["n_hours"].sum())))
        rows.append(budget_row(SLOS[6], int(v["aqi_within1"].sum()), int(v["n_hours"].sum())))
    else:
        rows += [budget_row(s, 0, 0) for s in SLOS[4:]]
    return pd.DataFrame(rows)


def load_verification(path: str | None = None) -> pd.DataFrame:
    p = path or VERIFY_PATH
    if not os.path.exists(p):
        return pd.DataFrame()
    df = pd.read_json(p, lines=True)
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def latency_p95(runs: pd.DataFrame) -> float | None:
    if runs is None or runs.empty:
        return None
    ok = runs[(runs["event"] == "run") & (runs["success"] == True)]  # noqa: E712
    return float(np.percentile(ok["core_ms"], 95)) if len(ok) else None


# =========================================================================
# 4. ALERT THRESHOLDS
# =========================================================================
@dataclass(frozen=True)
class Alert:
    level: str      # info | warning | critical
    code: str
    message: str
    action: str


# SYSTEM alerts (for the owner of the app) - raised from the SLO table
# Rule: CRITICAL if burn rate >= 6 or budget fully used; WARN if burn rate >= 2 or 75% of budget used.
# Zero-budget SLO (safe plans): any single breach is CRITICAL.
SYSTEM_ACTIONS = {
    "SLO-S1": "Stop demos/use. Open the invariant breakdown in the run log, reproduce with that roster, fix the engine.",
    "SLO-R1": "Check the error type in the run log (network, parsing, library change) and roll back the last change.",
    "SLO-R2": "Open-Meteo may be down or blocked. Keep demo fallback visible; consider caching the last good forecast.",
    "SLO-R3": "Profile the slow step (usually the weather call). Add caching or a timeout.",
    "SLO-A1": "Danger is being missed. Lower the heat/AQI thresholds one notch or add a safety margin (see PM2.5 bias).",
    "SLO-A2": "Heat forecast drifting. Check bias by city/season; consider a station-based correction.",
    "SLO-A3": "AQI model is off. Compare with CPCB stations; add a bias correction or switch air source.",
}


def system_alerts(slo_df: pd.DataFrame) -> list[Alert]:
    out = []
    for _, r in slo_df.iterrows():
        if r["Status"] in ("CRITICAL", "WARN"):
            lvl = "critical" if r["Status"] == "CRITICAL" else "warning"
            ach = "n/a" if r["Achieved"] is None else f"{r['Achieved']:.1%}"
            out.append(Alert(lvl, r["SLO"], f"{r['Objective']}: achieved {ach} vs target {r['Target']} (burn rate {r['Burn rate']}x).",
                             SYSTEM_ACTIONS.get(r["SLO"], "Investigate.")))
    return out


# PRODUCT alerts (for the supervisor / teacher) - raised on every run
ALERT_THRESHOLDS = {
    "red_hours_share_warn": 0.40,     # >= 40% of working hours are RED for heavy work
    "red_hours_share_crit": 0.70,     # >= 70% -> consider cancelling all heavy outdoor work
    "feels_like_warn": 41.0,          # deg C  (proposed)
    "feels_like_crit": 46.0,
    "aqi_warn": 301,                  # CPCB "Very Poor"
    "aqi_crit": 401,                  # CPCB "Severe"
    "rain_warn": 70.0,                # % chance
    "stopped_share_warn": 0.30,       # >= 30% of tasks paused/banned: big income impact
    "changed_share_warn": 0.80,       # >= 80% of roster changed: plan may be impractical
}


def product_alerts(kpis: dict, *, grap_selected: int, grap_suggested: int, in_ncr: bool, data_fallback: bool,
                   tentative: bool, mode: str, ban: dict | None = None) -> list[Alert]:
    T, out = ALERT_THRESHOLDS, []
    if not kpis["invariants_ok"]:
        out.append(Alert("critical", "P0-INVARIANT", "This plan failed an internal safety check.",
                         "Do not rely on it. Take a screenshot and report it."))
    if ban:
        out.append(Alert("critical", "P0-GOVT-BAN",
                         f"Construction is banned here until {ban['until'].strftime('%d %b %Y')}"
                         + (" (all work, including indoor)." if ban["scope"] == "all" else " (outdoor work)."),
                         "Keep crews off site unless you hold an official exemption (tick it in the sidebar)."))
    share = kpis["red_hours_share"]
    if share >= T["red_hours_share_crit"]:
        out.append(Alert("critical", "P1-WHOLE-DAY", f"{share:.0%} of working hours are in the danger zone.",
                         "Consider cancelling heavy outdoor work today, or run it only in the listed safest window."))
    elif share >= T["red_hours_share_warn"]:
        out.append(Alert("warning", "P1-LONG-DANGER", f"{share:.0%} of working hours are in the danger zone.",
                         "Keep outdoor work inside the green windows and enforce the breaks."))
    if kpis["peak_feels_like"] >= T["feels_like_crit"]:
        out.append(Alert("critical", "P2-EXTREME-HEAT", f"Feels-like temperature peaks at {kpis['peak_feels_like']:.0f} deg C.",
                         "Stop heavy work in the afternoon, arrange shade, water and a first-aid check."))
    elif kpis["peak_feels_like"] >= T["feels_like_warn"]:
        out.append(Alert("warning", "P2-HIGH-HEAT", f"Feels-like temperature peaks at {kpis['peak_feels_like']:.0f} deg C.",
                         "Brief the crew on heat illness signs; keep water points within reach."))
    if kpis["peak_aqi"] >= T["aqi_crit"]:
        out.append(Alert("critical", "P3-SEVERE-AIR", f"Estimated AQI peaks at {kpis['peak_aqi']:.0f} (Severe).",
                         "Limit outdoor exposure; masks (N95) for unavoidable work; follow official orders."))
    elif kpis["peak_aqi"] >= T["aqi_warn"]:
        out.append(Alert("warning", "P3-VERY-POOR-AIR", f"Estimated AQI peaks at {kpis['peak_aqi']:.0f} (Very Poor).",
                         "Prefer indoor tasks for sensitive groups; keep outdoor work short."))
    if kpis["peak_rain"] >= T["rain_warn"]:
        out.append(Alert("warning", "P4-RAIN", f"Rain chance peaks at {kpis['peak_rain']:.0f}%.",
                         "Cover materials, avoid electrical and height work during the wet window."))
    if in_ncr and grap_suggested > grap_selected:
        out.append(Alert("warning", "P5-GRAP-MISMATCH", f"Estimated AQI suggests about GRAP Stage {grap_suggested}; Stage {grap_selected} is selected.",
                         "Check the stage announced by CAQM and update the selection."))
    if not ban and kpis["tasks_stopped_pct"] >= 100 * T["stopped_share_warn"]:
        out.append(Alert("warning", "P6-INCOME-IMPACT", f"{kpis['tasks_stopped_pct']:.0f}% of tasks are paused or banned.",
                         "Reassign those crews to indoor or permitted work to protect wages."))
    if kpis["tasks_changed_pct"] >= 100 * T["changed_share_warn"]:
        out.append(Alert("info", "P7-BIG-CHANGE", f"{kpis['tasks_changed_pct']:.0f}% of the roster changed.",
                         "Walk the supervisors through the new plan before sending alerts."))
    if data_fallback:
        out.append(Alert("warning", "P8-DEMO-DATA", "Live weather could not be reached; demo data is shown.", "Do not use this plan for real decisions. Press Run again."))
    if tentative:
        out.append(Alert("info", "P9-TENTATIVE", "Tomorrow's plan is a forecast.", "Re-run at about 6 AM before sending final alerts."))
    order = {"critical": 0, "warning": 1, "info": 2}
    return sorted(out, key=lambda a: order[a.level])


# =========================================================================
# Self-test:  python metrics.py
# =========================================================================
if __name__ == "__main__":
    import tempfile
    rng = np.random.default_rng(7)
    today = date.today()
    tmp = tempfile.mkdtemp()
    lp, vp = os.path.join(tmp, "runs.jsonl"), os.path.join(tmp, "ver.jsonl")

    print("== 1. Per-run KPIs + invariants (all demo days, both modes) ==")
    for mode in ag.MODES:
        for scen in ag.DEMO_SCENARIOS:
            hourly = ag.demo_hourly(scen, today)
            roster, _ = ag.normalise_roster(ag.SAMPLE_ROSTERS[mode])
            grap = 3 if "smog" in scen and mode == "Construction Site" else 0
            res = ag.plan_day(roster, hourly, mode, grap_stage=grap, wage_per_hour=100)
            k = run_kpis(res, roster)
            print(f"{mode[:12]:12} | {scen[6:30]:24} | avoided {k['danger_ph_avoided']:6.1f} ph | reduction {k['exposure_reduction_pct']:5.1f}% "
                  f"| changed {k['tasks_changed_pct']:4.0f}% | invariants_ok={k['invariants_ok']}")
            for a in product_alerts(k, grap_selected=grap, grap_suggested=ag.suggest_grap_stage(hourly), in_ncr=True,
                                    data_fallback=False, tentative=False, mode=mode)[:2]:
                print(f"      [{a.level}] {a.code}: {a.message}")

    print("\n== 2. Forecast verification (forecast = demo smog day, 'observed' = forecast + realistic errors) ==")
    fc = ag.demo_hourly("Demo: Delhi winter smog day", today)
    obs = fc[["hour", "apparent", "pm25"]].copy()
    obs["apparent"] += rng.normal(0, 1.5, 24)
    obs["pm25"] = obs["pm25"] * 1.3 + rng.normal(0, 15, 24)  # model under-reads: classic bias
    obs["rain_mm"] = 0.0
    for d in range(12):
        stats = verify_forecast(fc, obs, "Construction Site")
        log_verification(stats, "Delhi", today - timedelta(days=d), vp)
    print({k: v for k, v in stats.items() if k in ("heat_mae", "heat_bias", "pm25_bias_pct", "danger_recall", "danger_precision", "aqi_within1", "n_hours")})

    print("\n== 3. Error budget over simulated 30 days ==")
    for i in range(60):
        h = ag.demo_hourly("Demo: Chennai May heatwave", today)
        h.attrs["source"] = "Live forecast - simulated for this test"
        roster, _ = ag.normalise_roster(ag.SAMPLE_ROSTERS["Construction Site"])
        res = ag.plan_day(roster, h, "Construction Site")
        rec = build_run_record(res, roster, h, city="Chennai", day=today, tomorrow=False, outputs={"used_ai": False},
                               core_ms=rng.integers(200, 900), total_ms=1200, requested_live=True,
                               data_fallback=(i % 11 == 0), ai_enabled=False)
        rec["ts"] = (datetime.now(timezone.utc) - timedelta(hours=int(rng.integers(0, 700)))).isoformat()
        log_run(rec, lp)
    for _ in range(2):
        log_failure("Construction Site", "Delhi", "ConnectionError", 12000, path=lp)
    rep = slo_report(load_log(lp), load_verification(vp))
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(rep.to_string(index=False))
    print("\nSystem alerts:")
    for a in system_alerts(rep):
        print(f"  [{a.level}] {a.code}: {a.message}\n      -> {a.action}")
    print("\nLatency p95 (ms):", latency_p95(load_log(lp)))

    print("\n== 4. Stress test: random rosters, weather, bans and settings ==")
    f = fuzz_safety(300, seed=11)
    print(f"{f['plans']} random plans in {f['seconds']} s: {f['failed']} broke a safety rule "
          f"({f['tasks_moved']} tasks moved, {f['tasks_stopped']} stopped).", f["examples"] or "")
