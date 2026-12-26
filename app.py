"""
ShiftKavach - Streamlit dashboard.  Run locally:  streamlit run app.py
The planner lives in agent.py, the agent loop in brain.py, the checks in metrics.py.
This file is only the user interface.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import date, datetime, timedelta
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import agent as ag
import brain as br
import metrics as mt

# ---------------------------------------------------------------- page setup
st.set_page_config(page_title="ShiftKavach", page_icon="🛡️", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1250px;}
      .sk-sub {color:#64748b; font-size:1.08rem; margin-top:-0.8rem; margin-bottom:0.6rem;}
      [data-testid="stMetricValue"] {font-size: 2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# API key: Streamlit Cloud secrets -> environment (never hard-code keys!)
for _name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL"):
    try:
        if _name in st.secrets:
            os.environ[_name] = str(st.secrets[_name]).strip()
    except Exception:
        pass


def stretch(fn, *args, **kwargs):
    """width='stretch' on new Streamlit, use_container_width on older ones."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def code_block(text: str):
    """A copyable text box whose long lines wrap (older Streamlit versions cannot wrap)."""
    try:
        st.code(text, language=None, wrap_lines=True)
    except TypeError:
        st.code(text, language=None)


def html_frame(html: str, height: int) -> bool:
    """A small HTML widget in its own frame: st.iframe on new Streamlit, the older component API otherwise."""
    try:
        if hasattr(st, "iframe"):
            st.iframe(html, height=height)
            return True
    except Exception:
        pass
    try:
        import streamlit.components.v1 as components
        components.html(html, height=height)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- cached data
@st.cache_data(ttl=900, show_spinner=False)
def get_hourly(city: str, day_iso: str, source: str):
    day = date.fromisoformat(day_iso)
    if source in ag.DEMO_SCENARIOS:
        df = ag.demo_hourly(source, day)
    else:
        df = ag.fetch_live_hourly(city, day)
    return df, df.attrs.get("source", source)


@st.cache_resource(show_spinner=False)
def shared_store() -> dict:
    """One small store for the whole server. A run with the same inputs is answered from here, so ten
    visitors pressing the demo button cost one set of AI calls, not ten."""
    return {}


@st.cache_resource(show_spinner=False)
def ai_lock() -> threading.Lock:
    """One AI planning run at a time. Visitors who arrive together with the same inputs then share one set
    of AI calls: the first one plans, the others read the saved result."""
    return threading.Lock()


STORE_HOURS, STORE_MAX = 12, 60


def store_get(key):
    hit = shared_store().get(key)
    return hit["value"] if hit and time.time() - hit["t"] < STORE_HOURS * 3600 else None


def store_put(key, value):
    store = shared_store()
    if len(store) >= STORE_MAX:
        for old in sorted(store, key=lambda k: store[k]["t"])[: STORE_MAX // 4]:
            store.pop(old, None)
    store[key] = {"t": time.time(), "value": value}


# ---------------------------------------------------------------- state helpers
IST = ZoneInfo("Asia/Kolkata")  # cloud servers run on UTC, so never use date.today() here
MODE_NAMES = list(ag.MODES)
SOURCES = ["Live forecast (Open-Meteo)"] + list(ag.DEMO_SCENARIOS)
GRAP_LABELS = {0: "Not in force", 1: "Stage 1", 2: "Stage 2", 3: "Stage 3", 4: "Stage 4"}

st.session_state.setdefault("mode", MODE_NAMES[0])
st.session_state.setdefault("city", "Delhi")
st.session_state.setdefault("day_choice", "Today")
st.session_state.setdefault("source", SOURCES[0])
st.session_state.setdefault("grap", 0)
st.session_state.setdefault("langs", ["English", "Hindi"])
st.session_state.setdefault("wage", 100)


def reset_roster(mode: str):
    st.session_state[f"roster_{mode}"] = ag.SAMPLE_ROSTERS[mode].copy()
    st.session_state[f"ver_{mode}"] = st.session_state.get(f"ver_{mode}", 0) + 1


def load_demo():
    """One click: Gurugram site on a smog day + GRAP 3, then auto-run (Delhi itself has a full ban)."""
    st.session_state.mode = "Construction Site"
    st.session_state.city = "Gurugram"
    st.session_state.day_choice = "Today"
    st.session_state.source = "Demo: Delhi winter smog day"
    st.session_state.grap = 3
    st.session_state.langs = ["English", "Hindi", "Kannada", "Tamil"]
    reset_roster("Construction Site")
    st.session_state.goal = br.DEMO_GOAL
    st.session_state.autorun = True


if "visited" not in st.session_state:  # first visit: show a finished sample day straight away
    st.session_state.visited = True
    load_demo()
    st.session_state.welcome = True


def about():
    st.markdown(
        "**The problem.** At 6 AM a site supervisor has the roster on WhatsApp, the weather in one app, the air "
        "quality in another and the GRAP order in the news. Nobody joins them up, so crews and children end up "
        "outside in the worst hours.\n\n"
        "**Why an agent and not a chatbot.** You give it a goal in plain words. It chooses its own tools, tries "
        "more than one plan and explains the trade-off. Python checks every plan before you see it."
    )
    steps = [
        ("1 · You give", "A roster and a goal in plain words"),
        ("2 · It senses", "Hourly heat, air and rain, plus GRAP and ban rules"),
        ("3 · It plans, Python checks", "Several attempts, with 4 safety checks on each"),
        ("4 · It acts", "A new schedule, and alerts in 4 languages with voice and WhatsApp"),
    ]
    for col, (head, body) in zip(st.columns(4), steps):
        with col, st.container(border=True):
            st.markdown(f"**{head}**")
            st.caption(body)
    st.caption("If the AI model cannot be reached, a built-in rule planner uses the same tools and the same "
               "guard, so the app never stops working. Limits are listed honestly in the README.")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🛡️ ShiftKavach")
    st.markdown(
        "**How it works**\n"
        "1. **Read** your crew / class timetable and your goal\n"
        "2. **Plan**: the agent picks its tools (weather, rules, planner) and tries plans\n"
        "3. **Guard & send**: Python verifies every plan, then alerts go out in 4 languages"
    )
    st.button("▶ One-click demo", on_click=load_demo, type="primary",
              help="Loads a smog day (synthetic) for a sample site in Gurugram, GRAP Stage 3, and runs the agent.")
    st.divider()
    st.selectbox("City", list(ag.CITIES), key="city")
    st.radio("Plan for", ["Today", "Tomorrow (tentative)"], key="day_choice", horizontal=True)
    st.selectbox("Weather data", SOURCES, key="source",
                 help="Demo scenarios are synthetic - handy for practice or if the internet is slow.")
    if st.session_state.city in ag.NCR_CITIES:
        st.selectbox("GRAP stage in force (Delhi-NCR)", list(GRAP_LABELS), key="grap",
                     format_func=lambda k: GRAP_LABELS[k],
                     help="Pick the stage announced by CAQM. Stage 3+ bans dust-generating construction.")
    if st.session_state.mode == "Construction Site":
        st.number_input("Average wage (₹ per worker-hour)", 0, 2000, step=10, key="wage",
                        help="Used only to show how much paid work the plan protects.")
        if any(b[0] == st.session_state.city for b in ag.SITE_BANS):
            st.checkbox("Site has an official exemption from the construction ban", key="exempt",
                        help="For example urgent government or emergency work. Leave unticked if unsure.")
    st.multiselect("Alert languages", ag.LANGUAGES, key="langs")
    st.divider()
    ai_slot = st.empty()  # filled at the end of the page, when this run's AI calls are over
    check_clicked = st.button("Check AI connection",
                              help="Makes one small test call and shows which Gemini model answered.")

if check_clicked:
    with st.spinner("Asking Gemini..."):
        st.session_state.ai_check = ag.ai_check()

# ---------------------------------------------------------------- header + inputs
st.title("🛡️ ShiftKavach")
st.markdown(
    '<p class="sk-sub">An AI agent that turns heat, smog and rain forecasts into a safe, '
    "ready-to-send work plan - for construction sites and school sports grounds.</p>",
    unsafe_allow_html=True,
)
with st.expander("📖 What is ShiftKavach? A 30-second read"):
    about()

mode = st.radio("Choose use case", MODE_NAMES, key="mode", horizontal=True)
cfg = ag.MODES[mode]
if mode != "Construction Site" and st.session_state.get("goal") == br.DEMO_GOAL:
    st.session_state.goal = ""  # the sample goal belongs to the construction roster
roster_key, ver_key = f"roster_{mode}", f"ver_{mode}"
if roster_key not in st.session_state:
    reset_roster(mode)

if st.session_state.pop("parsed_ok", None):
    st.success("Message read. Check the table in the Today's roster tab, then press Run.")
tab_edit, tab_ai = st.tabs(["✏️ Today's roster", "🤖 Paste a WhatsApp message (AI)"])
with tab_edit:
    st.caption(f"One row per {cfg['group_label'].lower()} and {cfg['task_label'].lower()}. "
               "Times are 24-hour HH:MM. Add or delete rows freely.")
    edited = stretch(
        st.data_editor,
        st.session_state[roster_key],
        key=f"editor_{mode}_{st.session_state[ver_key]}",
        num_rows="dynamic",
        hide_index=True,
        column_config={
            "Group": st.column_config.TextColumn(cfg["group_label"], required=True),
            "Task": st.column_config.TextColumn(cfg["task_label"], required=True),
            "Start": st.column_config.TextColumn("Start", validate=r"^\d{1,2}:\d{2}$", width="small"),
            "End": st.column_config.TextColumn("End", validate=r"^\d{1,2}:\d{2}$", width="small"),
            "Intensity": st.column_config.SelectboxColumn("Intensity", options=["Heavy", "Light"], width="small"),
            "Location": st.column_config.SelectboxColumn("Location", options=["Outdoor", "Indoor"], width="small"),
            "Dust": st.column_config.SelectboxColumn("Dust-making?", options=["Yes", "No"], width="small"),
            "People": st.column_config.NumberColumn(cfg["people_label"], min_value=1, step=1, width="small"),
        },
    )
    st.button("↺ Reset to sample roster", on_click=reset_roster, args=(mode,))

with tab_ai:
    st.caption("Paste a rough message. Gemini turns it into the table in the Today's roster tab.")
    txt = st.text_area(
        "Message", height=120, label_visibility="collapsed",
        placeholder="e.g. 5 guys digging 11-2, welding crew of 4 from 12 to 4, 3 painters inside all day"
        if mode == "Construction Site" else
        "e.g. class 6 PT at 11:30 for an hour, football practice 1 to 3, assembly 8 am for everyone",
    )
    if st.button("Parse with AI"):
        if not ag.ai_available():
            st.warning("This one needs a Gemini key (see README). You can still type the roster by hand.")
        elif not txt.strip():
            st.warning("Paste a message first.")
        else:
            parsed = None
            try:
                with st.spinner("Gemini is reading your message..."):
                    parsed, _ = ag.normalise_roster(ag.parse_roster_text(txt, mode))
            except Exception:  # friendly message instead of a red crash screen
                why = ag.ai_status()["problem_text"] or "Try simpler wording."
                st.error(f"Could not read that message. {why} You can also edit the table by hand.")
            if parsed is not None and parsed.empty:
                st.warning("No crews or times were found in that message. Try simpler wording.")
            if parsed is not None and not parsed.empty:
                st.session_state[roster_key] = parsed
                st.session_state[ver_key] += 1
                st.session_state.parsed_ok = True
                st.rerun()

st.text_input(
    "🎯 Goal for the agent (optional)", key="goal",
    placeholder="e.g. Team D must finish bricklaying by 3 PM. Nobody should start before 8 AM."
    if mode == "Construction Site" else "e.g. Football practice must end by 2 PM. No games before 9 AM.",
    help="Type what matters today in plain words. The agent chooses its own steps to meet it. "
         "Python still blocks anything unsafe. Leave empty for the standard plan.")
if not ag.ai_available():
    st.caption("No AI key is set, so the built-in planner reads the goal. It understands simple time limits "
               "such as “by 3 PM” or “not before 8 AM”.")

run_clicked = st.button("🚀 Run ShiftKavach Agent", type="primary")
if st.session_state.pop("autorun", False):
    run_clicked = True
    edited = st.session_state[roster_key]


# ---------------------------------------------------------------- run the agent
EVENT_ICONS = {"thought": "🧠", "tool": "🔧", "result": "📋", "guard": "🛡️", "note": "ℹ️"}


def step_line(kind: str, text: str):
    st.write(f"&nbsp;&nbsp;&nbsp;{EVENT_ICONS.get(kind, '•')} {text}")


def run_agent(roster_df: pd.DataFrame):
    city = st.session_state.city
    tomorrow = st.session_state.day_choice.startswith("Tomorrow")
    day = datetime.now(IST).date() + timedelta(days=1 if tomorrow else 0)
    grap = st.session_state.grap if city in ag.NCR_CITIES else 0
    langs = st.session_state.langs or ["English"]
    wage = st.session_state.wage if mode == "Construction Site" else 0
    source, exempt = st.session_state.source, bool(st.session_state.get("exempt", False))
    ban = ag.site_ban(city, day, mode, exempt)
    t0 = time.perf_counter()
    requested_live = source not in ag.DEMO_SCENARIOS

    def demo_for(place: str) -> str:
        return "Demo: Delhi winter smog day" if place in ag.NCR_CITIES else "Demo: Chennai May heatwave"

    with st.status("Agent is working...", expanded=True) as status:
        try:
            st.write("① Reading and checking your roster")
            clean, problems = ag.normalise_roster(roster_df)
            if clean.empty:
                status.update(label="Please fix the roster", state="error")
                st.error("No valid rows found. " + " ".join(problems))
                return
            for p in problems:
                st.warning(p)

            st.write(f"② Fetching hourly weather and air quality for {city}")
            fallback = None
            try:
                hourly, src = get_hourly(city, day.isoformat(), source)
            except Exception:
                hourly, src = get_hourly(city, day.isoformat(), demo_for(city))
                fallback = ("Live forecast could not be reached, so a synthetic demo day is shown. "
                            "Check your internet and press Run again.")
            hourly = hourly.copy()
            hourly.attrs["source"] = src

            def hourly_for(d):
                if d == day:
                    return hourly
                try:
                    df, s = get_hourly(city, d.isoformat(), source)
                except Exception:
                    df, s = get_hourly(city, d.isoformat(), demo_for(city))
                df = df.copy()
                df.attrs["source"] = s
                return df

            goal = (st.session_state.get("goal") or "").strip()
            use_ai = ag.ai_available()
            sig = (clean.to_csv(index=False), mode, city, day.isoformat(), grap, wage, source, exempt,
                   round(float(hourly["aqi"].sum())), round(float(hourly["apparent"].sum())),
                   round(float(hourly["rain_prob"].sum())))
            agent_run, from_store = None, False
            # One visitor at a time uses the AI. Others who arrive with the same inputs wait a moment and
            # then read the saved result, so a crowd costs one set of AI calls.
            locked = use_ai and ai_lock().acquire(timeout=90)
            try:
                if goal:
                    st.write("③ The agent is planning. It chooses its own tools:")
                    saved = store_get(("agent", goal, sig)) if use_ai else None
                    if saved:
                        from_store = True
                        st.write("&nbsp;&nbsp;&nbsp;⚡ Same inputs as an earlier run, so its saved steps are shown. "
                                 "No new AI call was needed.")
                        for kind, text in saved["events"]:
                            step_line(kind, text)
                        agent_run = saved["run"]
                    else:
                        events = []

                        def show(kind, text):
                            events.append((kind, text))
                            step_line(kind, text)

                        agent_run = br.run_with_fallback(
                            goal, clean, mode, city, day, use_ai=use_ai, on_event=show, grap_stage=grap, wage=wage,
                            get_hourly=hourly_for, get_ban=lambda d: ag.site_ban(city, d, mode, exempt))
                        if agent_run["planner"] == "gemini":  # only a real AI run is worth saving
                            store_put(("agent", goal, sig), {"run": agent_run, "events": events})
                    result = agent_run["result"]
                    st.write(f"④ Python checked the plan chosen by {agent_run['planner_name']}" if agent_run["used_ai"]
                             else "④ Python checked the plan. The standard safe plan is used")
                else:
                    st.write("③ Scoring every hour for heat, air quality and rain")
                    st.write("④ Re-planning each task and checking the rules")
                    result = ag.plan_day(clean, hourly, mode, grap_stage=grap, wage_per_hour=wage, ban=ban)
                core_ms = (time.perf_counter() - t0) * 1000

                st.write("⑤ Writing the supervisor report and worker alerts")
                out_key = ("out", sig, tuple(langs), tomorrow, agent_run is None,
                           result["plan"][["Group", "Task", "New", "Where", "Status"]].to_csv(index=False))
                outputs = store_get(out_key) if use_ai else None
                if outputs is None:
                    outputs = ag.write_outputs(result, langs, day, city, tomorrow, ai_report_enabled=agent_run is None)
                    if use_ai and outputs["used_ai"]:
                        store_put(out_key, outputs)
            finally:
                if locked:
                    ai_lock().release()

            # ---- metrics: never allowed to break the app ----
            kpis, alerts = None, []
            try:
                kpis = mt.run_kpis(result, clean)
                alerts = mt.product_alerts(
                    kpis, grap_selected=grap, grap_suggested=ag.suggest_grap_stage(hourly),
                    in_ncr=city in ag.NCR_CITIES, data_fallback=fallback is not None, tentative=tomorrow, mode=mode, ban=ban)
                record = mt.build_run_record(
                    result, clean, hourly, city=city, day=day, tomorrow=tomorrow, outputs=outputs, core_ms=core_ms,
                    total_ms=(time.perf_counter() - t0) * 1000, requested_live=requested_live,
                    data_fallback=fallback is not None, ai_enabled=use_ai)
                if agent_run:
                    record.update(agent_mode=True, agent_plan_adopted=agent_run["used_ai"],
                                  agent_llm_calls=0 if from_store else agent_run["llm_calls"],
                                  agent_planner=agent_run["planner"], served_from_store=from_store)
                mt.log_run(record)
            except Exception:
                pass

            status.update(label="Plan ready", state="complete", expanded=False)
        except Exception as exc:
            try:
                mt.log_failure(mode, city, type(exc).__name__, (time.perf_counter() - t0) * 1000, requested_live)
            except Exception:
                pass
            status.update(label="Something went wrong", state="error")
            st.error(f"Sorry, the agent hit a problem ({type(exc).__name__}). Please try again or use a demo weather source.")
            return

    st.session_state.bundle = dict(
        result=result, outputs=outputs, hourly=hourly, day=day, city=city, mode=mode,
        tentative=tomorrow, fallback=fallback, wage=wage, suggested_grap=ag.suggest_grap_stage(hourly),
        kpis=kpis, alerts=alerts, agent=agent_run, is_demo=not requested_live,
        welcome=bool(st.session_state.pop("welcome", False)),
    )


if run_clicked:
    run_agent(edited)


# ---------------------------------------------------------------- results
STATUS_COLORS = {
    "Moved": "rgba(59,130,246,0.18)", "Moved indoor": "rgba(59,130,246,0.18)",
    "Kept + breaks": "rgba(245,158,11,0.20)",
    ag.PART_STATUS: "rgba(59,130,246,0.18)",
    "Paused": "rgba(220,38,38,0.18)", "Banned (GRAP)": "rgba(220,38,38,0.18)",
    ag.ORDER_STATUS: "rgba(220,38,38,0.18)",
}
CLASS_COLORS = {"Safe": "#16a34a", "Caution": "#f59e0b", "Danger": "#dc2626",
                "Indoor": "#3b82f6", "Stopped": "#6b7280"}
SHOW_COLS = ["Group", "Task", "People", "Original", "New", "Where", "Status", "Breaks (min)", "Why"]


def build_gantt(plan: pd.DataFrame, day: date) -> go.Figure:
    base = pd.Timestamp(day)
    rows = []
    for _, r in plan.iterrows():
        label = f"{r['Group']} · {r['Task']}"
        s0, e0 = int(r["_s0"]), int(r["_e0"])
        before = "Indoor" if r["_loc0"] == "Indoor" else ag.LEVEL_NAME[int(r["_risk0"])]
        rows.append(dict(Row=label, Start=base + pd.Timedelta(minutes=s0), End=base + pd.Timedelta(minutes=e0),
                         Phase="Before", Status=before))
        if pd.isna(r["_s1"]):
            after, s1, e1 = "Stopped", s0, e0
        elif r["_loc1"] == "Indoor":
            after, s1, e1 = "Indoor", int(r["_s1"]), int(r["_e1"])
        else:
            after, s1, e1 = ag.LEVEL_NAME[int(r["_risk1"])], int(r["_s1"]), int(r["_e1"])
        rows.append(dict(Row=label, Start=base + pd.Timedelta(minutes=s1), End=base + pd.Timedelta(minutes=e1),
                         Phase="After", Status=after))
    g = pd.DataFrame(rows)
    fig = px.timeline(
        g, x_start="Start", x_end="End", y="Row", color="Status", facet_row="Phase",
        color_discrete_map=CLASS_COLORS,
        category_orders={"Phase": ["Before", "After"], "Row": list(dict.fromkeys(g["Row"]))},
    )
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(tickformat="%H:%M", title=None)
    fig.for_each_annotation(lambda a: a.update(text=f"<b>{a.text.split('=')[-1].upper()}</b>", font_size=14))
    fig.update_layout(height=170 + 30 * len(plan) * 2, margin=dict(l=0, r=0, t=30, b=0),
                      legend_title_text="", legend_orientation="h", legend_y=-0.08)
    return fig


def build_heatmap(table: pd.DataFrame, cfg_: dict) -> go.Figure:
    hours = list(range(cfg_["day_start"], cfg_["day_end"]))
    t = table.loc[hours]
    z = [t[c].tolist() for c in ("heat_lvl", "air_lvl", "rain_lvl", "overall")]
    text = [
        [f"{v:.0f}°" for v in t["apparent"]],
        [f"{v:.0f}" for v in t["aqi"]],
        [f"{v:.0f}%" for v in t["rain_prob"]],
        ["OK" if v == 0 else ("CARE" if v == 1 else "STOP") for v in t["overall"]],
    ]
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"{h:02d}:00" for h in hours],
        y=["Feels-like °C", "Est. AQI", "Rain chance", "OVERALL"],
        text=text, texttemplate="%{text}", textfont=dict(color="#0b0f19", size=13), zmin=0, zmax=2, showscale=False,
        colorscale=[[0, "#16a34a"], [1 / 3, "#16a34a"], [1 / 3, "#f59e0b"], [2 / 3, "#f59e0b"],
                    [2 / 3, "#dc2626"], [1, "#dc2626"]],
        xgap=3, ygap=3, hoverinfo="x+y+text",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=290, margin=dict(l=0, r=0, t=10, b=0))
    return fig


def style_plan(df: pd.DataFrame):
    def row_style(r):
        c = STATUS_COLORS.get(r["Status"], "")
        return [f"background-color: {c}" if c else ""] * len(r)
    return df.style.apply(row_style, axis=1)


# ---- voice: many outdoor workers cannot read a long message, so every alert can be played aloud ----
SPEECH = {"English": ("en-IN", "to"), "Hindi": ("hi-IN", "से"), "Kannada": ("kn-IN", "ರಿಂದ"), "Tamil": ("ta-IN", "முதல்")}
VOICE_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="color-scheme" content="light dark">
<style>
  html,body{margin:0;padding:0;background:transparent;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
  button{font:inherit;font-size:14px;padding:7px 14px;border-radius:8px;border:1px solid #475569;background:#475569;color:#fff;cursor:pointer}
  button:disabled{opacity:.5;cursor:default}
  span{margin-left:10px;font-size:13px;color:#8a8f98}
</style></head><body>
<button id="b" type="button">__LABEL__</button><span id="s"></span>
<script>
(function () {
  var lines = __LINES__, lang = "__LANG__", name = "__NAME__", label = "__LABEL__";
  var btn = document.getElementById("b"), note = document.getElementById("s");
  var synth = window.speechSynthesis;
  if (!synth || typeof SpeechSynthesisUtterance === "undefined") {
    btn.disabled = true; note.textContent = "Voice is not supported in this browser."; return;
  }
  function voiceFor() {
    var all = synth.getVoices() || [], want = lang.toLowerCase(), base = want.split("-")[0], loose = null;
    for (var i = 0; i < all.length; i++) {
      var l = String(all[i].lang || "").replace("_", "-").toLowerCase();
      if (l === want) { return all[i]; }
      if (!loose && l.split("-")[0] === base) { loose = all[i]; }
    }
    return loose;
  }
  function reset() { btn.textContent = label; }
  btn.onclick = function () {
    if (synth.speaking || synth.pending) { synth.cancel(); reset(); return; }
    var voice = voiceFor(), have = (synth.getVoices() || []).length;
    if (!voice && have) {
      note.textContent = "This device has no " + name + " voice. Try an Android phone, or add the voice in the device settings.";
      return;
    }
    note.textContent = "";
    synth.cancel();
    for (var i = 0; i < lines.length; i++) {
      var u = new SpeechSynthesisUtterance(lines[i]);
      u.lang = lang; u.rate = 0.9;
      if (voice) { u.voice = voice; }
      if (i === lines.length - 1) { u.onend = reset; }
      u.onerror = reset;
      synth.speak(u);
    }
    btn.textContent = "\\u23F9 Stop";
  };
  if ("onvoiceschanged" in synth) { synth.onvoiceschanged = function () { voiceFor(); }; }
  synth.getVoices();
})();
</script></body></html>"""
_SYMBOLS = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u2022*_#`]")
_RANGE = re.compile(r"(\d{1,2}:\d{2})\s*[-–]\s*(\d{1,2}:\d{2})")


def spoken_lines(text: str, lang: str) -> list[str]:
    """The alert as short lines for a voice: no bullets or emoji, and '12:00-16:00' read as '12:00 to 16:00'."""
    word = SPEECH[lang][1]
    lines = [_RANGE.sub(rf"\1 {word} \2", _SYMBOLS.sub(" ", line)).strip() for line in text.splitlines()]
    return [re.sub(r"\s+", " ", line) for line in lines if line]


def voice_html(text: str, lang: str) -> str:
    # The alert text may come from an AI model or from the roster, so it goes in only as JSON data that the
    # script hands to the voice. It is never placed in the page as HTML.
    data = json.dumps(spoken_lines(text, lang), ensure_ascii=False)
    data = data.replace("</", "<\\/").replace("<!--", "<\\!--").replace("\u2028", " ").replace("\u2029", " ")
    return (VOICE_HTML.replace("__LINES__", data).replace("__LANG__", SPEECH[lang][0])
            .replace("__NAME__", lang).replace("__LABEL__", f"🔊 Listen in {lang}"))


def show_agent_tab(ar: dict, unit: str):
    st.markdown(f"**Goal:** {ar['goal']}")
    if ar["planner"] == "rules":
        why = ag.AI_PROBLEMS.get(ar.get("ai_problem") or "", "No AI key is set.")
        st.info(f"**Planned by the built-in rule planner.** {why} It reads simple time limits from the goal and "
                "uses the same tools and the same safety guard as the AI model.")
    if ar["used_ai"]:
        st.success(f"The plan from {ar['planner_name']} (attempt {ar['chosen']}) passed all 4 Python safety checks "
                   "and is the plan shown.")
        if ar["guard_note"]:
            st.caption(ar["guard_note"])
    else:
        (st.info if "chose the standard plan" in ar["guard_note"] else st.warning)(
            ar["guard_note"] or "The standard safe plan is shown.")
    fin = ar["final"]
    if fin["summary"]:
        st.markdown("**What the agent decided** " + ("(written by Gemini)" if ar["final_by"] == "gemini"
                                                     else "(written by Python from the checked plan)"))
        st.markdown(fin["summary"])
    for point in fin["decisions"]:
        st.markdown(f"- {point}")
    if fin["tradeoffs"]:
        st.info(f"**Trade-off:** {fin['tradeoffs']}")
    if ar["unverified_times"]:
        st.warning("**Word check:** the AI's text mentions " + ", ".join(ar["unverified_times"])
                   + ", which is not in any tool result. Trust the schedule table, not that sentence.")
    elif ar["final_by"] == "gemini":
        st.caption("✅ Word check: every clock time in the AI's text was found in the tool results.")
    if ar["tomorrow"]:
        st.markdown("**Options for tomorrow** (forecast, checked by Python)")
        stretch(st.dataframe, pd.DataFrame(ar["tomorrow"]).fillna(""), hide_index=True)

    st.markdown("**Every attempt, side by side**")
    stretch(st.dataframe, br.attempts_table(ar).rename(columns={
        "Paid hours protected": f"{unit} protected", "Paid hours lost": f"{unit} lost"}), hide_index=True)
    base, got = ar["attempts"][0], ar["attempts"][ar["chosen"]]
    if ar["used_ai"]:
        c1, c2, c3 = st.columns(3)
        c1.metric("AI calls used" if ar["planner"] == "gemini" else "Planner steps", ar["llm_calls"])
        c2.metric("Plans tried", len(ar["attempts"]) - 1)
        diff = got["paid_hours_protected"] - base["paid_hours_protected"]
        c3.metric(f"{unit} protected vs standard rules", f"{diff:+.0f}")
        st.caption("A lower number than the standard rules is normal when your goal adds limits, "
                   "such as a deadline. The table shows what each limit costs.")
    st.caption("🛡️ The planner can only choose settings. It has no way to schedule work in a danger hour or to "
               "switch off GRAP or a government ban, and a plan that fails a safety check is never shown.")
    with st.expander("Full step-by-step trace"):
        for step in ar["trace"]:
            st.markdown(f"**Step {step['step']}** 🧠 {step['thought'] or '-'}")
            for call in step["calls"]:
                st.markdown(f"🔧 `{call['tool']}`")
                st.json(call["result"], expanded=False)


bundle = st.session_state.get("bundle")
if bundle and bundle["mode"] == mode:
    res, out = bundle["result"], bundle["outputs"]
    m, plan = res["metrics"], res["plan"]
    cfg_ = ag.MODES[bundle["mode"]]
    site = bundle["mode"] == "Construction Site"
    unit = "Paid hours" if site else "Student-hours"

    st.divider()
    if bundle.get("welcome"):
        st.info("👋 **This is a sample day, already planned for you.** A building site in Gurugram on a synthetic "
                "smog day with GRAP Stage 3, and the goal shown above. Change anything on the left, or pick "
                "**Live forecast** under Weather data, then press **Run ShiftKavach Agent**.")
    st.subheader(f"Plan for {bundle['city']} · {bundle['day'].strftime('%A, %d %b %Y')}")
    if bundle["tentative"]:
        st.info("🕒 Tomorrow's plan is **tentative** - it is based on a forecast. "
                "Press **Run** again at about 6 AM to refresh it with the latest data before the shift starts.")
    if bundle["fallback"]:
        st.warning(bundle["fallback"])
    st.caption(f"Data: {res['source']}. AQI is estimated from model PM2.5 (not a government monitor) - "
               "always follow official CAQM / IMD orders.")
    now = datetime.now(IST)
    if (not bundle.get("is_demo") and bundle["day"] == now.date()
            and (plan["_s1"].dropna() < now.hour * 60 + now.minute).any()):
        st.warning(f"It is already {now.strftime('%H:%M')}, so some of today's slots have passed. "
                   "Choose **Tomorrow** in the sidebar to plan ahead.")
    for al in bundle.get("alerts") or []:
        text = f"**{al.message}** {al.action}"
        (st.error if al.level == "critical" else st.warning if al.level == "warning" else st.info)(text)
    if (bundle["mode"] == "School Sports Ground" and bundle["city"] in ag.NCR_CITIES
            and st.session_state.grap >= 3):
        st.caption("ℹ️ At GRAP Stage 3+ Delhi-NCR schools may face extra restrictions "
                   "(e.g. hybrid mode for younger classes). Check the latest government order.")

    # ---- metric cards
    cols = st.columns(4)
    cards = [
        ("Danger person-hours avoided", f"{m['danger_ph_avoided']:.0f}",
         f"{m['danger_ph_before']:.0f} → {m['danger_ph_after']:.0f}"),
        ("Tasks re-planned" if site else "Activities re-planned", f"{m['moved'] + m['moved_indoor']}",
         f"{m['moved']} moved · {m['moved_indoor']} indoors"
         + (f" · {m['partial']} in part" if m.get("partial") else "")),
        ("Paused / banned", f"{m['paused'] + m['banned']}",
         f"{m['banned']} by rule · {m['paused']} no safe slot"),
        (f"{unit} protected", f"{m['paid_hours_protected']:.0f}",
         f"≈ ₹{m['wage_protected']:,}" if bundle["wage"] else f"{m['with_breaks']} with extra breaks"),
    ]
    for col, (label, value, sub) in zip(cols, cards):
        with col, st.container(border=True):
            st.metric(label, value)
            st.caption(sub)

    ar = bundle.get("agent")
    tab_names = ["📅 New schedule", "🌡️ Hour-by-hour risk", "💬 Worker alerts", "📝 Supervisor report", "📊 Metrics & trust"]
    tabs = list(st.tabs((["🧠 Agent reasoning"] if ar else []) + tab_names))
    if ar:
        with tabs.pop(0):
            show_agent_tab(ar, unit)
    t_plan, t_risk, t_alert, t_report, t_metrics = tabs

    with t_plan:
        stretch(st.plotly_chart, build_gantt(plan, bundle["day"]))
        stretch(st.dataframe, style_plan(plan[SHOW_COLS]), hide_index=True)
        st.download_button("⬇ Download new schedule (CSV)",
                           plan[SHOW_COLS].to_csv(index=False).encode("utf-8"),
                           file_name="shiftkavach_schedule.csv", mime="text/csv")
        if m["paused"] or m["banned"]:
            st.caption(("" if res.get("ban") else "Stopped crews should be reassigned to indoor or non-dust work. ")
                       + f"{unit} at risk: {m['paid_hours_at_risk']:.0f}"
                       + (f" (≈ ₹{m['wage_at_risk']:,})." if bundle["wage"] else "."))

    with t_risk:
        profile = st.radio("Show risk for", ["Heavy", "Light"], horizontal=True, key="profile",
                           format_func=lambda x: f"{x} work")
        stretch(st.plotly_chart, build_heatmap(res["tables"][profile], res.get("limits") or cfg_))
        c1, c2, c3 = st.columns(3)
        c1.metric("Peak feels-like", f"{m['peak_feels_like']:.0f}°C")
        c2.metric("Peak estimated AQI", f"{m['peak_aqi']:.0f} ({m['peak_aqi_cat']})")
        c3.metric("Peak rain chance", f"{m['peak_rain']:.0f}%")
        prof = profile.lower()
        box = st.success if m[f"safe_{prof}"] else st.warning if m[f"usable_{prof}"] else st.error
        box(f"Hours for {prof} outdoor work: {ag.window_text(m, prof)}"
            + (" (weather only - the construction ban still applies)" if res.get("ban") else ""))

    with t_alert:
        sources = out.get("alert_source") or {}
        if out["used_ai"]:
            st.caption("✨ Gemini polished the wording. Python then checked every time and number against the plan. "
                       "A language that fails the check falls back to the built-in wording.")
        else:
            st.caption("Built-in wording, checked in advance. "
                       + ("The AI wording was not available for this run." if ag.ai_available()
                          else "Add a Gemini key for AI-polished wording."))
        for lang, msg in out["alerts"].items():
            st.markdown(f"**{lang}**" + (f" · {sources[lang]}" if lang in sources and out["used_ai"] else ""))
            code_block(msg)
            c1, c2 = st.columns(2)
            with c1:
                if lang in SPEECH:
                    html_frame(voice_html(msg, lang), 60)
            with c2:
                st.link_button(f"📲 Send the {lang} alert on WhatsApp", "https://wa.me/?text=" + quote(msg),
                               help="Opens WhatsApp with this message typed. You choose the group and press send.")
        st.caption("🔊 Listen reads the alert aloud for workers who cannot read a long message. It uses the "
                   "voices installed on the device, so a language plays only where its voice exists.")
        all_text = "\n\n".join(f"=== {k} ===\n{v}" for k, v in out["alerts"].items())
        st.download_button("⬇ Download all alerts (TXT)", all_text.encode("utf-8"),
                           file_name="shiftkavach_alerts.txt", mime="text/plain")

    with t_report:
        note = out.get("ai_note") or ""
        if ar and ar["final"]["summary"]:
            st.markdown("**Agent's decision** " + ("(written by Gemini)" if ar["final_by"] == "gemini"
                                                   else "(written by Python from the checked plan)"))
            st.markdown(ar["final"]["summary"])
        if note:
            st.info(note)
            st.caption("✨ Note written by Gemini. Python checked that it uses only numbers from the report below.")
        st.markdown(out["report"])
        st.download_button("⬇ Download report (Markdown)",
                           ((note + "\n\n---\n\n") if note else "").encode("utf-8") + out["report"].encode("utf-8"),
                           file_name="shiftkavach_report.md", mime="text/markdown")
    with t_metrics:
        k = bundle.get("kpis")
        if k:
            st.markdown("**Safety checks on this plan**")
            inv = k["invariants"]
            if k["invariants_ok"]:
                st.success("All 4 internal safety checks passed: no danger hours left, no GRAP breach, no double-booking, no window violation.")
            else:
                st.error("A safety check failed - do not rely on this plan.")
            stretch(st.dataframe, pd.DataFrame({"Check": ["Danger person-hours left", "GRAP violations left", "New double-bookings", "Window / shift violations"],
                                                "Count (must be 0)": list(inv.values())[:4]}), hide_index=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("Exposure reduction", f"{k['exposure_reduction_pct']:.0f}%")
            c2.metric("Roster changed", f"{k['tasks_changed_pct']:.0f}%")
            c3.metric("Avg shift of moved tasks", f"{k['mean_shift_min']:.0f} min")

        st.markdown("**Stress test: try to break the safety rules yourself**")
        st.caption("Plans 40 random days on the spot: random rosters, weather, GRAP stages, bans and wild settings "
                   "such as an AI model might ask for. It counts the plans that break a safety rule.")
        if st.button("🧪 Run 40 random safety tests now"):
            with st.spinner("Planning 40 random days..."):
                try:
                    st.session_state.fuzz = mt.fuzz_safety(40)
                except Exception:
                    st.session_state.fuzz = None
                    st.warning("The stress test could not run just now. Please try again.")
        fz = st.session_state.get("fuzz")
        if fz:
            (st.success if fz["failed"] == 0 else st.error)(
                f"{fz['plans']} random days planned in {fz['seconds']} s: **{fz['failed']} broke a safety rule.** "
                f"{fz['tasks_moved']} tasks were moved and {fz['tasks_stopped']} were stopped along the way.")

        st.markdown("**Error budget - last 30 days** (this app's own run history)")
        try:
            rep_df = mt.slo_report(mt.load_log(), mt.load_verification())
            stretch(st.dataframe, rep_df, hide_index=True)
            for al in mt.system_alerts(rep_df):
                (st.error if al.level == "critical" else st.warning)(f"**{al.code}** {al.message} {al.action}")
        except Exception:
            st.caption("No history yet - run the agent a few times.")
        st.caption("Accuracy rows stay empty until you log forecast-vs-observed checks with metrics.verify_forecast(). "
                   "History is stored in metrics_log.jsonl next to the app (it resets when a cloud app is redeployed).")
        with st.expander("What every metric means"):
            stretch(st.dataframe, pd.DataFrame([{"ID": x.id, "Metric": x.name, "Type": x.category, "Definition": x.what,
                                                 "Target (proposed)": x.target} for x in mt.METRICS]), hide_index=True)
else:
    st.info("👆 Press **Run ShiftKavach Agent** or the **One-click demo** in the sidebar to see a plan.")

st.divider()
st.caption("ShiftKavach gives planning guidance, not medical or legal advice. Thresholds are simple editable "
           "rules in agent.py. Weather and air data: Open-Meteo (CC-BY 4.0), incl. Copernicus CAMS.")

# ---------------------------------------------------------------- AI status (sidebar, filled last)
with ai_slot.container():
    s = ag.ai_status()
    if not s["key"]:
        st.info("**AI model: off.** No Gemini key is set, so the built-in planner and wording are used. "
                "Everything still works.")
    elif s["model"]:
        st.success(f"**AI model: on** · {s['model']}", icon="✨")
    elif s["problem"]:
        st.warning(f"**AI model: not answering.** {s['problem_text']} The built-in planner is used meanwhile.")
    else:
        st.success("**AI key found.** The model is chosen on the first run.", icon="✨")
    chk = st.session_state.get("ai_check")
    if chk:
        st.caption(f"Last check: ✅ {chk['model']} answered." if chk["ok"] else f"Last check: ❌ {chk['text']}")
