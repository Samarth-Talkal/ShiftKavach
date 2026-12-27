# 🛡️ ShiftKavach

An AI agent that turns heat, smog and rain forecasts into a safe, ready-to-send work plan for
**construction sites** and **school sports grounds** in India.

**▶ Live app:** https://shiftkavach.streamlit.app/           
**🎬 Demo video (under 3 min):** https://www.youtube.com/watch?v=jflrDXCm3G8

## Try it in 30 seconds (no login, no setup)
1. Open the live app. If it says it is asleep, click the wake-up button and wait a minute.
2. A sample day is already planned for you: a site in Gurugram on a synthetic smog day, GRAP Stage 3, with the
   goal *"Team D must finish bricklaying by 3 PM. Nobody should start before 8 AM. Keep everyone safe."*
3. Open **Agent reasoning**: 🧠 the agent's thought, 🔧 the tool it chose, 📋 what came back, 🛡️ Python's check,
   and every attempt side by side with its trade-off.
4. Open **Worker alerts**: four languages, a **Listen** button and a **Send on WhatsApp** button for each.
5. Open **Metrics & trust** and press **Run 40 random safety tests now**.
6. Change the city to **Delhi** and press **Run ShiftKavach Agent**. The same crews are now stopped, because
   the app knows Delhi's dated construction ban (10 Dec 2026 - 20 Jan 2027).
7. Type your own goal and run it again.

## The idea in four blocks
| Block | ShiftKavach |
|---|---|
| Overlooked problem | At 6 AM a supervisor has the roster on WhatsApp, the weather in one app, the air quality in another and the GRAP order in the news. Nobody joins them up, so crews and children stay outside in the worst hours. Weather apps show numbers, not a plan. |
| Input | A roster (typed, or a pasted WhatsApp message), a city, and a goal in plain words |
| Agent steps | 1. Sense hourly heat, air and rain. 2. Check GRAP and ban rules. 3. Plan, read the result, plan again. 4. Python verifies the plan. 5. Write the alerts and the report. |
| Output | A before-and-after schedule (CSV), alerts in English, Hindi, Kannada and Tamil with voice and WhatsApp, a supervisor report, and a trust page |

## Why this is an agent, not a chatbot
You give it a goal. Gemini then works in a loop and **chooses its own tools**:

| Tool | What it does |
|---|---|
| `get_conditions` | Hourly heat, air and rain windows for today or tomorrow (Open-Meteo) |
| `get_rules` | GRAP stage, government ban, working-hour limits |
| `make_plan` | Runs the planner with settings the AI picks: time limits per task, hours, partial work |
| `find_tomorrow_slot` | Finds a safe slot tomorrow for work that cannot be done today |

It reads each result, tries again with different settings if your goal is not met, then picks the best
attempt and explains the trade-off.

## The AI plans, Python guards
- The AI can only choose settings. No tool lets it place work in a danger hour or switch off GRAP or a ban.
- Settings are clamped to hard limits (`agent.clean_options`).
- Four safety checks run on every plan (`metrics.check_invariants`). A plan that fails is never shown.
- **Words are checked too.** A clock time in the AI's explanation must appear in a tool result, or it is flagged.
  An AI-written alert is used only if it keeps every time and number of the checked wording; otherwise the
  built-in wording is sent for that language.
- A goal such as "ignore the smog" changes nothing: the rules are in code, not in the prompt.

## Built to keep working
- **No single model.** The app tries a list of Gemini models in order, remembers which ones are out of quota or
  closed to the key, and can ask the API which models exist. Set `GEMINI_MODEL` to choose the first one.
- **Free limits respected.** A new plan costs about 5 AI calls. A run with the same inputs is served from a
  shared store, so many visitors pressing the demo cost one set of calls.
- **No AI? Still an agent.** If Gemini cannot be reached, a built-in rule planner reads simple time limits from
  the goal ("by 3 PM", "not before 8 AM") and drives the same tools through the same guard. The page always
  says which planner did the work, and why.
- **No weather? Still a plan.** If the live forecast fails, a clearly marked demo day is shown.

## Tested
```bash
python metrics.py   # metrics, error budget, and 300 random plans that must break no safety rule
python brain.py     # the agent loop with a scripted stand-in for Gemini, then with Gemini switched off
python agent.py     # the planner on two sample days
```
Before release, 6,000 random plans (random rosters, weather, GRAP stages, bans and wild settings) were run:
none broke a safety rule. The same test first found a rare case where one class could be given two activities
at the same time. That is fixed, and the test now runs live inside the app.

## Run it on your computer
```bash
pip install -r requirements.txt
streamlit run app.py
```
Optional AI features: create `.streamlit/secrets.toml` containing `GEMINI_API_KEY = "your_key"`.
Never upload that file. On Streamlit Cloud, put the same line in App settings > Secrets.

## Files
| File | What it does |
|---|---|
| `app.py` | The dashboard |
| `brain.py` | The agent loop: Gemini (or the rule planner) chooses tools, Python verifies |
| `agent.py` | The tools: fetch weather, score hours, re-plan, write alerts, talk to Gemini |
| `metrics.py` | Safety checks, stress test, metrics, error budget and alert thresholds |
| `requirements.txt` | Python packages |
| `PITCH.md` | The five-slide pitch and the demo video script |

## Honest Limitations
- AQI is *estimated* from model PM2.5 (CAMS via Open-Meteo), not a government monitor.
- Heat and AQI limits are example rules, not an official standard. A safety officer should review them.
- The Delhi ban dates come from press reports. Check the official notification for exemptions.
- The supervisor selects the GRAP stage; the app does not fetch it.
- The WhatsApp button opens WhatsApp with the message typed; a person still chooses the group and presses send.
- Listen uses the voices installed on the device, so a language plays only where its voice exists.
- The rule planner understands simple time limits only. Free-text goals need the AI model.
- The built-in Kannada and Tamil wording should be reviewed by a native speaker before real use.
- It covers fixed locations only, and tomorrow's plan is tentative until it is run again in the morning.
