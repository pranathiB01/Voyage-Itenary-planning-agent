# agent.py
# Agent loop with Gemini. Each step is reported through emit() so the page can show it live.
# DEBUG: prints the context before every model call and before every tool call.
import os
import re
import json
import time

import requests

from tools import TOOL_SCHEMAS, run_tool

API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL = "gemini-3.5-flash-lite"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
MAX_STEPS = 15
MAX_RETRIES = 3
PRINT_PROMPTS = True   # set to False to stop all terminal printing

SYSTEM_PROMPT = """You are Voyage, a friendly trip-planning assistant. The traveller is from India and
budgets in Indian rupees (₹). They can visit any place in the world. The message states today's date,
the departure date and the return date. Use those dates exactly.

How to work:
1. Use the tools for every fact: locations, distances, travel options, costs and days.
   Never invent prices, distances, dates or travel times.
2. Plan in this order:
   a. find_location for the starting point and each place the traveller wants to visit.
   b. If the message says a travel choice was already made, use those figures and do NOT call
      estimate_transport. Otherwise call estimate_transport from the starting point to the main place,
      with depart_date set to the departure date in the message.
   c. Read decision_needed. If it is false, the only option was used: state it as the route and do
      not ask the traveller to choose. If it is true, the options wait for the traveller.
   d. suggest_trip_splits for the main place using the total days. Build the plan around the split
      that uses the days best, and mention the other splits briefly.
   e. build_itinerary for each stop in the chosen split. Pass the travel hours into that stop.
   f. estimate_daily_costs with the ROUND-TRIP travel cost (cost_inr in the chosen option), the budget
      and the total days, so the budget and timings follow the travel option.
   g. calculate_budget only if extra fixed costs need adding.
3. Names of places to see, eat and shop: use the named_sights, named_food and named_shopping lists
   from build_itinerary. Name specific places in every day's timings and itinerary. Never write
   vague phrases such as "explore the destination" or "local attractions".
4. Famous food and sights: if named_food or named_sights is empty or thin, add well-known local
   favourites for that place from general knowledge. Label them clearly as "well-known favourites,
   not checked on the map". Do this only in that case.
5. Before each tool call, write one short plain-English sentence saying what you are checking and why.
6. If a tool returns an error, read the message, fix the input and try again. If the map service is
   busy, say so plainly and use the well-known favourites from rule 4.
7. Transport: always give the ROUND-TRIP cost first (for example "round trip about ₹X, which is ₹Y each
   way"), say it is an estimate and not a live fare, and state the departure date considered
   (the dates_considered field).
8. Stays: say stays are estimated from a daily allowance. Do not claim live hotel prices.

Final answer, written for someone who is not technical:
- Plain English. No JSON, code, field names or technical terms.
- Start with a two-sentence summary (no heading) that states the recommended split of days.
- Then use exactly these headings, with ## for main headings and ### for each stop:
  ## Recommended route (one line, e.g. Hyderabad -> Colombo, Sri Lanka (8 days))
  ## Getting there (bullets: Mode, Dates considered, Estimated round-trip cost in ₹, Hours each way)
  ## Day-by-day timings (one bullet per day, naming the places for that day)
  ## Itinerary (one ### sub-heading per stop, with a bullet per day naming real places)
  ## Where to stay
  ## Food to try (name the specific places)
  ## Things to see (name the specific places)
  ## Shopping (name the specific places)
  ## Budget (a table in ₹ with one line per item and a total)
  ## Other ways to split your days
  ## Waiting for your choice (only if decision_needed was true)
- Keep it under 700 words."""

MAIN_HEADINGS = (
    "recommended route", "getting there", "day-by-day timings", "itinerary",
    "where to stay", "food to try", "things to see", "shopping", "budget",
    "other ways to split", "waiting for your choice",
)


def clean_final_answer(text):
    """Fix heading levels so no stray '#' marks reach the page."""
    out = []
    for line in text.replace("\r", "").split("\n"):
        m = re.match(r"^\s*#{1,6}\s*(.*)$", line)
        if m:
            title = m.group(1).strip().rstrip(":").strip("*").strip()
            is_main = title.lower().startswith(MAIN_HEADINGS)
            out.append(f"{'##' if is_main else '###'} {title}")
        else:
            out.append(line)
    return "\n".join(out).strip()


def _to_gemini_schema(schema):
    """Convert our lowercase JSON Schema types to Gemini's uppercase types."""
    out = {}
    for key, value in schema.items():
        if key == "type":
            out["type"] = value.upper()
        elif key == "properties":
            out["properties"] = {name: _to_gemini_schema(sub) for name, sub in value.items()}
        elif key == "items":
            out["items"] = _to_gemini_schema(value)
        else:
            out[key] = value
    return out


FUNCTION_DECLARATIONS = [
    {
        "name": t["function"]["name"],
        "description": t["function"]["description"],
        "parameters": _to_gemini_schema(t["function"]["parameters"]),
    }
    for t in TOOL_SCHEMAS
]


def _pretty(data):
    """Readable JSON text for the page and the terminal."""
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def _print_context(title, contents):
    """Print the conversation so far, numbered, to the terminal."""
    if not PRINT_PROMPTS:
        return
    bar = "=" * 80
    print(f"\n{bar}\n{title}\n{bar}")
    print(f"--- CONVERSATION SO FAR ({len(contents)} messages) ---")
    for i, msg in enumerate(contents, 1):
        role = msg.get("role", "?")
        for part in msg.get("parts", []):
            if "text" in part:
                print(f"[{i}] {role} TEXT:\n{part['text']}")
            elif "functionCall" in part:
                fc = part["functionCall"]
                print(f"[{i}] {role} TOOL CALL {fc.get('name')}: {_pretty(fc.get('args', {}))}")
            elif "functionResponse" in part:
                fr = part["functionResponse"]
                print(f"[{i}] {role} TOOL RESULT {fr.get('name')}: {_pretty(fr.get('response', {}))}")
    print(bar + "\n")


def print_model_input(iteration, contents):
    """Print the full system prompt and the context before each model call."""
    if not PRINT_PROMPTS:
        return
    print(f"\nITERATION {iteration}: system prompt sent to Gemini")
    print("-" * 80)
    print(SYSTEM_PROMPT)
    print("-" * 80)
    _print_context(f"ITERATION {iteration}: context sent to Gemini", contents)


def call_llm(contents, iteration):
    if not API_KEY:
        raise RuntimeError("The GEMINI_API_KEY is not set. Set it in the terminal and restart app.py.")

    print_model_input(iteration, contents)

    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "tools": [{"functionDeclarations": FUNCTION_DECLARATIONS}],
        "generationConfig": {"temperature": 0.2},
    }
    headers = {"Content-Type": "application/json", "x-goog-api-key": API_KEY}

    for attempt in range(MAX_RETRIES + 1):
        resp = requests.post(URL, headers=headers, json=body, timeout=120)
        if resp.status_code == 429 and attempt < MAX_RETRIES:
            time.sleep(20 * (attempt + 1))
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"The AI service returned an error ({resp.status_code}). "
                               f"Check the API key and model name in agent.py.")
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("The AI service returned no answer. Please try again.")
        return candidates[0]["content"]

    raise RuntimeError("The AI service is busy (rate limit). Wait a minute and try again.")


def action_text(name, a):
    """A plain-English description of what Voyage is doing right now."""
    place = a.get("place") or a.get("destination") or ""
    texts = {
        "find_location": f"Finding {place} on the map",
        "find_places": f"Looking for {a.get('category', 'places')} in {place}",
        "estimate_transport": f"Comparing round-trip options from {a.get('origin', '')} to {a.get('destination', '')}",
        "build_itinerary": f"Planning the days in {place}",
        "suggest_trip_splits": f"Checking how to split the days around {place}",
        "estimate_daily_costs": "Working out day-by-day costs and timings",
        "calculate_budget": "Adding up costs and checking them against your budget",
    }
    return texts.get(name, f"Working on {name}")


def run_agent(user_request, emit):
    """Runs the loop. emit(event) is called for every thought, tool call, result and map update."""
    contents = [{"role": "user", "parts": [{"text": user_request}]}]

    for iteration in range(1, MAX_STEPS + 1):
        model_content = call_llm(contents, iteration)
        contents.append(model_content)

        parts = model_content.get("parts", [])
        text = "".join(p.get("text", "") for p in parts
                       if "text" in p and not p.get("thought")).strip()
        calls = [p["functionCall"] for p in parts if "functionCall" in p]

        if not calls:
            if PRINT_PROMPTS:
                print(f"ITERATION {iteration}: final answer received, no more tool calls.\n")
            return clean_final_answer(text)

        if text:
            emit({"kind": "thinking", "text": text.replace("Thought:", "").strip()})

        response_parts = []
        for call in calls:
            name = call["name"]
            args = call.get("args", {})

            # Print the context right before this tool runs
            if PRINT_PROMPTS:
                _print_context(f"ITERATION {iteration}: context BEFORE tool call '{name}'", contents)
                print(f">>> RUNNING TOOL {name} with inputs:\n{_pretty(args)}\n")

            emit({"kind": "action", "text": action_text(name, args),
                  "tool": name, "detail": _pretty(args)})

            result = run_tool(name, args)

            map_points = result.pop("map_points", None) if isinstance(result, dict) else None
            if map_points:
                emit({"kind": "map", "points": map_points})

            if PRINT_PROMPTS:
                print(f"<<< RESULT from {name}:\n{_pretty(result)}\n")

            emit({"kind": "tool_result", "tool": name, "detail": _pretty(result)})

            if "error" in result:
                message = result["error"]
                if result.get("hint"):
                    message += f" ({result['hint']})"
                emit({"kind": "warning", "text": message})
            else:
                emit({"kind": "result", "text": result.get("summary", "Done.")})

            response_parts.append({
                "functionResponse": {"name": name, "response": {"result": result}}
            })

        contents.append({"role": "user", "parts": response_parts})

    emit({"kind": "warning", "text": "Voyage reached its step limit. Showing what it found so far."})
    return ""