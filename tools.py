# tools.py
# Tools that fetch live map data for any place in the world, plus budget calculations.
# Each tool returns a plain-English "summary" for the traveller and raises ToolError
# with a helpful message when something goes wrong.
import math
import time
from datetime import date, datetime, timedelta

import requests

from data import cache_get, cache_set, REVIEW_QUEUE

HEADERS = {"User-Agent": "voyage-trip-planner/1.0 (class assignment)"}
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
ROAD_SPEED_KMH = 45
_last_call = {"nominatim": 0.0, "overpass": 0.0}


class ToolError(Exception):
    """The message is shown to the traveller and sent back to the model."""


# ---------- Shared helpers ----------
def _throttle(service, gap_seconds):
    wait = gap_seconds - (time.time() - _last_call[service])
    if wait > 0:
        time.sleep(wait)
    _last_call[service] = time.time()


def _km(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between two coordinates."""
    r = 6371
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _rupees(n):
    return f"₹{int(round(n)):,}"


def _latlon(element):
    if "lat" in element and "lon" in element:
        return element["lat"], element["lon"]
    center = element.get("center")
    if center:
        return center["lat"], center["lon"]
    return None


def _road_hours(km):
    return round(km * 1.3 / ROAD_SPEED_KMH, 1)


def _parse_date(text, field):
    try:
        return datetime.strptime(str(text), "%Y-%m-%d").date()
    except (TypeError, ValueError):
        raise ToolError(f"{field} must be a date in YYYY-MM-DD format, e.g. 2027-01-05.")


def _overpass(query):
    """Ask the map database for places. Tries three free servers, with pauses between rounds."""
    _throttle("overpass", 2.0)
    for attempt in range(2):
        for url in OVERPASS_URLS:
            try:
                r = requests.post(url, data={"data": query}, headers=HEADERS, timeout=40)
                if r.status_code in (429, 502, 503, 504):
                    continue
                r.raise_for_status()
                return r.json().get("elements", [])
            except (requests.RequestException, ValueError):
                continue
        time.sleep(6 * (attempt + 1))
    raise ToolError("The free map database is busy at the moment. Voyage tried three servers. "
                    "Place names for this stop are unavailable for now, so the plan will use "
                    "well-known local favourites instead. Try again in a few minutes for map data.")


def geocode(place):
    """Turn any place name into coordinates and country. Cached."""
    key = "geo:" + place.strip().lower()
    cached = cache_get(key)
    if cached:
        return cached

    _throttle("nominatim", 1.1)
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": place, "format": "json", "limit": 1, "addressdetails": 1},
            headers=HEADERS, timeout=15,
        )
        r.raise_for_status()
        hits = r.json()
    except requests.RequestException:
        raise ToolError("The map service is busy or unreachable. Wait a few seconds and try again.")

    if not hits:
        raise ToolError(f"Could not find '{place}' on the map. Try a fuller name, "
                        f"such as 'Darjeeling, West Bengal, India' or 'Kandy, Sri Lanka'.")

    h = hits[0]
    addr = h.get("address", {})
    result = {
        "name": h["display_name"].split(",")[0].strip(),
        "full_name": h["display_name"],
        "lat": float(h["lat"]),
        "lon": float(h["lon"]),
        "country": addr.get("country", "Unknown country"),
        "country_code": addr.get("country_code", ""),
    }
    cache_set(key, result)
    return result


CATEGORY_FILTERS = {
    "food": ['["amenity"~"^(restaurant|cafe|fast_food)$"]'],
    "shopping": ['["shop"]', '["amenity"="marketplace"]'],
    "viewpoints": ['["tourism"="viewpoint"]'],
    "sights": ['["tourism"~"^(attraction|museum|zoo|theme_park)$"]', '["historic"]'],
    "hotels": ['["tourism"~"^(hotel|guest_house|hostel)$"]'],
}
CATEGORY_LABELS = {
    "food": "places to eat",
    "shopping": "shopping spots",
    "viewpoints": "viewpoints",
    "sights": "sights and attractions",
    "hotels": "places to stay",
}


def _kind(tags):
    raw = tags.get("cuisine") or tags.get("amenity") or tags.get("shop") \
        or tags.get("tourism") or tags.get("historic") or "place"
    return raw.replace("_", " ").replace(";", ", ").capitalize()


def _nearby(loc, category, limit=8, radius_m=10000):
    """Named places of one category near a location, closest first, with coordinates. Cached."""
    key = f"poi2:{round(loc['lat'], 3)}:{round(loc['lon'], 3)}:{category}:{radius_m}"
    cached = cache_get(key)
    if cached is not None:
        return cached[:limit]

    parts = "".join(
        f'nwr{f}["name"](around:{radius_m},{loc["lat"]},{loc["lon"]});'
        for f in CATEGORY_FILTERS[category]
    )
    elements = _overpass(f"[out:json][timeout:25];({parts});out center 80;")

    items, seen = [], set()
    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name")
        pos = _latlon(el)
        if not name or pos is None or name in seen:
            continue
        seen.add(name)
        items.append({
            "name": name,
            "kind": _kind(tags),
            "km": round(_km(loc["lat"], loc["lon"], pos[0], pos[1]), 1),
            "lat": round(pos[0], 5),
            "lon": round(pos[1], 5),
        })
    items.sort(key=lambda x: x["km"])
    items = items[:20]
    cache_set(key, items)
    return items[:limit]


def _pick(items, start, count):
    """Take `count` names from a list, wrapping around, to spread picks across days."""
    names = [i["name"] for i in items] if items and isinstance(items[0], dict) else list(items)
    if not names:
        return []
    return [names[(start + k) % len(names)] for k in range(min(count, len(names)))]


# ---------- Tool 1: find_location ----------
def find_location(place):
    loc = geocode(place)
    return {**loc, "summary": f"Found {loc['name']} in {loc['country']}."}


# ---------- Tool 2: find_places ----------
def find_places(place, category):
    cat = category.strip().lower()
    if cat not in CATEGORY_FILTERS:
        raise ToolError(f"Unknown category '{category}'. Use one of: {', '.join(CATEGORY_FILTERS)}.")
    loc = geocode(place)
    items = _nearby(loc, cat)
    label = CATEGORY_LABELS[cat]
    if not items:
        return {"place": loc["name"], "category": cat, "items": [],
                "summary": f"No named {label} were found within 10 km of {loc['name']} on the map."}
    names = ", ".join(i["name"] for i in items[:5])
    return {"place": loc["name"], "category": cat, "items": items,
            "summary": f"Found {len(items)} {label} near {loc['name']}, including {names}."}


# ---------- Tool 3: estimate_transport ----------
def _option(mode, one_way, hours, depart_label):
    """One travel option. The cost is the ROUND TRIP estimate (there and back). Not a live fare."""
    one = int(round(one_way, -1))
    return {
        "mode": mode,
        "cost_inr": one * 2,             # round trip: this is the figure used for budgets
        "one_way_inr": one,
        "hours": round(hours, 1),         # hours for one way
        "date": depart_label,
        "cost_type": "estimate, round trip",
        "basis": "Estimated from distance for the return journey. Not a live fare or timetable.",
    }


def estimate_transport(origin, destination, budget_inr, depart_date=None):
    try:
        budget = int(budget_inr)
    except (TypeError, ValueError):
        raise ToolError("budget_inr must be a whole number of rupees, e.g. 20000.")

    depart_iso = depart_date or (date.today() + timedelta(days=1)).isoformat()
    depart_label = _parse_date(depart_iso, "depart_date").strftime("%d %b %Y")

    a = geocode(origin)
    b = geocode(destination)
    straight = _km(a["lat"], a["lon"], b["lat"], b["lon"])
    if straight < 1:
        raise ToolError("Origin and destination are the same place. Choose a different destination.")

    road = straight * 1.3
    same_country = a["country_code"] == b["country_code"]
    options = []

    if same_country:
        if road >= 50:
            options.append(_option("Sleeper train (check for a direct train on the timetable)",
                                   road * 0.8, road / 55 + 1, depart_label))
            options.append(_option("AC train (3AC)", road * 1.8, road / 55 + 1, depart_label))
        options.append(_option("Long-distance bus", road * 1.5 + 100, road / 40 + 0.5, depart_label))
        options.append(_option("Hired cab", road * 12, road / 50 + 0.3, depart_label))

    if straight >= 300:
        options.append(_option("Flight (plus airport time)", 2500 + straight * 4,
                               2.5 + straight / 650, depart_label))

    if not options:
        raise ToolError(f"No travel options could be estimated from {a['name']} to {b['name']}. "
                        f"The places may be too close for a flight and in different countries.")

    options.sort(key=lambda o: o["cost_inr"])
    cheapest = options[0]

    border_note = ("" if same_country else
                   " The two places are in different countries, so check visa and border rules.")
    base_note = (f"Costs are estimated round-trip fares (there and back), based on distance, not live "
                 f"fares or timetables. The estimate considers departure on {depart_label} but is the same "
                 f"for any date, so check live fares for that date before booking.")

    if len(options) == 1:
        summary = (f"The only way to travel from {a['name']} to {b['name']} is {cheapest['mode']}. "
                   f"Estimated round-trip cost {_rupees(cheapest['cost_inr'])} "
                   f"({_rupees(cheapest['one_way_inr'])} each way), about {cheapest['hours']:.0f} hours one way, "
                   f"considering departure on {depart_label}. No choice is needed, so this option is used."
                   f"{border_note}")
        return {"origin": a["name"], "destination": b["name"], "route_km": round(road),
                "options": options, "chosen": cheapest, "decision_needed": False,
                "dates_considered": [depart_label], "summary": summary, "note": base_note}

    REVIEW_QUEUE.append({
        "id": len(REVIEW_QUEUE) + 1,
        "type": "transport",
        "question": f"How do you want to travel from {a['name']} to {b['name']}?",
        "options": options,
        "status": "pending",
    })

    fits = "within" if cheapest["cost_inr"] <= budget else "over"
    summary = (f"The cheapest estimated way from {a['name']} to {b['name']} is {cheapest['mode']}, with a "
               f"round-trip cost of about {_rupees(cheapest['cost_inr'])} "
               f"({_rupees(cheapest['one_way_inr'])} each way) and about {cheapest['hours']:.0f} hours each way, "
               f"considering departure on {depart_label}. The round trip is {fits} your budget. "
               f"The options are waiting for the traveller's choice.{border_note}")
    return {"origin": a["name"], "destination": b["name"], "route_km": round(road),
            "options": options, "cheapest": cheapest, "decision_needed": True,
            "dates_considered": [depart_label], "summary": summary, "note": base_note}


# ---------- Tool 4: build_itinerary ----------
def build_itinerary(place, total_days, travel_hours=0):
    try:
        days = int(total_days)
        hours = float(travel_hours)
    except (TypeError, ValueError):
        raise ToolError("total_days must be a whole number and travel_hours a number.")

    min_days = 2 if hours < 10 else 3
    if days < min_days:
        raise ToolError(f"A stop at {place} needs at least {min_days} days when travel takes "
                        f"{hours:.0f} hours. Increase the days to {min_days} or more.")

    loc = geocode(place)
    missing = []

    def safe(category, limit):
        try:
            return _nearby(loc, category, limit=limit)
        except ToolError:
            missing.append(CATEGORY_LABELS[category])
            return []

    sight_items = safe("sights", 8) + safe("viewpoints", 4)
    food_items = safe("food", 8)
    shop_items = safe("shopping", 4)

    sights = [s["name"] for s in sight_items]
    food = [f["name"] for f in food_items]
    shops = [s["name"] for s in shop_items]

    map_points = [{"name": loc["name"], "lat": loc["lat"], "lon": loc["lon"],
                   "type": "stop", "label": "Stop"}]
    map_points += [{"name": i["name"], "lat": i["lat"], "lon": i["lon"],
                    "type": "sight", "label": "Sight"} for i in sight_items if "lat" in i]
    map_points += [{"name": i["name"], "lat": i["lat"], "lon": i["lon"],
                    "type": "food", "label": "Place to eat"} for i in food_items if "lat" in i]
    map_points += [{"name": i["name"], "lat": i["lat"], "lon": i["lon"],
                    "type": "shop", "label": "Shopping"} for i in shop_items if "lat" in i]

    explore = days - 2
    plan = []

    arrival = [f"Travel for about {hours:.0f} hours" if hours >= 1 else "Arrive and settle in"]
    if food:
        arrival.append(f"Dinner at {_pick(food, 0, 1)[0]}")
    plan.append({"day": 1, "title": f"Arrive in {loc['name']}", "activities": arrival})

    for i in range(explore):
        acts = [f"Visit {n}" for n in _pick(sights, i * 2, 2)]
        acts += [f"Shop at {n}" for n in _pick(shops, i, 1)]
        acts += [f"Eat at {n}" for n in _pick(food, i + 1, 1)]
        title_names = _pick(sights, i * 2, 1)
        title = (f"Sightseeing in {loc['name']}: {title_names[0]}" if title_names
                 else f"Free day in {loc['name']}")
        plan.append({"day": i + 2, "title": title,
                     "activities": acts or ["No named places came back from the map for this day. "
                                            "Use well-known local favourites, labelled as such."]})

    last_acts = ["Check out and head to your next stop"]
    last_acts += [f"Last shopping at {n}" for n in _pick(shops, explore, 1)]
    plan.append({"day": days, "title": "Leave", "activities": last_acts})

    note = (f" No map data came back for {', '.join(missing)}, so named places for those are missing."
            if missing else "")
    summary = (f"Planned {days} days in {loc['name']}: {len(sights)} sights, {len(food)} places to eat "
               f"and {len(shops)} shopping spots found on the map.{note}")
    return {"place": loc["name"], "days": plan,
            "named_sights": sights[:8], "named_food": food[:8], "named_shopping": shops[:4],
            "map_points": map_points[:30],
            "summary": summary,
            "note": "Stays are not part of this plan. They are estimated from a daily allowance."}


# ---------- Tool 5: suggest_trip_splits ----------
def suggest_trip_splits(place, total_days):
    try:
        total = int(total_days)
    except (TypeError, ValueError):
        raise ToolError("total_days must be a whole number, e.g. 8.")

    loc = geocode(place)
    key = f"nearby2:{round(loc['lat'], 2)}:{round(loc['lon'], 2)}"
    nearby = cache_get(key)

    if nearby is None:
        elements = _overpass(
            f'[out:json][timeout:25];nwr["place"~"^(city|town|village)$"]["name"]'
            f'(around:300000,{loc["lat"]},{loc["lon"]});out center 200;')
        found, seen = [], set()
        for el in elements:
            name = el.get("tags", {}).get("name")
            pos = _latlon(el)
            if not name or pos is None or name in seen or name == loc["name"]:
                continue
            km = _km(loc["lat"], loc["lon"], pos[0], pos[1])
            if km < 20:
                continue
            seen.add(name)
            found.append({"name": name, "km": round(km), "hours": _road_hours(km),
                          "lat": round(pos[0], 5), "lon": round(pos[1], 5)})
        found.sort(key=lambda p: p["km"])
        nearby = found[:8]
        cache_set(key, nearby)

    combos = []
    for p in nearby:
        travel_days = 1 if p["hours"] < 6 else 2
        for extra in (2, 3, 4):
            main_days = total - extra - travel_days
            if main_days < 2:
                continue
            combos.append({
                "label": (f"{main_days} days {loc['name']} + {extra} days {p['name']} "
                          f"({p['hours']} hours by road)"),
                "stops": [{"name": loc["name"], "days": main_days},
                          {"name": p["name"], "days": extra}],
                "travel_days": travel_days,
                "travel_hours_between": p["hours"],
                "km_between": p["km"],
            })

    combos.sort(key=lambda c: c["km_between"])
    main_only = {"label": f"All {total} days in {loc['name']}",
                 "stops": [{"name": loc["name"], "days": total}],
                 "travel_days": 0, "travel_hours_between": 0}
    options = [main_only] + combos[:6]

    map_points = [{"name": p["name"], "lat": p["lat"], "lon": p["lon"],
                   "type": "stop", "label": f"{p['km']} km away"} for p in nearby]

    if not combos:
        summary = (f"{total} days is too few to split between {loc['name']} and a nearby place "
                   f"with travel time included. Staying in {loc['name']} is the only option.")
    else:
        listing = "; ".join(c["label"] for c in combos[:4])
        summary = f"With {total} days you can split your time. Suggested splits: {listing}."
    return {"options": options, "summary": summary, "map_points": map_points,
            "note": "Travel hours are road estimates based on straight-line distance."}


# ---------- Tool 6: estimate_daily_costs ----------
def estimate_daily_costs(total_days, budget_inr, transport_cost_inr,
                         daily_stay_inr=2000, daily_food_inr=600, daily_local_inr=400):
    try:
        days = int(total_days)
        budget = int(budget_inr)
        transport = int(transport_cost_inr)
        stay_rate = int(daily_stay_inr)
        food_rate = int(daily_food_inr)
        local_rate = int(daily_local_inr)
    except (TypeError, ValueError):
        raise ToolError("All cost and day values must be whole numbers in rupees.")
    if days < 1:
        raise ToolError("total_days must be at least 1.")

    nights = days - 1
    lines = [
        {"item": "Travel (estimated round trip, chosen option)", "cost_inr": transport},
        {"item": f"Stays ({nights} nights at about {_rupees(stay_rate)} each, estimated)",
         "cost_inr": nights * stay_rate},
        {"item": f"Food ({days} days at about {_rupees(food_rate)} each, estimated)",
         "cost_inr": days * food_rate},
        {"item": f"Local travel and entry fees ({days} days at about {_rupees(local_rate)} each, estimated)",
         "cost_inr": days * local_rate},
    ]
    total = sum(line["cost_inr"] for line in lines)
    left = budget - total
    if left >= 0:
        summary = (f"The estimated trip costs {_rupees(total)} out of {_rupees(budget)}, "
                   f"leaving {_rupees(left)} spare.")
    else:
        summary = (f"The estimated trip costs {_rupees(total)}, which is {_rupees(-left)} over "
                   f"the {_rupees(budget)} budget. Consider a cheaper travel option, fewer nights, "
                   f"or a lower daily allowance.")
    return {"lines": lines, "total_inr": total, "budget_inr": budget,
            "remaining_inr": left, "over_budget": left < 0, "summary": summary,
            "note": "Travel, stays, food and local costs are estimates, not live prices."}


# ---------- Tool 7: calculate_budget ----------
def calculate_budget(items, budget_inr):
    if not isinstance(items, list) or not items:
        raise ToolError('items must be a non-empty list like [{"name": "Train", "cost_inr": 1400}].')
    try:
        budget = int(budget_inr)
    except (TypeError, ValueError):
        raise ToolError("budget_inr must be a whole number of rupees.")

    total = 0
    for it in items:
        if not isinstance(it, dict) or "cost_inr" not in it:
            raise ToolError(f"Each item needs a name and cost_inr. Problem with: {it}")
        total += int(it["cost_inr"])

    left = budget - total
    if left >= 0:
        summary = (f"Known costs add up to {_rupees(total)} out of a {_rupees(budget)} budget, "
                   f"leaving {_rupees(left)}.")
    else:
        summary = (f"Known costs add up to {_rupees(total)}, which is {_rupees(-left)} over the "
                   f"{_rupees(budget)} budget.")
    return {"total_inr": total, "budget_inr": budget, "remaining_inr": left,
            "over_budget": left < 0, "summary": summary}


# ---------- Schemas the model sees ----------
def _schema(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }}


TOOL_SCHEMAS = [
    _schema("find_location",
            "Look up any place in the world on the map. Use this first for every place to confirm it exists.",
            {"place": {"type": "string",
                       "description": "Place name, ideally with country, e.g. 'Kandy, Sri Lanka'"}},
            ["place"]),
    _schema("find_places",
            "Find named food places, shopping spots, viewpoints or sights within 10 km of a place.",
            {"place": {"type": "string", "description": "Place name, e.g. 'Ella, Sri Lanka'"},
             "category": {"type": "string",
                          "description": "One of: food, shopping, viewpoints, sights, hotels"}},
            ["place", "category"]),
    _schema("estimate_transport",
            "Estimate travel options (bus, train, cab, flight) between two places with the estimated ROUND-TRIP "
            "cost in rupees, hours one way, and the departure date considered. If only one option exists, it is "
            "used with no decision. Otherwise the options go to a decision box. Skip this if the traveller already chose.",
            {"origin": {"type": "string", "description": "Starting place, e.g. 'Hyderabad, India'"},
             "destination": {"type": "string", "description": "Destination, e.g. 'Darjeeling, India'"},
             "budget_inr": {"type": "integer", "description": "Total trip budget in rupees"},
             "depart_date": {"type": "string", "description": "Departure date as YYYY-MM-DD"}},
            ["origin", "destination", "budget_inr"]),
    _schema("build_itinerary",
            "Build a day-by-day plan for one stop with named sights, food and shopping from the map. "
            "Returns named_sights, named_food and named_shopping lists that the final plan must use. "
            "Returns an error if there are too few days for the travel time.",
            {"place": {"type": "string", "description": "Stop to plan, e.g. 'Gangtok, India'"},
             "total_days": {"type": "integer", "description": "Days at this stop, including arrival and departure"},
             "travel_hours": {"type": "number", "description": "Hours of travel to reach this stop"}},
            ["place", "total_days"]),
    _schema("suggest_trip_splits",
            "Suggest ways to split the total days between the main destination and nearby towns or villages "
            "within 300 km, counting travel days.",
            {"place": {"type": "string", "description": "Main destination, e.g. 'Darjeeling, India'"},
             "total_days": {"type": "integer", "description": "Total days the traveller has"}},
            ["place", "total_days"]),
    _schema("estimate_daily_costs",
            "Build a rupee budget and timing breakdown for the whole trip from the ROUND-TRIP travel cost, "
            "the number of days and the budget. Stays, food and local costs use daily allowances.",
            {"total_days": {"type": "integer", "description": "Total days of the trip"},
             "budget_inr": {"type": "integer", "description": "Total budget in rupees"},
             "transport_cost_inr": {"type": "integer",
                                    "description": "Round-trip cost of the chosen travel option in rupees"},
             "daily_stay_inr": {"type": "integer", "description": "Optional nightly stay allowance, default 2000"},
             "daily_food_inr": {"type": "integer", "description": "Optional daily food allowance, default 600"},
             "daily_local_inr": {"type": "integer", "description": "Optional daily local travel allowance, default 400"}},
            ["total_days", "budget_inr", "transport_cost_inr"]),
    _schema("calculate_budget",
            "Add up extra known costs in rupees and compare with the budget. Use for totals; do not add numbers yourself.",
            {"items": {"type": "array",
                       "items": {"type": "object",
                                 "properties": {"name": {"type": "string"},
                                                "cost_inr": {"type": "integer"}},
                                 "required": ["name", "cost_inr"]},
                       "description": 'Cost items, e.g. [{"name": "Train", "cost_inr": 1400}]'},
             "budget_inr": {"type": "integer", "description": "Total budget in rupees"}},
            ["items", "budget_inr"]),
]

TOOL_FUNCS = {
    "find_location": find_location,
    "find_places": find_places,
    "estimate_transport": estimate_transport,
    "build_itinerary": build_itinerary,
    "suggest_trip_splits": suggest_trip_splits,
    "estimate_daily_costs": estimate_daily_costs,
    "calculate_budget": calculate_budget,
}


def run_tool(name, args):
    """Always returns a dict. Errors come back as readable messages the model can act on."""
    fn = TOOL_FUNCS.get(name)
    if fn is None:
        return {"error": f"Unknown tool '{name}'.", "hint": f"Use one of: {list(TOOL_FUNCS)}"}
    try:
        return fn(**args)
    except ToolError as e:
        return {"error": str(e)}
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}",
                "hint": "Check the parameter names against the tool description."}
    except Exception as e:
        return {"error": f"{name} failed unexpectedly: {e}",
                "hint": "Try a different input or continue with the information you have."}