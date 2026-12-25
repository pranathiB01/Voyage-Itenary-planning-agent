# app.py
# Voyage web server. Planning runs in a background thread; the page polls for live steps.
import threading
import uuid
from datetime import date, timedelta

from flask import Flask, render_template, request, jsonify

from agent import run_agent
from data import REVIEW_QUEUE, reset_review_queue

app = Flask(__name__)
JOBS = {}


def _run_job(job_id, request_text):
    job = JOBS[job_id]

    def emit(event):
        job["events"].append(event)

    try:
        answer = run_agent(request_text, emit)
        emit({"kind": "final",
              "text": answer or "Voyage finished without a summary. Please try again."})
    except Exception as e:
        emit({"kind": "error", "text": str(e)})
    finally:
        job["done"] = True


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/plan")
def plan():
    data = request.get_json(force=True) or {}
    origin = (data.get("origin") or "").strip()
    places = [p.strip() for p in (data.get("places") or "").split(",") if p.strip()]
    choice = data.get("choice")  # set when the traveller picks a travel option and asks for an update

    try:
        budget = int(data.get("budget") or 0)
        days = int(data.get("days") or 0)
    except (TypeError, ValueError):
        return jsonify(error="Budget and days must be whole numbers."), 400

    if not origin:
        return jsonify(error="Please enter where you are starting from."), 400
    if not places:
        return jsonify(error="Please enter at least one place to visit."), 400
    if budget <= 0 or days <= 0:
        return jsonify(error="Budget and days must be greater than zero."), 400

    depart = date.today() + timedelta(days=1)
    back = depart + timedelta(days=max(days - 1, 0))

    if choice:
        travel_text = (
            f"The traveller has chosen this way to travel: {choice.get('mode')}. Estimated ROUND-TRIP cost "
            f"INR {int(choice.get('cost_inr', 0))} (INR {int(choice.get('one_way_inr', 0))} each way), "
            f"{choice.get('hours')} hours each way, considering departure on "
            f"{choice.get('date', depart.strftime('%d %b %Y'))}. Use the round-trip figure in the budget. "
            f"Do not call estimate_transport again. Recalculate the timings and budget with them."
        )
    else:
        reset_review_queue()
        travel_text = ("No travel choice has been made yet. Call estimate_transport with depart_date "
                       f"{depart.isoformat()}. If decision_needed is true, assume the cheapest round-trip "
                       "option for the plan.")

    job_id = uuid.uuid4().hex
    JOBS[job_id] = {"events": [], "done": False}

    request_text = (
        f"Today is {date.today().isoformat()}. Departure date: {depart.isoformat()}. "
        f"Return date: {back.isoformat()}. "
        f"Starting point: {origin}. Places to visit: {', '.join(places)}. "
        f"Total budget: INR {budget}. Total days for the whole trip: {days}. "
        f"Split the days across the main place and nearby places where that fits better, instead of "
        f"spending every day in one place. {travel_text} "
        f"Include a day-by-day itinerary with timings that name real places to see, eat and shop, "
        f"where to stay (estimated from a daily allowance), a budget check using the round-trip "
        f"travel cost, and other ways to split the days."
    )
    threading.Thread(target=_run_job, args=(job_id, request_text), daemon=True).start()
    return jsonify(job_id=job_id)


@app.get("/api/job/<job_id>")
def job_status(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(error="This plan was not found. Please start a new one."), 404
    since = request.args.get("since", default=0, type=int)
    done = job["done"]  # read before the events so the last event is never missed
    events = job["events"][since:]
    return jsonify(events=events, next=len(job["events"]), done=done, review=list(REVIEW_QUEUE))


@app.post("/api/review/<int:rid>")
def decide(rid):
    choice = (request.get_json(force=True) or {}).get("choice_index", -1)
    for item in REVIEW_QUEUE:
        if item["id"] == rid:
            if not isinstance(choice, int) or not 0 <= choice < len(item["options"]):
                return jsonify(error="That choice is not valid."), 400
            item["status"] = "decided"
            item["decision"] = item["options"][choice]
            return jsonify(ok=True)
    return jsonify(error="That decision was not found."), 404


if __name__ == "__main__":
    app.run(debug=True, port=5000)