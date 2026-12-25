# data.py
# Cache and review queue. No hardcoded places: everything is fetched live and cached here.
import json
import os
import threading

CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache.json")
_lock = threading.Lock()
_cache = {}

if os.path.exists(CACHE_FILE):
    try:
        with open(CACHE_FILE, encoding="utf-8") as f:
            _cache = json.load(f)
    except (OSError, ValueError):
        _cache = {}

# Transport decisions waiting for the traveller (shown in the web page)
REVIEW_QUEUE = []


def cache_get(key):
    return _cache.get(key)


def cache_set(key, value):
    with _lock:
        _cache[key] = value
        try:
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(_cache, f, ensure_ascii=False)
        except OSError:
            pass  # caching is optional; the planner still works without it


def reset_review_queue():
    REVIEW_QUEUE.clear()