"""
Agent/reasoning_log.py

Shared event-bus backed by a single JSON file on disk.
The Agent writes structured reasoning events here; the Streamlit dashboard reads them.

Event types emitted:
  - query_received        : user query arrived
  - tool_selected         : LLM picked a tool
  - tool_executed         : tool returned results
  - path_sampled          : one SC candidate path generated
  - claims_extracted      : factual claims pulled from a path
  - parsed_answer         : concise answer parsed out of reasoning chain
  - vote_result           : majority-vote winner determined
  - agreement_score       : pairwise + vote scores computed
  - verification          : fact_verifier result
  - final_answer          : final response committed to memory
  - error                 : any exception in the pipeline
"""

import json
import time
import os
from datetime import datetime, timezone
from pathlib import Path

_STATE_FILE = Path(__file__).resolve().parents[1] / "reasoning_state.json"

_EMPTY_STATE = {
    "query": "",
    "status": "idle",        # idle | reasoning | done | error
    "timestamp": "",
    "steps": [],
    "sc_runs": [],           # [{query, n, score, confidence, ts}]
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load() -> dict:
    try:
        if _STATE_FILE.exists():
            with open(_STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return dict(_EMPTY_STATE)


def _save(state: dict):
    try:
        with open(_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Public API called by Agent modules
# ──────────────────────────────────────────────────────────────────────────────

def start_query(query: str):
    """Called at the start of every handle_turn / evaluate_self_consistency."""
    state = _load()
    state["query"] = query
    state["status"] = "reasoning"
    state["timestamp"] = _now()
    state["steps"] = []          # reset per-query steps
    _save(state)


def emit(event_type: str, **kwargs):
    """Append a single structured event to the step log."""
    state = _load()
    step = {
        "step": len(state["steps"]) + 1,
        "type": event_type,
        "ts": _now(),
        **kwargs,
    }
    state["steps"].append(step)
    _save(state)


def finish_query(final_text: str, confidence: str, score: float, n: int):
    """Mark a query complete and record the SC run in the history."""
    state = _load()
    state["status"] = "done"
    state["sc_runs"].append({
        "query":      state["query"][:80],
        "n":          n,
        "score":      score,
        "confidence": confidence,
        "ts":         _now(),
    })
    # Keep last 50 runs
    state["sc_runs"] = state["sc_runs"][-50:]
    _save(state)


def mark_error(message: str):
    state = _load()
    state["status"] = "error"
    emit("error", message=message)
    _save(state)


def read_state() -> dict:
    """Called by Streamlit to read the latest reasoning state."""
    return _load()


def clear_state():
    """Reset to empty (e.g. on startup)."""
    _save(dict(_EMPTY_STATE))
