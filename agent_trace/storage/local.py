import json
import os
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_trace.tracer import Tracer


def save(tracer: "Tracer", path: str | None = None) -> str:
    """
    Save a completed trace to a local JSON file.
    If no path is given, auto-generates one with a timestamp.
    Returns the path it was saved to.
    """
    if path is None:
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"trace_{ts}.json"

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    with open(path, "w") as f:
        json.dump(tracer.to_dict(), f, indent=2)

    print(f"Trace saved → {path}")
    return path


def load(path: str) -> list[dict]:
    """Load a previously saved trace from JSON (raw dicts)."""
    with open(path) as f:
        return json.load(f)


def load_tracer(path: str) -> "Tracer":
    """
    Load a previously saved trace and reconstruct a fully functional Tracer.
    The returned Tracer supports all analysis methods (get_llm_spans, etc.).
    """
    from agent_trace.tracer import Tracer
    return Tracer.from_dict(load(path))
