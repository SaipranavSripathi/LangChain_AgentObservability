import time
import uuid
import copy
from dataclasses import dataclass, field
from typing import Optional
from contextlib import contextmanager


@dataclass
class Span:
    """One node in the trace tree — a single unit of work."""
    id: str
    name: str
    run_type: str               # "chain" | "llm" | "tool"
    parent_id: Optional[str]
    start_time: float
    end_time: Optional[float]   = None
    inputs: dict                = field(default_factory=dict)
    outputs: dict               = field(default_factory=dict)
    children: list              = field(default_factory=list)   # List[Span]

    @property
    def duration_ms(self) -> Optional[float]:
        if self.end_time is not None:
            return round((self.end_time - self.start_time) * 1000, 2)
        return None

    def to_dict(self) -> dict:
        return {
            "id":          self.id,
            "name":        self.name,
            "run_type":    self.run_type,
            "parent_id":   self.parent_id,
            "start_time":  self.start_time,
            "end_time":    self.end_time,
            "duration_ms": self.duration_ms,
            "inputs":      self.inputs,
            "outputs":     self.outputs,
            "children":    [c.to_dict() for c in self.children],
        }


class Tracer:
    """
    Builds a hierarchical trace tree using context managers.

    Usage:
        tracer = Tracer()
        with tracer.span("my_agent", "chain", inputs={"q": "..."}) as root:
            with tracer.span("llm_call", "llm", inputs={"messages": [...]}) as llm:
                result = call_llm(...)
                llm.outputs = {"content": result}
            root.outputs = {"answer": result}
    """

    def __init__(self):
        self._spans: dict[str, Span] = {}
        self._root_spans: list[Span] = []
        self._stack: list[str] = []          # stack of active span ids

    @contextmanager
    def span(self, name: str, run_type: str, inputs: dict | None = None):
        span_id   = str(uuid.uuid4())
        parent_id = self._stack[-1] if self._stack else None

        s = Span(
            id         = span_id,
            name       = name,
            run_type   = run_type,
            parent_id  = parent_id,
            start_time = time.time(),
            inputs     = copy.deepcopy(inputs) if inputs else {},
        )

        self._spans[span_id] = s
        if parent_id:
            self._spans[parent_id].children.append(s)
        else:
            self._root_spans.append(s)

        self._stack.append(span_id)
        try:
            yield s
        finally:
            s.end_time = time.time()
            self._stack.pop()

    # ── reconstruction from saved JSON ───────────────────────────────────────

    @classmethod
    def from_dict(cls, data: list[dict]) -> "Tracer":
        """
        Reconstruct a Tracer from the JSON produced by to_dict() / storage.save().

        Old saves (pre start_time field) use position-based ordering:
        children are stored in the order they were created, so we assign
        sequential fake timestamps (0, 1, 2, …) to preserve that order for
        get_llm_spans() / get_tool_spans().
        """
        tracer  = cls()
        counter = [0]   # mutable counter shared across recursive calls

        def _load(d: dict, parent_id: str | None = None) -> Span:
            t = counter[0]
            counter[0] += 1

            # Prefer real timestamps if the file has them
            start = d.get("start_time") if d.get("start_time") is not None else float(t)
            dur   = d.get("duration_ms") or 0.0
            end   = d.get("end_time") if d.get("end_time") is not None else start + dur / 1000.0

            s = Span(
                id         = d["id"],
                name       = d["name"],
                run_type   = d["run_type"],
                parent_id  = parent_id,
                start_time = start,
                end_time   = end,
                inputs     = d.get("inputs", {}),
                outputs    = d.get("outputs", {}),
            )
            tracer._spans[s.id] = s

            for child_dict in d.get("children", []):
                child = _load(child_dict, parent_id=s.id)
                s.children.append(child)

            return s

        for root_dict in data:
            root = _load(root_dict, parent_id=None)
            tracer._root_spans.append(root)

        return tracer

    # ── accessors ────────────────────────────────────────────────────────────

    def get_spans_by_type(self, run_type: str) -> list[Span]:
        return [s for s in self._spans.values() if s.run_type == run_type]

    def get_llm_spans(self) -> list[Span]:
        return sorted(self.get_spans_by_type("llm"), key=lambda s: s.start_time)

    def get_tool_spans(self) -> list[Span]:
        return sorted(self.get_spans_by_type("tool"), key=lambda s: s.start_time)

    def to_dict(self) -> list[dict]:
        return [s.to_dict() for s in self._root_spans]

    # ── display ──────────────────────────────────────────────────────────────

    def print_trace(self):
        COLORS = {"chain": "\033[94m", "llm": "\033[92m", "tool": "\033[93m"}
        RESET  = "\033[0m"

        def _truncate(obj, max_len=120) -> str:
            import json
            s = json.dumps(obj) if not isinstance(obj, str) else obj
            return s[:max_len] + "…" if len(s) > max_len else s

        def _print(s: Span, indent: int = 0):
            pad   = "  " * indent
            color = COLORS.get(s.run_type, "")
            dur   = f"{s.duration_ms} ms" if s.duration_ms is not None else "…"
            print(f"{pad}{color}[{s.run_type.upper()}]{RESET} {s.name}  ({dur})")
            if s.inputs:
                print(f"{pad}  ↳ inputs : {_truncate(s.inputs)}")
            if s.outputs:
                print(f"{pad}  ↳ outputs: {_truncate(s.outputs)}")
            for child in s.children:
                _print(child, indent + 1)

        print("\n" + "=" * 60)
        print("  TRACE")
        print("=" * 60)
        for root in self._root_spans:
            _print(root)
        print("=" * 60 + "\n")
