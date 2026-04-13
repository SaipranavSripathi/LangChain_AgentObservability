import time
import uuid
import json
import copy
from dataclasses import dataclass, field
from typing import Optional
from contextlib import contextmanager
from openai import OpenAI

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.3-70b-versatile"

import os
_api_key = os.environ.get("GROQ_API_KEY", "")
client = OpenAI(api_key=_api_key, base_url=GROQ_BASE_URL)


# ---------------------------------------------------------------------------
# Span — one node in the trace tree
# ---------------------------------------------------------------------------

@dataclass
class Span:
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


# ---------------------------------------------------------------------------
# Tracer — builds the tree, keeps a stack for parent tracking
# ---------------------------------------------------------------------------

class Tracer:
    def __init__(self):
        self._spans: dict[str, Span] = {}
        self._root_spans: list[Span] = []
        self._stack: list[str] = []          # stack of active span ids

    # ---- context manager ------------------------------------------------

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
            inputs     = copy.deepcopy(inputs) if inputs else {},  # snapshot, not reference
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

    # ---- serialisation --------------------------------------------------

    def _span_to_dict(self, s: Span) -> dict:
        return {
            "id":          s.id,
            "name":        s.name,
            "run_type":    s.run_type,
            "parent_id":   s.parent_id,
            "duration_ms": s.duration_ms,
            "inputs":      s.inputs,
            "outputs":     s.outputs,
            "children":    [self._span_to_dict(c) for c in s.children],
        }

    def to_dict(self) -> list[dict]:
        return [self._span_to_dict(s) for s in self._root_spans]

    def save(self, path: str = "custom_trace.json"):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"\nTrace saved → {path}")

    # ---- pretty print ---------------------------------------------------

    def print_trace(self):
        COLORS = {"chain": "\033[94m", "llm": "\033[92m", "tool": "\033[93m"}
        RESET  = "\033[0m"

        def _truncate(obj, max_len=120) -> str:
            s = json.dumps(obj) if not isinstance(obj, str) else obj
            return s[:max_len] + "…" if len(s) > max_len else s

        def _print(s: Span, indent: int = 0):
            pad    = "  " * indent
            color  = COLORS.get(s.run_type, "")
            dur    = f"{s.duration_ms} ms" if s.duration_ms is not None else "…"
            print(f"{pad}{color}[{s.run_type.upper()}]{RESET} {s.name}  ({dur})")
            if s.inputs:
                print(f"{pad}  ↳ inputs : {_truncate(s.inputs)}")
            if s.outputs:
                print(f"{pad}  ↳ outputs: {_truncate(s.outputs)}")
            for child in s.children:
                _print(child, indent + 1)

        print("\n" + "=" * 60)
        print("  CUSTOM TRACE")
        print("=" * 60)
        for root in self._root_spans:
            _print(root)
        print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Tools — same logic as before, but instrumented with the tracer
# ---------------------------------------------------------------------------

def get_company_policy(topic: str, tracer: Tracer) -> str:
    with tracer.span("get_company_policy", "tool", inputs={"topic": topic}) as span:
        policies = {"vacation": "20 days per year.", "remote": "Hybrid allowed."}
        result   = policies.get(topic.lower(), "Policy not found.")
        span.outputs = {"result": result}
    return result


def web_search(query: str, tracer: Tracer) -> str:
    with tracer.span("web_search", "tool", inputs={"query": query}) as span:
        result       = f"Search result for '{query}': The current CEO of the company is Jane Doe."
        span.outputs = {"result": result}
    return result


TOOLS = {
    "get_company_policy": get_company_policy,
    "web_search":         web_search,
}


# ---------------------------------------------------------------------------
# Agent loop — instrumented with the tracer
# ---------------------------------------------------------------------------

def run_agent(question: str, tracer: Tracer):
    with tracer.span("Custom_Agent_Loop", "chain", inputs={"question": question}) as root:

        messages = [
            {"role": "system", "content":
                "You are a helpful assistant. Use tools if needed.\n"
                "AVAILABLE TOOLS: " + ", ".join(TOOLS.keys()) + "\n"
                "Format: Thought: <reasoning>\nAction: tool_name(args)"},
            {"role": "user", "content": question},
        ]

        final_content = ""

        for i in range(5):
            # --- LLM call span -------------------------------------------
            with tracer.span(f"ChatGroq (step {i+1})", "llm",
                             inputs={"messages": messages}) as llm_span:

                response = client.chat.completions.create(
                    model    = GROQ_MODEL,
                    messages = messages,
                    stop     = ["Observation:"],
                )
                content = response.choices[0].message.content
                llm_span.outputs = {
                    "content":        content,
                    "model":          GROQ_MODEL,
                    "prompt_tokens":  response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                }

            print(f"\n--- STEP {i+1} ---\n{content}")
            messages.append({"role": "assistant", "content": content})
            final_content = content

            if "Action:" in content and "(" in content:
                try:
                    action_part = content.split("Action:")[1].split("\n")[0].strip()
                    tool_name   = action_part.split("(")[0].strip()
                    tool_arg    = action_part.split("(")[1].split(")")[0].strip().strip("'\"")

                    if tool_name in TOOLS:
                        observation = TOOLS[tool_name](tool_arg, tracer)
                        print(f"Observation: {observation}")
                        messages.append({"role": "user", "content": f"Observation: {observation}"})
                    else:
                        error_msg = (f"Observation: Error - Tool '{tool_name}' does not exist. "
                                     f"Use one of: {list(TOOLS.keys())}")
                        print(error_msg)
                        messages.append({"role": "user", "content": error_msg})
                except Exception:
                    messages.append({"role": "user",
                                     "content": "Observation: Error parsing action. Use format tool_name(arg)."})
            else:
                break   # final answer reached

        root.outputs = {"output": final_content}

    return final_content


# ---------------------------------------------------------------------------
# Compare helper — diff our trace vs the LangSmith export
# ---------------------------------------------------------------------------

def compare_with_langsmith(our_trace: list[dict], langsmith_path: str):
    try:
        with open(langsmith_path) as f:
            ls = json.load(f)
    except FileNotFoundError:
        print(f"LangSmith file not found: {langsmith_path}")
        return

    our_root = our_trace[0]

    print("\n" + "=" * 60)
    print("  SIDE-BY-SIDE COMPARISON")
    print("=" * 60)

    checks = [
        ("Top-level name",
         our_root["name"],
         "Custom_Agent_Loop"),

        ("Input question",
         our_root["inputs"].get("question"),
         ls.get("inputs", {}).get("question")),

        ("Output present",
         bool(our_root["outputs"].get("output")),
         bool(ls.get("outputs", {}).get("output"))),

        ("# LLM child spans",
         sum(1 for c in our_root["children"] if c["run_type"] == "llm"),
         "≥1 (LangSmith bundles differently)"),

        ("# Tool child spans",
         sum(1 for c in our_root["children"] if c["run_type"] == "tool"),
         "≥1"),
    ]

    for label, ours, theirs in checks:
        match = "✓" if str(ours) == str(theirs) else "~"
        print(f"  {match}  {label}")
        print(f"       ours   : {ours}")
        print(f"       theirs : {theirs}")

    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tracer = Tracer()

    run_agent(
        "I am asking about 'TechCorp'. Who is the CEO and what is the vacation policy?",
        tracer,
    )

    tracer.print_trace()
    tracer.save("custom_trace.json")

    compare_with_langsmith(
        tracer.to_dict(),
        "/Users/sripathisaipranav/Downloads/run-019d7ddc-3e85-7470-b206-0ab37d2a0fdd.json",
    )
