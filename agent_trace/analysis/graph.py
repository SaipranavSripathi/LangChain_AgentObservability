"""
Decision Graph — "What did the agent actually do?"

Builds a directed graph from raw trace data (a Tracer object).
No extra analysis passes needed — it reads LLM spans and tool spans
directly and connects them into a flow.

Nodes
-----
  START   — the initial question
  THOUGHT — the LLM's reasoning at each step (one per LLM span)
  TOOL    — a tool call (one per tool span)
  RESULT  — what the tool returned (new fact / dead end / irrelevant)
  END     — final state (answered or gave up)

Edges
-----
  START   → THOUGHT_1        (question enters the agent)
  THOUGHT → TOOL             (agent decided to call this tool)
  TOOL    → RESULT           (tool returned this)
  RESULT  → THOUGHT_{n+1}   (observation fed back into reasoning)
  THOUGHT → END              (no more tool calls — agent is done)

Output
------
  ascii()   — prints a vertical flow in the terminal
  mermaid() — returns a Mermaid flowchart string you can paste into
              https://mermaid.live  to get a proper visual diagram
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_trace.tracer import Tracer, Span


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class GraphNode:
    id: str
    node_type: str          # "start" | "thought" | "tool" | "result" | "end"
    label: str              # short display text
    full_text: str          # full content for debugging
    status: str = "neutral" # "success" | "failure" | "neutral" | "gave_up"


@dataclass
class GraphEdge:
    from_id: str
    to_id: str
    label: str = ""


@dataclass
class DecisionGraph:
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    question: str
    outcome: str            # "answered" | "gave_up"


# ── Helpers ───────────────────────────────────────────────────────────────────

_ACTION_RE  = re.compile(r"Action:\s*(\w+)\s*\(([^)]*)\)")
_GIVING_UP  = ["action: none", "exhausted", "could not", "not possible",
               "conclusion:", "final answer", "cannot find"]

def _trunc(s: str, n: int = 45) -> str:
    s = s.replace("\n", " ")
    return s[:n] + "…" if len(s) > n else s

def _extract_thought(content: str) -> str:
    for line in content.split("\n"):
        if line.strip().startswith("Thought:"):
            return line.removeprefix("Thought:").strip()
    return content.split("\n")[0].strip()

def _is_dead_end(result: str, seen: list[str] | None = None) -> bool:
    lowered = result.lower()
    explicit = (
        "not found"  in lowered
        or "no results" in lowered
        or "error"      in lowered
        or len(set(result.split())) < 8
    )
    repeated = False
    if seen is not None:
        norm = _normalize_result(result)
        if norm in seen:
            repeated = True
        else:
            seen.append(norm)
    return explicit or repeated

def _gave_up(content: str) -> bool:
    lowered = content.lower()
    return any(kw in lowered for kw in _GIVING_UP)

def _normalize_result(result: str) -> str:
    """Strip query prefix — keep only the answer part."""
    if result.lower().startswith("search result for"):
        idx = result.rfind(":")
        if idx != -1:
            return result[idx + 1:].strip()
    return result


# ── Builder ───────────────────────────────────────────────────────────────────

def build(tracer: "Tracer") -> DecisionGraph:
    """Build a DecisionGraph from a completed Tracer."""
    llm_spans  = tracer.get_llm_spans()
    tool_spans = tracer.get_tool_spans()
    tool_queue = list(tool_spans)

    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []

    # ── START node ────────────────────────────────────────────────────────────
    root_spans = tracer._root_spans
    root0      = root_spans[0] if root_spans else None
    # Accept any common input key — workflows use different names
    _INPUT_KEYS = ("question", "company", "query", "task", "input", "prompt")
    question = "?"
    if root0:
        for k in _INPUT_KEYS:
            if k in root0.inputs:
                question = root0.inputs[k]
                break
        if question == "?":
            question = next(iter(root0.inputs.values()), "?")
    final_out = root0.outputs.get("output", "") if root0 else ""

    nodes.append(GraphNode(
        id        = "START",
        node_type = "start",
        label     = _trunc(question, 55),
        full_text = question,
        status    = "neutral",
    ))

    prev_id      = "START"
    outcome      = "answered"
    seen_answers: list[str] = []

    for i, llm_span in enumerate(llm_spans):
        step    = i + 1
        content = llm_span.outputs.get("content", "")
        thought = _extract_thought(content)
        tokens  = llm_span.outputs.get("prompt_tokens", 0)

        # ── THOUGHT node ──────────────────────────────────────────────────────
        thought_id = f"THOUGHT_{step}"
        gave_up_here = _gave_up(content)
        nodes.append(GraphNode(
            id        = thought_id,
            node_type = "thought",
            label     = f"Step {step} · {_trunc(thought, 40)}",
            full_text = thought,
            status    = "gave_up" if gave_up_here else "neutral",
        ))
        edges.append(GraphEdge(
            from_id = prev_id,
            to_id   = thought_id,
            label   = f"{tokens} tokens" if prev_id == "START" else "observation",
        ))

        # ── Find tool span that ran after this LLM span ───────────────────────
        executed_span = None
        for ts in tool_queue:
            if ts.start_time >= llm_span.end_time:
                executed_span = ts
                tool_queue.remove(ts)
                break

        if executed_span:
            result_raw  = executed_span.outputs.get("result", "")
            result_norm = _normalize_result(result_raw)
            dead        = _is_dead_end(result_raw, seen_answers)
            tool_id     = f"TOOL_{step}"
            result_id   = f"RESULT_{step}"

            # TOOL node
            nodes.append(GraphNode(
                id        = tool_id,
                node_type = "tool",
                label     = f"{executed_span.name}({_trunc(executed_span.inputs.get('arg',''), 30)})",
                full_text = f"{executed_span.name}({executed_span.inputs.get('arg','')})",
                status    = "neutral",
            ))
            edges.append(GraphEdge(
                from_id = thought_id,
                to_id   = tool_id,
                label   = "calls",
            ))

            # RESULT node
            nodes.append(GraphNode(
                id        = result_id,
                node_type = "result",
                label     = _trunc(result_norm, 45),
                full_text = result_norm,
                status    = "failure" if dead else "success",
            ))
            edges.append(GraphEdge(
                from_id = tool_id,
                to_id   = result_id,
                label   = "dead end" if dead else "new fact",
            ))

            prev_id = result_id
        else:
            # No tool ran — agent is done
            prev_id = thought_id
            if gave_up_here:
                outcome = "gave_up"

    # ── END node ──────────────────────────────────────────────────────────────
    end_label = "ANSWERED" if outcome == "answered" else "GAVE UP"
    nodes.append(GraphNode(
        id        = "END",
        node_type = "end",
        label     = f"{end_label}: {_trunc(final_out, 40)}",
        full_text = final_out,
        status    = "success" if outcome == "answered" else "gave_up",
    ))
    edges.append(GraphEdge(from_id=prev_id, to_id="END", label=""))

    return DecisionGraph(
        nodes    = nodes,
        edges    = edges,
        question = question,
        outcome  = outcome,
    )


# ── ASCII renderer ────────────────────────────────────────────────────────────

def print_ascii(graph: DecisionGraph):
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    BLUE   = "\033[94m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"

    STATUS_COLOR = {
        "success": GREEN,
        "failure": RED,
        "gave_up": RED,
        "neutral": BLUE,
        "start":   CYAN,
    }
    TYPE_BRACKET = {
        "start":   ("╔══ ", " ══╗"),
        "thought": ("│  THINK: ", ""),
        "tool":    ("│  CALL : ", ""),
        "result":  ("│  GOT  : ", ""),
        "end":     ("╚══ ", " ══╝"),
    }

    print(f"\n{BOLD}{'=' * 62}{RESET}")
    print(f"{BOLD}  DECISION GRAPH{RESET}")
    print(f"{BOLD}{'=' * 62}{RESET}\n")

    node_map = {n.id: n for n in graph.nodes}
    edge_map: dict[str, list[GraphEdge]] = {}
    for e in graph.edges:
        edge_map.setdefault(e.from_id, []).append(e)

    # Walk in insertion order (nodes were added in sequence)
    for node in graph.nodes:
        color  = STATUS_COLOR.get(node.status, RESET)
        prefix, suffix = TYPE_BRACKET.get(node.node_type, ("  ", ""))
        print(f"{color}{prefix}{node.label}{suffix}{RESET}")

        # Print edge label going DOWN from this node
        out_edges = edge_map.get(node.id, [])
        if out_edges:
            lbl = out_edges[0].label
            if lbl:
                print(f"  │  ↓ {YELLOW}[{lbl}]{RESET}")
            else:
                print(f"  │  ↓")

    print(f"\n{BOLD}{'=' * 62}{RESET}\n")


# ── Mermaid renderer ──────────────────────────────────────────────────────────

def to_mermaid(graph: DecisionGraph) -> str:
    """
    Returns a Mermaid flowchart string.
    Paste the output into https://mermaid.live to see a visual diagram.
    """

    def _safe(s: str) -> str:
        """Escape quotes for Mermaid node labels."""
        return s.replace('"', "'").replace("\n", " ")

    STATUS_STYLE = {
        "success": "fill:#90EE90,stroke:#2d7a2d,color:#000",
        "failure": "fill:#FFB6C1,stroke:#a00,color:#000",
        "gave_up": "fill:#FF6B6B,stroke:#a00,color:#fff",
        "neutral": "fill:#D3E4FF,stroke:#336,color:#000",
    }
    TYPE_SHAPE = {
        "start":   ("([", "])"),
        "thought": ("[", "]"),
        "tool":    ("[[", "]]"),
        "result":  ("(", ")"),
        "end":     ("([", "])"),
    }

    lines = ["flowchart TD"]

    for node in graph.nodes:
        open_b, close_b = TYPE_SHAPE.get(node.node_type, ("[", "]"))
        label           = _safe(node.label)
        lines.append(f'    {node.id}{open_b}"{label}"{close_b}')

    lines.append("")

    for edge in graph.edges:
        lbl = f"|{_safe(edge.label)}|" if edge.label else ""
        lines.append(f"    {edge.from_id} --{lbl}--> {edge.to_id}")

    lines.append("")
    lines.append("    %% Node styles")
    for node in graph.nodes:
        style = STATUS_STYLE.get(node.status)
        if style:
            lines.append(f"    style {node.id} {style}")

    return "\n".join(lines)


# ── Run-replay renderer (kept for debugging) ──────────────────────────────────

def render(graph: DecisionGraph, path: str = "decision_graph.png"):
    """
    Render the decision graph as a PNG saved locally.

    Layout — three columns per step row:
        col 0 (left)   : THOUGHT nodes
        col 1 (centre) : START / TOOL / END nodes
        col 2 (right)  : RESULT nodes

    Node colours:
        START   — steel blue
        THOUGHT — lavender
        TOOL    — amber
        RESULT  — green (new fact) / salmon (dead end)
        END     — green (answered) / red (gave up)
    """
    import textwrap
    import matplotlib
    matplotlib.use("Agg")                    # no display needed
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.lines import Line2D

    # ── Colour palette ────────────────────────────────────────────────────────
    COLORS = {
        "start":           "#4A90D9",
        "thought":         "#D0D8F0",
        "tool":            "#FFE082",
        "result_success":  "#A5D6A7",
        "result_failure":  "#FFAB91",
        "end_success":     "#66BB6A",
        "end_gave_up":     "#EF5350",
    }
    TEXT_COLOR = {
        "start": "white", "thought": "#1a1a2e", "tool": "#1a1a2e",
        "result_success": "#1a1a2e", "result_failure": "#1a1a2e",
        "end_success": "white", "end_gave_up": "white",
    }

    def _node_color(node: GraphNode) -> str:
        if node.node_type == "start":
            return COLORS["start"]
        if node.node_type == "thought":
            return COLORS["thought"]
        if node.node_type == "tool":
            return COLORS["tool"]
        if node.node_type == "result":
            return COLORS["result_success"] if node.status == "success" else COLORS["result_failure"]
        if node.node_type == "end":
            return COLORS["end_success"] if node.status == "success" else COLORS["end_gave_up"]
        return "#cccccc"

    def _text_color(node: GraphNode) -> str:
        key = node.node_type
        if node.node_type == "result":
            key = "result_success" if node.status == "success" else "result_failure"
        if node.node_type == "end":
            key = "end_success" if node.status == "success" else "end_gave_up"
        return TEXT_COLOR.get(key, "#000")

    # ── Compute positions ─────────────────────────────────────────────────────
    # Each "row" = one agent step.  Columns: 0=thought, 1=start/tool/end, 2=result
    COL_X  = {0: 0.0, 1: 3.5, 2: 7.0}
    ROW_H  = 2.4          # vertical gap between rows
    BOX_W  = 2.8          # box width
    BOX_H  = 0.9          # box height

    pos: dict[str, tuple[float, float]] = {}
    thought_row = 0

    for node in graph.nodes:
        nt = node.node_type
        step_str = node.id.split("_")[-1] if "_" in node.id else "0"
        step_num = int(step_str) if step_str.isdigit() else 0

        if nt == "start":
            pos[node.id] = (COL_X[1], 0.0)

        elif nt == "thought":
            thought_row = step_num
            y = -(step_num * ROW_H)
            pos[node.id] = (COL_X[0], y)

        elif nt == "tool":
            y = -(step_num * ROW_H)
            pos[node.id] = (COL_X[1], y)

        elif nt == "result":
            y = -(step_num * ROW_H)
            pos[node.id] = (COL_X[2], y)

        elif nt == "end":
            y = -((thought_row + 1) * ROW_H)
            pos[node.id] = (COL_X[1], y)

    # ── Figure setup ──────────────────────────────────────────────────────────
    all_y  = [p[1] for p in pos.values()]
    fig_h  = max(6, abs(min(all_y)) + 3)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    ax.set_xlim(-1.0, 9.5)
    ax.set_ylim(min(all_y) - 1.5, 1.5)
    ax.axis("off")
    ax.set_facecolor("#F8F9FA")
    fig.patch.set_facecolor("#F8F9FA")

    # ── Draw boxes ────────────────────────────────────────────────────────────
    node_map = {n.id: n for n in graph.nodes}

    for node in graph.nodes:
        x, y   = pos[node.id]
        color  = _node_color(node)
        tcolor = _text_color(node)

        # wider box for start/end
        w = BOX_W + 0.6 if node.node_type in ("start", "end") else BOX_W
        box = FancyBboxPatch(
            (x - w / 2, y - BOX_H / 2), w, BOX_H,
            boxstyle="round,pad=0.08",
            facecolor=color,
            edgecolor="#555",
            linewidth=1.2,
            zorder=3,
        )
        ax.add_patch(box)

        # type label (small, top of box)
        type_label = node.node_type.upper()
        ax.text(x, y + BOX_H / 2 - 0.14, type_label,
                ha="center", va="top", fontsize=6,
                color="#555", fontstyle="italic", zorder=4)

        # main label (wrapped)
        wrapped = "\n".join(textwrap.wrap(node.label, width=30))
        ax.text(x, y - 0.05, wrapped,
                ha="center", va="center", fontsize=7.5,
                color=tcolor, fontweight="bold", zorder=4,
                multialignment="center")

    # ── Draw edges ────────────────────────────────────────────────────────────
    for edge in graph.edges:
        if edge.from_id not in pos or edge.to_id not in pos:
            continue
        x0, y0 = pos[edge.from_id]
        x1, y1 = pos[edge.to_id]

        # Offset start/end to box border rather than centre
        dx, dy = x1 - x0, y1 - y0
        length = (dx**2 + dy**2) ** 0.5 or 1
        sx, sy = dx / length * BOX_W / 2, dy / length * BOX_H / 2

        ax.annotate(
            "",
            xy     =(x1 - dx / length * BOX_W / 2,
                     y1 - dy / length * BOX_H / 2),
            xytext =(x0 + sx, y0 + sy),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#444",
                lw=1.3,
                connectionstyle="arc3,rad=0.0",
            ),
            zorder=2,
        )

        # Edge label at midpoint
        if edge.label:
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            ax.text(mx, my, edge.label,
                    ha="center", va="center", fontsize=6.5,
                    color="#333",
                    bbox=dict(facecolor="white", edgecolor="none",
                              alpha=0.8, pad=1.5),
                    zorder=5)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_items = [
        mpatches.Patch(facecolor=COLORS["start"],          label="Start / Question"),
        mpatches.Patch(facecolor=COLORS["thought"],        label="LLM Thought"),
        mpatches.Patch(facecolor=COLORS["tool"],           label="Tool Call"),
        mpatches.Patch(facecolor=COLORS["result_success"], label="New Fact (success)"),
        mpatches.Patch(facecolor=COLORS["result_failure"], label="Dead End (failure)"),
        mpatches.Patch(facecolor=COLORS["end_success"],    label="Answered"),
        mpatches.Patch(facecolor=COLORS["end_gave_up"],    label="Gave Up"),
    ]
    ax.legend(handles=legend_items, loc="lower right", fontsize=7,
              framealpha=0.9, edgecolor="#aaa")

    # ── Title ─────────────────────────────────────────────────────────────────
    title = f"Decision Graph — {_trunc(graph.question, 60)}"
    ax.set_title(title, fontsize=10, fontweight="bold",
                 color="#1a1a2e", pad=8)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Decision graph saved → {path}")


# ── Architecture renderer ──────────────────────────────────────────────────────

def render_architecture(tracer: "Tracer", path: str = "agent_architecture.png"):
    """
    Render a general decision-architecture diagram of the agent as a state machine.

    Unlike render(), this is NOT a replay of one specific run.  It shows the
    agent's decision loop with fixed semantic states, annotated with aggregate
    stats extracted from the trace:

        QUESTION → REASONING ──────────────────→ ANSWERED
                      ↑  └─→ TOOL SELECTION
                      │            ├─→ [tool A]
                      │            └─→ [tool B]
                      │                    ↓
                      └──── EVALUATE RESULT ──→ GAVE UP (if stuck)

    Annotations on each node come from the trace data:
      • REASONING        — number of LLM calls, confidence trend
      • TOOL SELECTION   — how many tools were available
      • Each tool box    — call count, dead-end rate
      • EVALUATE RESULT  — total observations, dead-end %
      • ANSWERED / GAVE UP — final outcome
    """
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyBboxPatch

    # ── Pull stats from trace ─────────────────────────────────────────────────
    from agent_trace.analysis.branching import analyse as _branching
    from agent_trace.analysis.signature import analyse as _signature

    br = _branching(tracer)
    sr = _signature(tracer)

    tool_stats   = br.tool_stats          # dict[name → ToolStats]
    br_summary   = br.summary
    sig_summary  = sr.summary

    n_llm_steps  = len(tracer.get_llm_spans())
    n_tool_calls = sum(ts.times_executed for ts in tool_stats.values())
    n_dead_ends  = sum(ts.dead_ends      for ts in tool_stats.values())
    dead_pct     = round(n_dead_ends / n_tool_calls * 100) if n_tool_calls else 0
    conf_trend   = sig_summary.get("confidence_trend", "flat")
    pattern      = sig_summary.get("pattern", "FLAT")

    root_spans = tracer._root_spans
    root0      = root_spans[0] if root_spans else None
    _INPUT_KEYS = ("question", "company", "query", "task", "input", "prompt")
    question = "?"
    if root0:
        for k in _INPUT_KEYS:
            if k in root0.inputs:
                question = root0.inputs[k]
                break
        if question == "?":
            question = next(iter(root0.inputs.values()), "?")
    raw_out = root0.outputs.get("output", "") if root0 else ""

    # Use the graph builder's outcome — it has the most complete _gave_up logic
    _dg     = build(tracer)
    outcome = _dg.outcome

    # Clean the final output: strip lines that start with "Thought:" / "Action:"
    def _clean_output(text: str) -> str:
        useful = [l.strip() for l in text.split("\n")
                  if l.strip()
                  and not l.strip().startswith("Thought:")
                  and not l.strip().startswith("Action:")]
        return useful[-1] if useful else text
    final_out = _clean_output(raw_out)

    unique_tools = list(tool_stats.keys())   # tools actually used

    # ── Layout constants ──────────────────────────────────────────────────────
    FIG_W, FIG_H = 16, 11
    BW, BH = 3.0, 1.0          # default box width / height
    LOOP_X = 0.6               # x position of the loop-back arrow

    # Fixed state positions  (x-centre, y-centre) in data coords [0..FIG_W, 0..FIG_H]
    POS = {
        "QUESTION":        (FIG_W / 2, FIG_H - 0.9),
        "REASONING":       (FIG_W / 2, FIG_H - 3.0),
        "TOOL_SELECTION":  (FIG_W / 2, FIG_H - 5.2),
        "EVALUATE":        (FIG_W / 2, FIG_H - 8.5),
        "ANSWERED":        (FIG_W / 2 - 3.0, 0.9),
        "GAVE_UP":         (FIG_W / 2 + 3.0, 0.9),
    }

    # Spread tool boxes horizontally below TOOL_SELECTION
    n_tools = max(len(unique_tools), 1)
    tool_y  = FIG_H - 6.8
    tool_xs = []
    if n_tools == 1:
        tool_xs = [FIG_W / 2]
    else:
        span = min(10.0, n_tools * 3.2)
        tool_xs = [FIG_W / 2 - span / 2 + i * span / (n_tools - 1) for i in range(n_tools)]

    tool_positions = {name: (tool_xs[i], tool_y) for i, name in enumerate(unique_tools)}

    # ── Colour palette ────────────────────────────────────────────────────────
    C = {
        "question":   "#4A90D9",
        "reasoning":  "#9575CD",
        "tool_sel":   "#FFB300",
        "tool_box":   "#FFE082",
        "evaluate":   "#4DB6AC",
        "answered":   "#66BB6A",
        "gave_up":    "#EF5350",
        "loop_arrow": "#78909C",
        "edge":       "#444444",
    }

    # ── Helper: draw a labelled rounded box ───────────────────────────────────
    def _box(ax, cx, cy, title, subtitle, color, tcolor="white",
             width=BW, height=BH, bold_title=True):
        box = FancyBboxPatch(
            (cx - width / 2, cy - height / 2), width, height,
            boxstyle="round,pad=0.1",
            facecolor=color, edgecolor="#333", linewidth=1.4, zorder=3,
        )
        ax.add_patch(box)
        # Title
        ax.text(cx, cy + 0.12, title,
                ha="center", va="center", fontsize=9,
                color=tcolor, fontweight="bold" if bold_title else "normal",
                zorder=4)
        # Subtitle
        if subtitle:
            ax.text(cx, cy - 0.28, subtitle,
                    ha="center", va="center", fontsize=7,
                    color=tcolor, alpha=0.88, zorder=4,
                    style="italic")

    # ── Helper: draw an arrow between two points ──────────────────────────────
    def _arrow(ax, x0, y0, x1, y1, label="", color="#444", rad=0.0):
        ax.annotate(
            "",
            xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=1.4,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=2,
        )
        if label:
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            ax.text(mx + 0.1, my, label,
                    ha="left", va="center", fontsize=7, color="#333",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1),
                    zorder=5)

    # ── Figure setup ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    bg = "#F5F6FA"
    ax.set_facecolor(bg)
    fig.patch.set_facecolor(bg)

    # ── Draw fixed state nodes ────────────────────────────────────────────────
    qx, qy = POS["QUESTION"]
    _box(ax, qx, qy,
         "QUESTION",
         _trunc(question, 70),
         C["question"], width=BW + 2.0)

    rx, ry = POS["REASONING"]
    _box(ax, rx, ry,
         "REASONING  (LLM)",
         f"{n_llm_steps} LLM calls · confidence {conf_trend} · pattern: {pattern}",
         C["reasoning"], width=BW + 1.0)

    tsx, tsy = POS["TOOL_SELECTION"]
    _box(ax, tsx, tsy,
         "TOOL SELECTION",
         f"{len(unique_tools)} tool(s) available: {', '.join(unique_tools) if unique_tools else 'none'}",
         C["tool_sel"], tcolor="#1a1a2e", width=BW + 1.0)

    for name, (tx, ty) in tool_positions.items():
        ts = tool_stats[name]
        exec_count = ts.times_executed
        de_count   = ts.dead_ends
        sr_pct     = round((exec_count - de_count) / exec_count * 100) if exec_count else 0
        _box(ax, tx, ty,
             name,
             f"{exec_count} call(s) · {sr_pct}% useful",
             C["tool_box"], tcolor="#1a1a2e", width=BW - 0.2)

    ex, ey = POS["EVALUATE"]
    _box(ax, ex, ey,
         "EVALUATE RESULT",
         f"{n_tool_calls} observation(s) · {dead_pct}% dead ends",
         C["evaluate"], width=BW + 1.0)

    ax_ans, ay_ans = POS["ANSWERED"]
    answered_subtitle = (
        _trunc(final_out, 55) if outcome == "answered"
        else "Agent delivers final answer"
    )
    _box(ax, ax_ans, ay_ans,
         "ANSWERED",
         answered_subtitle,
         C["answered"], width=BW + 0.4)

    gx, gy = POS["GAVE_UP"]
    _box(ax, gx, gy,
         "GAVE UP",
         "Agent exhausted options",
         C["gave_up"], width=BW + 0.4)

    # ── Draw edges ────────────────────────────────────────────────────────────
    half_bh = BH / 2

    # QUESTION → REASONING
    _arrow(ax, qx, qy - half_bh, rx, ry + half_bh, "enters")

    # REASONING → TOOL SELECTION
    _arrow(ax, rx, ry - half_bh, tsx, tsy + half_bh, "needs tool")

    # REASONING → ANSWERED (direct, right side)
    _arrow(ax, rx + (BW + 1.0) / 2, ry,
           ax_ans + (BW + 0.4) / 2, ay_ans + half_bh,
           "has answer", rad=-0.35)

    # REASONING → GAVE UP (direct, left side)
    _arrow(ax, rx - (BW + 1.0) / 2, ry,
           gx - (BW + 0.4) / 2, gy + half_bh,
           "gave up", color="#EF5350", rad=0.35)

    # TOOL SELECTION → each tool box
    for name, (tx, ty) in tool_positions.items():
        _arrow(ax, tsx, tsy - half_bh, tx, ty + half_bh, color=C["tool_sel"])

    # each tool box → EVALUATE RESULT
    for name, (tx, ty) in tool_positions.items():
        _arrow(ax, tx, ty - half_bh, ex, ey + half_bh, color="#555")

    # EVALUATE RESULT → ANSWERED (bottom left)
    _arrow(ax, ex - (BW + 1.0) / 2, ey,
           ax_ans + (BW + 0.4) / 2, ay_ans + half_bh,
           "useful", color=C["answered"], rad=0.2)

    # EVALUATE RESULT → GAVE UP (bottom right)
    _arrow(ax, ex + (BW + 1.0) / 2, ey,
           gx - (BW + 0.4) / 2, gy + half_bh,
           "dead end", color=C["gave_up"], rad=-0.2)

    # Loop back: EVALUATE RESULT → REASONING (left side curved arrow)
    loop_label = "new observation → loop back"
    ax.annotate(
        "",
        xy=(rx - (BW + 1.0) / 2, ry),
        xytext=(ex - (BW + 1.0) / 2, ey),
        arrowprops=dict(
            arrowstyle="-|>", color=C["loop_arrow"], lw=1.6,
            connectionstyle="arc3,rad=0.5",
        ),
        zorder=2,
    )
    ax.text(LOOP_X + 0.3, (ry + ey) / 2, loop_label,
            ha="left", va="center", fontsize=7, color=C["loop_arrow"],
            rotation=90, zorder=5)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_items = [
        mpatches.Patch(facecolor=C["question"],  label="Entry / Question"),
        mpatches.Patch(facecolor=C["reasoning"], label="LLM Reasoning"),
        mpatches.Patch(facecolor=C["tool_sel"],  label="Tool Selection"),
        mpatches.Patch(facecolor=C["tool_box"],  label="Tool Execution"),
        mpatches.Patch(facecolor=C["evaluate"],  label="Evaluate Result"),
        mpatches.Patch(facecolor=C["answered"],  label="Answered (success)"),
        mpatches.Patch(facecolor=C["gave_up"],   label="Gave Up (failure)"),
    ]
    ax.legend(handles=legend_items, loc="lower right", fontsize=7.5,
              framealpha=0.9, edgecolor="#aaa")

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.set_title(
        "Agent Decision Architecture  —  General State Machine",
        fontsize=12, fontweight="bold", color="#1a1a2e", pad=10,
    )

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Architecture diagram saved → {path}")
