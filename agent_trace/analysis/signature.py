"""
Convergence / Divergence — "The Signature"

Every agent run leaves a behavioural fingerprint:
  • the sequence of tools it chose
  • how confident its reasoning sounded at each step
  • whether its search strategy narrowed (convergence) or broadened (divergence)

A converging agent zeroes in on the answer.
A diverging agent keeps trying new things — sometimes productively, sometimes lost.

This module computes that fingerprint for a single run and classifies it.
When you later run the same question twice, you can compare signatures to see
if the agent is deterministic or noisy.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_trace.tracer import Tracer


# ── Confidence scoring ────────────────────────────────────────────────────────
# Keywords that indicate the agent's confidence level in its Thought: text.

_HIGH_CONF = [
    "found", "confirmed", "i have", "i know", "the ceo is",
    "the answer is", "successfully", "retrieved", "obtained",
]
_LOW_CONF = [
    "unable", "not found", "not available", "not publicly", "seems",
    "suggests", "it appears", "exhausted", "could not", "doesn't",
    "doesn't seem", "not relevant", "incorrect", "still not",
    "no results", "no information",
]
_GIVING_UP = [
    "exhausted", "not possible", "cannot find", "give up",
    "no longer", "action: none", "conclusion:", "final answer",
]


def _confidence_score(thought: str) -> float:
    """
    Returns a score in [-1.0, 1.0].
      +1.0 = very confident / found the answer
       0.0 = neutral
      -1.0 = stuck / giving up
    """
    t = thought.lower()
    score = 0.0
    for kw in _HIGH_CONF:
        if kw in t:
            score += 0.3
    for kw in _LOW_CONF:
        if kw in t:
            score -= 0.25
    for kw in _GIVING_UP:
        if kw in t:
            score -= 0.5
    return max(-1.0, min(1.0, round(score, 2)))


def _confidence_label(score: float) -> str:
    if score >= 0.4:
        return "HIGH"
    if score >= 0.0:
        return "MEDIUM"
    if score >= -0.4:
        return "LOW"
    return "GIVING UP"


# ── Query specificity ─────────────────────────────────────────────────────────

def _query_specificity(args: str) -> float:
    """
    Rough proxy: longer, more specific queries score higher.
    Normalised 0→1 over a max of ~60 chars.
    """
    return min(1.0, len(args.strip()) / 60.0)


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class StepSignature:
    step: int
    tool_used: str | None          # None if agent said "Action: None"
    args: str
    confidence_score: float
    confidence_label: str
    query_specificity: float       # 0 = vague, 1 = very specific
    gave_up: bool                  # agent explicitly stopped


@dataclass
class SignatureReport:
    tool_sequence: list[str]       # e.g. ["web_search","get_company_policy","web_search"]
    steps: list[StepSignature]
    summary: dict


# ── Main analyser ─────────────────────────────────────────────────────────────

def analyse(tracer: "Tracer") -> SignatureReport:
    llm_spans  = tracer.get_llm_spans()
    tool_spans = tracer.get_tool_spans()

    tool_queue = list(tool_spans)
    steps: list[StepSignature] = []

    for i, llm_span in enumerate(llm_spans):
        step    = i + 1
        content = llm_span.outputs.get("content", "")

        # Extract thought
        thought = ""
        for line in content.split("\n"):
            if line.startswith("Thought:"):
                thought = line.removeprefix("Thought:").strip()
                break
        if not thought:
            thought = content.split("\n")[0].strip()

        # Did the agent explicitly give up?
        gave_up = any(kw in content.lower() for kw in _GIVING_UP)

        # Which tool span ran after this LLM span, within the same chain?
        # parent_id check prevents cross-chain pairing across multiple runs.
        executed_span = None
        for ts in tool_queue:
            if (ts.start_time >= llm_span.end_time
                    and ts.parent_id == llm_span.parent_id):
                executed_span = ts
                tool_queue.remove(ts)
                break

        tool_used = executed_span.name if executed_span else None
        args      = executed_span.inputs.get("arg", "") if executed_span else ""

        conf_score = _confidence_score(thought + " " + content)
        steps.append(StepSignature(
            step               = step,
            tool_used          = tool_used,
            args               = args,
            confidence_score   = conf_score,
            confidence_label   = _confidence_label(conf_score),
            query_specificity  = _query_specificity(args),
            gave_up            = gave_up,
        ))

    # ── Build signature ───────────────────────────────────────────────────────

    tool_sequence = [s.tool_used for s in steps if s.tool_used]
    unique_tools  = list(dict.fromkeys(tool_sequence))   # ordered, deduplicated

    # Convergence vs divergence
    #   Convergence: tool variety shrinks over time → agent locks in on one tool
    #   Divergence:  tool variety grows → agent is exploring broadly
    tool_variety_per_half = _tool_variety_trend(tool_sequence)
    if tool_variety_per_half == "shrinking":
        pattern = "CONVERGENT"
        pattern_desc = "agent narrowed its approach over time"
    elif tool_variety_per_half == "growing":
        pattern = "DIVERGENT"
        pattern_desc = "agent broadened its search over time"
    else:
        pattern = "FLAT"
        pattern_desc = "agent used a consistent single approach throughout"

    # Confidence trajectory
    conf_scores = [s.confidence_score for s in steps]
    conf_trend  = _trend_label(conf_scores)

    # Specificity trajectory
    spec_scores = [s.query_specificity for s in steps if s.tool_used]
    spec_trend  = _trend_label(spec_scores)

    gave_up_at = next((s.step for s in steps if s.gave_up), None)

    summary = {
        "tool_sequence":     tool_sequence,
        "unique_tools_used": unique_tools,
        "pattern":           pattern,
        "pattern_desc":      pattern_desc,
        "confidence_trend":  conf_trend,
        "specificity_trend": spec_trend,
        "gave_up_at_step":   gave_up_at,
        "signature_string":  _make_signature_string(steps),
    }

    return SignatureReport(tool_sequence=tool_sequence, steps=steps, summary=summary)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tool_variety_trend(seq: list[str]) -> str:
    """Compare unique tool count in first half vs second half of run."""
    if len(seq) < 2:
        return "flat"
    mid   = len(seq) // 2
    first = len(set(seq[:mid]))
    last  = len(set(seq[mid:]))
    if last < first:
        return "shrinking"
    if last > first:
        return "growing"
    return "flat"


def _trend_label(values: list[float]) -> str:
    """Simple linear trend over a list of floats."""
    if len(values) < 2:
        return "flat"
    delta = values[-1] - values[0]
    if delta > 0.15:
        return "rising"
    if delta < -0.15:
        return "falling"
    return "flat"


def _make_signature_string(steps: list[StepSignature]) -> str:
    """
    One-line fingerprint of the run, e.g.
      web_search[H] → get_company_policy[M] → web_search[L] → STOP[X]
    """
    parts = []
    for s in steps:
        if s.tool_used:
            tool = s.tool_used
        elif s.gave_up:
            tool = "STOP:gave_up"
        else:
            tool = "STOP:answered"
        conf = s.confidence_label[0]          # H / M / L / G
        parts.append(f"{tool}[{conf}]")
    return " → ".join(parts)


# ── Pretty printer ────────────────────────────────────────────────────────────

def print_report(report: SignatureReport):
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    BLUE   = "\033[94m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"

    PATTERN_COLOR = {
        "CONVERGENT": GREEN,
        "DIVERGENT":  CYAN,
        "FLAT":       YELLOW,
    }
    CONF_COLOR = {
        "HIGH":      GREEN,
        "MEDIUM":    YELLOW,
        "LOW":       RED,
        "GIVING UP": RED,
    }

    def _bar(score: float, width: int = 10) -> str:
        """Confidence bar: green positive, red negative."""
        filled = int(abs(score) * width)
        empty  = width - filled
        char   = "█"
        if score >= 0:
            return f"{GREEN}{char * filled}{RESET}{'░' * empty}"
        else:
            return f"{RED}{char * filled}{RESET}{'░' * empty}"

    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  CONVERGENCE / DIVERGENCE — THE SIGNATURE{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}\n")

    for s in report.steps:
        if s.tool_used:
            tool_str = s.tool_used
        elif s.gave_up:
            tool_str = f"{RED}STOP (gave up){RESET}"
        else:
            tool_str = f"{GREEN}STOP (answered){RESET}"
        conf_col = CONF_COLOR.get(s.confidence_label, RESET)

        print(f"{BLUE}{BOLD}[ STEP {s.step} ]{RESET}")
        print(f"  Tool        : {tool_str}")
        if s.tool_used:
            print(f"  Query       : {s.args[:70]}{'…' if len(s.args) > 70 else ''}")
            print(f"  Specificity : {'█' * int(s.query_specificity * 10)}{'░' * (10 - int(s.query_specificity * 10))}  ({s.query_specificity:.0%})")
        print(f"  Confidence  : {_bar(s.confidence_score)}  "
              f"{conf_col}{s.confidence_label}{RESET}  ({s.confidence_score:+.2f})")
        if s.gave_up:
            print(f"  {RED}⚑ Agent signalled it is done / giving up{RESET}")
        print()

    s = report.summary
    print(f"{BOLD}{'─' * 60}{RESET}")
    print(f"{BOLD}  SIGNATURE{RESET}")
    print(f"  {s['signature_string']}")

    pc = PATTERN_COLOR.get(s["pattern"], RESET)
    print(f"\n  Pattern      : {pc}{BOLD}{s['pattern']}{RESET} — {s['pattern_desc']}")
    print(f"  Unique tools : {s['unique_tools_used']}")
    print(f"  Confidence   : {s['confidence_trend']} across the run")
    print(f"  Specificity  : {s['specificity_trend']} across the run")

    if s["gave_up_at_step"]:
        print(f"  Gave up at   : {RED}step {s['gave_up_at_step']}{RESET}")

    print(f"{BOLD}{'=' * 60}{RESET}\n")
