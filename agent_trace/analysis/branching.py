"""
Branching Point — "The Tool Registry"

At each step the LLM often proposes multiple actions, but only the first
one executes (limited by our parser). This module reveals:

  • What tools the agent WANTED to call   (all proposed actions)
  • What actually EXECUTED               (the first action only)
  • The "intent gap"                     (proposed but never ran)
  • Per-tool stats: call count, success rate, retry patterns
  • Decision patterns: does the agent switch tools when stuck?
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_trace.tracer import Span, Tracer


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class ActionProposal:
    step: int
    tool_name: str
    args: str
    was_executed: bool


@dataclass
class StepBranch:
    step: int
    proposed: list[ActionProposal]          # every Action: line the LLM wrote
    executed: ActionProposal | None         # the one that actually ran
    intent_gap: list[ActionProposal]        # proposed but skipped


@dataclass
class ToolStats:
    tool_name: str
    times_proposed: int   = 0
    times_executed: int   = 0
    dead_ends: int        = 0              # result was "not found" / same repeated answer
    unique_args: list     = field(default_factory=list)


@dataclass
class BranchingReport:
    steps: list[StepBranch]
    tool_stats: dict[str, ToolStats]
    summary: dict


# ── Parsing helpers ───────────────────────────────────────────────────────────

_ACTION_RE = re.compile(r"Action:\s*(\w+)\s*\(([^)]*)\)")

def _parse_proposed(content: str, step: int) -> list[ActionProposal]:
    """Extract every Action: line from an LLM response."""
    proposals = []
    for match in _ACTION_RE.finditer(content):
        proposals.append(ActionProposal(
            step         = step,
            tool_name    = match.group(1).strip(),
            args         = match.group(2).strip(),
            was_executed = False,           # updated later
        ))
    return proposals


def _normalize_result(result: str) -> str:
    """Strip query prefix so we compare only the answer part."""
    if result.lower().startswith("search result for"):
        idx = result.rfind(":")
        if idx != -1:
            return result[idx + 1:].strip()
    return result.strip()


def _is_dead_end(result: str, seen_answers: list[str] | None = None) -> bool:
    """
    True if the tool returned something unhelpful:
      • explicit failure keywords ("not found", "error", …)
      • answer is too short / generic (< 8 unique words)
      • answer is identical to one already seen this run (repeated result)
    """
    lowered = result.lower()
    explicit_fail = (
        "not found" in lowered
        or "no results" in lowered
        or "error" in lowered
    )
    too_generic = len(set(result.split())) < 8

    # Repeated result: same answer returned for a different query
    repeated = False
    if seen_answers is not None:
        norm = _normalize_result(result)
        if norm in seen_answers:
            repeated = True
        else:
            seen_answers.append(norm)

    return explicit_fail or too_generic or repeated


# ── Main analyser ─────────────────────────────────────────────────────────────

def analyse(tracer: "Tracer") -> BranchingReport:
    """
    Correlate LLM spans with tool spans to build the branching point report.

    Strategy: LLM spans and tool spans are interleaved by time.
    The tool span immediately after an LLM span is what that step executed.
    """
    llm_spans  = tracer.get_llm_spans()   # sorted by start_time
    tool_spans = tracer.get_tool_spans()  # sorted by start_time

    # Build a queue: after each LLM span, pop the next tool span (if any)
    tool_queue = list(tool_spans)
    tool_stats: dict[str, ToolStats] = {}
    step_branches: list[StepBranch] = []
    seen_answers: list[str] = []          # track repeated results across steps

    for i, llm_span in enumerate(llm_spans):
        step    = i + 1
        content = llm_span.outputs.get("content", "")

        # All actions the LLM proposed
        proposed = _parse_proposed(content, step)

        # Find which tool span ran next within the SAME chain as this LLM span.
        # Checking parent_id prevents cross-chain pairing when multiple runs
        # are recorded in one tracer.
        executed_span: Span | None = None
        for ts in tool_queue:
            if (ts.start_time >= llm_span.end_time
                    and ts.parent_id == llm_span.parent_id):
                executed_span = ts
                tool_queue.remove(ts)
                break

        # Match executed span back to a proposal
        executed_proposal: ActionProposal | None = None
        if executed_span:
            for p in proposed:
                if p.tool_name == executed_span.name:
                    p.was_executed = True
                    executed_proposal = p
                    break
            # If no match found (e.g. name mismatch), create a synthetic one
            if executed_proposal is None:
                executed_proposal = ActionProposal(
                    step         = step,
                    tool_name    = executed_span.name,
                    args         = executed_span.inputs.get("arg", ""),
                    was_executed = True,
                )

        # Intent gap = proposed but not executed
        intent_gap = [p for p in proposed if not p.was_executed]

        step_branches.append(StepBranch(
            step       = step,
            proposed   = proposed,
            executed   = executed_proposal,
            intent_gap = intent_gap,
        ))

        # Update per-tool stats from proposals
        for p in proposed:
            if p.tool_name not in tool_stats:
                tool_stats[p.tool_name] = ToolStats(tool_name=p.tool_name)
            tool_stats[p.tool_name].times_proposed += 1
            if p.args not in tool_stats[p.tool_name].unique_args:
                tool_stats[p.tool_name].unique_args.append(p.args)

        # Update executed stats
        if executed_span:
            name   = executed_span.name
            result = executed_span.outputs.get("result", "")
            if name not in tool_stats:
                tool_stats[name] = ToolStats(tool_name=name)
            tool_stats[name].times_executed += 1
            if _is_dead_end(result, seen_answers):
                tool_stats[name].dead_ends += 1

    # Build summary
    total_proposed = sum(len(b.proposed) for b in step_branches)
    total_executed = sum(1 for b in step_branches if b.executed)
    total_skipped  = sum(len(b.intent_gap) for b in step_branches)

    # Which tool the agent reached for first across all steps
    first_choices = [b.executed.tool_name for b in step_branches if b.executed]
    preferred_tool = max(set(first_choices), key=first_choices.count) if first_choices else None

    # Steps where agent switched tool vs previous step
    switch_steps = []
    for i in range(1, len(step_branches)):
        prev = step_branches[i-1].executed
        curr = step_branches[i].executed
        if prev and curr and prev.tool_name != curr.tool_name:
            switch_steps.append(step_branches[i].step)

    summary = {
        "total_actions_proposed": total_proposed,
        "total_actions_executed": total_executed,
        "total_actions_skipped":  total_skipped,
        "intent_gap_pct":         round(total_skipped / total_proposed * 100) if total_proposed else 0,
        "preferred_tool":         preferred_tool,
        "tool_switch_steps":      switch_steps,
    }

    return BranchingReport(steps=step_branches, tool_stats=tool_stats, summary=summary)


# ── Pretty printer ────────────────────────────────────────────────────────────

def print_report(report: BranchingReport):
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    BLUE   = "\033[94m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"

    def _trunc(s: str, n: int = 60) -> str:
        return s[:n] + "…" if len(s) > n else s

    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  BRANCHING POINT — THE TOOL REGISTRY{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}\n")

    for branch in report.steps:
        switch_marker = (
            f"  {CYAN}[TOOL SWITCH]{RESET}"
            if branch.step in report.summary["tool_switch_steps"]
            else ""
        )
        print(f"{BLUE}{BOLD}[ STEP {branch.step} ]{RESET}{switch_marker}")

        if not branch.proposed:
            print(f"  {YELLOW}no actions proposed{RESET}")
        else:
            for p in branch.proposed:
                if p.was_executed:
                    print(f"  {GREEN}✓ EXECUTED{RESET}  {p.tool_name}({_trunc(p.args)})")
                else:
                    print(f"  {YELLOW}✗ SKIPPED {RESET}  {p.tool_name}({_trunc(p.args)})")

        print()

    # Per-tool stats table
    print(f"{BOLD}{'─' * 60}{RESET}")
    print(f"{BOLD}  TOOL STATS{RESET}")
    print(f"  {'Tool':<22} {'Proposed':>9} {'Executed':>9} {'Dead Ends':>10} {'Unique Args':>12}")
    print(f"  {'─'*22} {'─'*9} {'─'*9} {'─'*10} {'─'*12}")
    for name, stats in report.tool_stats.items():
        de_color = RED if stats.dead_ends > 0 else GREEN
        print(
            f"  {name:<22} "
            f"{stats.times_proposed:>9} "
            f"{stats.times_executed:>9} "
            f"{de_color}{stats.dead_ends:>10}{RESET} "
            f"{len(stats.unique_args):>12}"
        )

    # Summary
    s = report.summary
    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"{BOLD}  SUMMARY{RESET}")
    print(f"  Actions proposed : {s['total_actions_proposed']}")
    print(f"  Actions executed : {s['total_actions_executed']}")
    print(f"  Actions skipped  : {YELLOW}{s['total_actions_skipped']}{RESET}  "
          f"({s['intent_gap_pct']}% of proposed never ran)")
    print(f"  Preferred tool   : {GREEN}{s['preferred_tool']}{RESET}")
    if s["tool_switch_steps"]:
        print(f"  Tool switches    : at steps {s['tool_switch_steps']}")
    else:
        print(f"  Tool switches    : {YELLOW}none — agent never switched tools{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}\n")
