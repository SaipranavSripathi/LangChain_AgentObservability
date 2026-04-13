"""
State Diffing — "The World Model"

At each step, the agent has a "world model": everything it currently knows.
This module snapshots that model after every LLM call, then diffs adjacent
snapshots to show:

  • what new facts the agent learned (growth)
  • when the agent received the same result again (stagnation)
  • when a tool returned nothing useful (dead end)

The world model is built from the Observation: messages in the chat history,
since those are the only way new external information enters the agent.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_trace.tracer import Span, Tracer


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class Observation:
    """A single piece of information the agent received from a tool."""
    step: int
    tool_name: str          # inferred from the span preceding this message
    content: str            # the raw observation text
    is_new: bool = True     # False if the same content appeared in a prior step


@dataclass
class StateDiff:
    """What changed between step N and step N+1."""
    from_step: int
    to_step: int
    added: list[str]        # new observations not seen before
    repeated: list[str]     # observations seen in a prior step (stagnation)
    growth_score: float     # 0.0 (no new info) → 1.0 (all new info)


@dataclass
class WorldModelReport:
    """Full state-diff analysis for one agent run."""
    steps: list[StepSnapshot]
    diffs: list[StateDiff]
    summary: dict


@dataclass
class StepSnapshot:
    """The agent's complete world model after a given LLM step."""
    step: int
    thought: str                        # the Thought: text from this step
    observations_so_far: list[str]      # all Observation: messages up to here
    new_this_step: list[str]            # observations added at this exact step
    token_count: int                    # prompt tokens used


# ── Core extraction ──────────────────────────────────────────────────────────

def _normalize_observation(raw: str) -> str:
    """
    Strip query-specific prefixes so we compare the *answer*, not the query.

    "Search result for query=\"TechCorp CEO\": Jane Doe."
        → "Jane Doe."

    "Policy not found."
        → "Policy not found."

    This prevents the same answer returned for differently-worded queries
    from being counted as a new fact.
    """
    # Pattern: "Search result for <anything>: <actual answer>"
    if raw.lower().startswith("search result for"):
        # Find the last colon — the answer follows it
        colon_idx = raw.rfind(":")
        if colon_idx != -1:
            return raw[colon_idx + 1:].strip()
    return raw


def _extract_observations(messages: list[dict]) -> list[str]:
    """Pull all Observation: messages out of a message list, normalized."""
    obs = []
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if content.startswith("Observation:"):
                raw = content.removeprefix("Observation:").strip()
                obs.append(_normalize_observation(raw))
    return obs


def _extract_thought(content: str) -> str:
    """Pull the Thought: text out of an LLM response."""
    for line in content.split("\n"):
        if line.startswith("Thought:"):
            return line.removeprefix("Thought:").strip()
    # If no explicit Thought: line, return first non-empty line
    for line in content.split("\n"):
        if line.strip():
            return line.strip()
    return ""


# ── Main analyser ─────────────────────────────────────────────────────────────

def analyse(tracer: "Tracer") -> WorldModelReport:
    """
    Run state-diff analysis on a completed trace.
    Returns a WorldModelReport you can print or inspect.
    """
    llm_spans = tracer.get_llm_spans()

    if not llm_spans:
        raise ValueError("No LLM spans found in trace. Did you run the agent?")

    snapshots: list[StepSnapshot] = []
    seen_observations: set[str]   = set()

    for i, span in enumerate(llm_spans):
        step = i + 1

        messages    = span.inputs.get("messages", [])
        content     = span.outputs.get("content", "")
        tokens      = span.outputs.get("prompt_tokens", 0)

        current_obs = _extract_observations(messages)
        thought     = _extract_thought(content)

        # What's new since the last snapshot?
        new_this_step = [o for o in current_obs if o not in seen_observations]
        seen_observations.update(current_obs)

        snapshots.append(StepSnapshot(
            step                 = step,
            thought              = thought,
            observations_so_far  = list(current_obs),
            new_this_step        = new_this_step,
            token_count          = tokens,
        ))

    # Build diffs between adjacent steps
    diffs: list[StateDiff] = []
    for i in range(1, len(snapshots)):
        prev = snapshots[i - 1]
        curr = snapshots[i]

        prev_set = set(prev.observations_so_far)
        curr_set = set(curr.observations_so_far)

        added    = [o for o in curr.new_this_step]
        repeated = [o for o in curr.observations_so_far if o in prev_set]

        total    = len(curr.observations_so_far) or 1
        growth   = round(len(added) / total, 2)

        diffs.append(StateDiff(
            from_step    = prev.step,
            to_step      = curr.step,
            added        = added,
            repeated     = repeated,
            growth_score = growth,
        ))

    # Summary
    total_facts     = len(seen_observations)
    stagnant_steps  = [d.to_step for d in diffs if d.growth_score == 0.0]
    learning_steps  = [d.to_step for d in diffs if d.growth_score > 0.0]

    # Detect semantic stagnation: same normalized answer seen 2+ times
    all_obs_list = [o for snap in snapshots for o in snap.new_this_step]
    repeated_answers = {o for o in all_obs_list if all_obs_list.count(o) > 1}

    # Only flag as STUCK if stagnation happened on steps that already had
    # observations to process (not "planning" steps before any tool ran).
    # A step with no observations yet is normal — the agent just hasn't
    # received its first tool result. That's not the same as being stuck.
    snap_map = {s.step: s for s in snapshots}
    truly_stuck_steps = [
        step for step in stagnant_steps
        if len(snap_map[step].observations_so_far) > 0
    ]

    if repeated_answers:
        verdict = f"STUCK — same answer repeated: {list(repeated_answers)[:2]}"
    elif truly_stuck_steps:
        verdict = "STUCK — agent looped without gaining new information"
    else:
        verdict = "PROGRESSING — agent learned new facts across steps"

    summary = {
        "total_steps":        len(snapshots),
        "total_facts":        total_facts,
        "learning_steps":     learning_steps,
        "stagnant_steps":     stagnant_steps,
        "repeated_answers":   list(repeated_answers),
        "verdict":            verdict,
    }

    return WorldModelReport(steps=snapshots, diffs=diffs, summary=summary)


# ── Pretty printer ────────────────────────────────────────────────────────────

def print_report(report: WorldModelReport):
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    BLUE   = "\033[94m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"

    def _trunc(s: str, n: int = 90) -> str:
        return s[:n] + "…" if len(s) > n else s

    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  STATE DIFF — THE WORLD MODEL{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}\n")

    for snap in report.steps:
        # Growth bar = how much was learned ARRIVING at this step
        if snap.new_this_step:
            total = len(snap.observations_so_far) or 1
            score = round(len(snap.new_this_step) / total, 2)
            bar   = "█" * int(score * 10)
            empty = "░" * (10 - len(bar))
            bar_color = GREEN if score > 0 else RED
        else:
            bar_color = RED
            bar, empty, score = "", "░░░░░░░░░░", 0.0

        print(f"{BLUE}{BOLD}[ STEP {snap.step} ]{RESET}  "
              f"tokens: {snap.token_count}  "
              f"{bar_color}[{bar}{empty}] {score:.0%} new{RESET}")
        print(f"  Thought : {_trunc(snap.thought)}")

        if snap.new_this_step:
            for obs in snap.new_this_step:
                print(f"  {GREEN}+ NEW    :{RESET} {_trunc(obs)}")
        else:
            print(f"  {YELLOW}~ nothing new learned this step{RESET}")

        print()

    print(f"{BOLD}{'─' * 60}{RESET}")
    print(f"{BOLD}  SUMMARY{RESET}")
    s = report.summary
    print(f"  Total steps      : {s['total_steps']}")
    print(f"  Unique facts     : {s['total_facts']}")
    print(f"  Learning steps   : {s['learning_steps']}")
    print(f"  Stagnant steps   : {s['stagnant_steps']}")
    if s["repeated_answers"]:
        for ans in s["repeated_answers"]:
            print(f"  Repeated answer  : {YELLOW}{_trunc(ans, 70)}{RESET}")

    verdict_color = GREEN if "PROGRESSING" in s["verdict"] else RED
    print(f"  Verdict          : {verdict_color}{BOLD}{s['verdict']}{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}\n")
