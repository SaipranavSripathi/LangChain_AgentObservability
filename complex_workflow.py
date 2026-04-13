"""
complex_workflow.py
-------------------
A more demanding agent workflow designed to produce richer traces.

Scenario: Company Due-Diligence Agent
The agent is given a company name and must gather intelligence across
multiple independent data sources before producing a go / no-go verdict.

Why this stresses the tracer / graphs nicely
─────────────────────────────────────────────
• 5 tools with different success/failure profiles
• Some tools fail for certain inputs  → dead ends in the graph
• Tools must be chained: market position needs the industry
  from the company profile first
• Two distinct questions asked back-to-back so you can compare
  signatures across runs
"""

import os
import json
from openai import OpenAI
from agent_trace import Tracer, analysis, storage

# ── Config ────────────────────────────────────────────────────────────────────
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL    = "llama-3.3-70b-versatile"
_api_key      = os.environ.get("GROQ_API_KEY", "")

client = OpenAI(api_key=_api_key, base_url=GROQ_BASE_URL)
tracer = Tracer()


# ── Tool definitions ──────────────────────────────────────────────────────────
# Each tool has deliberate gaps so the agent hits dead ends on some queries.

def get_company_profile(company: str) -> str:
    """Return basic profile: founding year, HQ, industry."""
    db = {
        "novacorp":   "NovaCorp | Founded: 2015 | HQ: Austin, TX | Industry: HealthTech | Employees: 420",
        "quantumtek": "QuantumTek | Founded: 2019 | HQ: Boston, MA | Industry: Quantum Computing | Employees: 85",
        "retailco":   "RetailCo | Founded: 2001 | HQ: Chicago, IL | Industry: Retail | Employees: 12000",
    }
    return db.get(company.lower().replace(" ", ""), "Company profile not found.")


def get_financial_report(company: str) -> str:
    """Return revenue, profit margin, and debt level."""
    db = {
        "novacorp":   "Revenue: $38M | Profit margin: 12% | Debt: Low | YoY growth: +22%",
        "quantumtek": "Revenue: $4M  | Profit margin: -40% | Debt: High | YoY growth: +180% (pre-revenue stage)",
        # RetailCo deliberately missing → agent must handle "not found"
    }
    return db.get(company.lower().replace(" ", ""), "Financial report not available.")


def check_compliance_status(company: str) -> str:
    """Return regulatory compliance and any open legal issues."""
    db = {
        "novacorp":   "HIPAA compliant. No open lawsuits. 2 minor FDA warnings resolved in 2023.",
        "retailco":   "3 open OSHA violations. Class-action lawsuit pending (wage theft, 2024).",
        # QuantumTek missing → unknown compliance status
    }
    return db.get(company.lower().replace(" ", ""), "Compliance data not found.")


def get_market_position(industry: str) -> str:
    """Return market share and top competitors for an industry."""
    db = {
        "healthtech":        "Market size: $80B. Top players: Optum, Veeva, NovaCorp (#3, 8% share).",
        "quantum computing": "Market size: $1.3B. Top players: IBM, IonQ, Quantinuum. QuantumTek is pre-revenue.",
        "retail":            "Market size: $5.3T. Highly fragmented. RetailCo holds <0.1% share.",
    }
    key = industry.lower().strip()
    return db.get(key, f"No market data found for industry: {industry}")


def get_employee_sentiment(company: str) -> str:
    """Return aggregated employee review score and top themes."""
    db = {
        "novacorp": "Glassdoor: 4.1/5 | Themes: good mission, fast growth, thin middle management.",
        "retailco": "Glassdoor: 2.8/5 | Themes: high turnover, poor pay, understaffing.",
        # QuantumTek missing → no data
    }
    return db.get(company.lower().replace(" ", ""), "Employee sentiment data not found.")


TOOLS = {
    "get_company_profile":   get_company_profile,
    "get_financial_report":  get_financial_report,
    "check_compliance_status": check_compliance_status,
    "get_market_position":   get_market_position,
    "get_employee_sentiment": get_employee_sentiment,
}

TOOL_DESCRIPTIONS = "\n".join(
    f"  • {name}(company_or_industry)" for name in TOOLS
)

SYSTEM_PROMPT = f"""You are a due-diligence analyst. Given a company name, gather
intelligence using the available tools and produce a go / no-go recommendation.

AVAILABLE TOOLS:
{TOOL_DESCRIPTIONS}

Rules:
1. Always start with get_company_profile to learn the industry.
2. Use the industry from the profile to call get_market_position.
3. Call get_financial_report, check_compliance_status, and get_employee_sentiment.
4. After gathering data, produce a final verdict: GO / NO-GO / NEEDS MORE INFO.

Format each step as:
Thought: <your reasoning>
Action: tool_name(argument)

When done (no more tools needed), write your final verdict directly."""


# ── Agent runner ──────────────────────────────────────────────────────────────

def run_due_diligence(company: str):
    """Run the due-diligence agent for one company and record the trace."""
    span_name = f"due_diligence/{company.replace(' ', '_')}"

    with tracer.span(span_name, "chain", inputs={"company": company}) as root:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Conduct due diligence on '{company}'."},
        ]
        final_content = ""

        for i in range(8):   # up to 8 steps — more tools = more steps needed
            with tracer.span(f"ChatGroq (step {i+1})", "llm",
                             inputs={"messages": messages}) as llm_span:
                response = client.chat.completions.create(
                    model=GROQ_MODEL, messages=messages, stop=["Observation:"]
                )
                content = response.choices[0].message.content
                llm_span.outputs = {
                    "content":           content,
                    "model":             GROQ_MODEL,
                    "prompt_tokens":     response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                }

            print(f"\n--- STEP {i+1} ---\n{content}")
            messages.append({"role": "assistant", "content": content})
            final_content = content

            # Parse and execute the first Action: line
            if "Action:" in content and "(" in content:
                try:
                    action_part = content.split("Action:")[1].split("\n")[0].strip()
                    tool_name   = action_part.split("(")[0].strip()
                    tool_arg    = action_part.split("(")[1].split(")")[0].strip().strip("'\"")

                    if tool_name in TOOLS:
                        with tracer.span(tool_name, "tool",
                                         inputs={"arg": tool_arg}) as tool_span:
                            observation = TOOLS[tool_name](tool_arg)
                            tool_span.outputs = {"result": observation}
                        print(f"Observation: {observation}")
                        messages.append({"role": "user",
                                         "content": f"Observation: {observation}"})
                    else:
                        error = (f"Observation: Error — '{tool_name}' is not a valid tool. "
                                 f"Use one of: {list(TOOLS.keys())}")
                        print(error)
                        messages.append({"role": "user", "content": error})
                except Exception:
                    messages.append({"role": "user",
                                     "content": "Observation: Could not parse action. "
                                                "Use format: tool_name(argument)"})
            else:
                break   # no action → agent is done

        root.outputs = {"output": final_content}

    return final_content


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Run two companies so you get two sub-traces to compare
    run_due_diligence("NovaCorp")
    run_due_diligence("QuantumTek")

    # ── Raw trace ─────────────────────────────────────────────────────────────
    tracer.print_trace()
    storage.save(tracer, "complex_trace.json")

    # ── Analysis ──────────────────────────────────────────────────────────────
    report = analysis.state_diff(tracer)
    analysis.print_state_diff(report)

    branch_report = analysis.branching(tracer)
    analysis.print_branching(branch_report)

    sig_report = analysis.signature(tracer)
    analysis.print_signature(sig_report)

    # ── Graphs ────────────────────────────────────────────────────────────────
    graph = analysis.build_graph(tracer)
    analysis.print_ascii(graph)
    analysis.render(graph, "complex_decision_graph.png")

    analysis.render_architecture(tracer, "complex_architecture.png")
