import os
import json
from openai import OpenAI
from agent_trace import Tracer, analysis, storage

# Configuration
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.3-70b-versatile"
_api_key = os.environ.get("GROQ_API_KEY", "")

client = OpenAI(api_key=_api_key, base_url=GROQ_BASE_URL)
tracer = Tracer()

# --- TOOLS ---
def get_company_policy(topic: str) -> str:
    """Useful for internal company rules."""
    policies = {"vacation": "20 days per year.", "remote": "Hybrid allowed."}
    return policies.get(topic.lower(), "Policy not found.")

def web_search(query: str) -> str:
    """Useful for general world knowledge."""
    return f"Search result for {query}: The current CEO of the company is Jane Doe."

TOOLS = {
    "get_company_policy": get_company_policy,
    "web_search": web_search
}


def run_agent(question: str):
    with tracer.span("workflow/run_agent", "chain", inputs={"question": question}) as root:

        messages = [
            {"role": "system", "content": "You are a helpful assistant. Use tools if needed.\n"
                                         "AVAILABLE TOOLS: " + ", ".join(TOOLS.keys()) + "\n"
                                         "Format: Thought: <reasoning>\nAction: tool_name(args)"},
            {"role": "user", "content": question}
        ]

        final_content = ""

        for i in range(5): # Increased steps for self-correction
            # --- LLM span ---
            with tracer.span(f"ChatGroq (step {i+1})", "llm", inputs={"messages": messages}) as llm_span:
                response = client.chat.completions.create(model=GROQ_MODEL, messages=messages, stop=["Observation:"])
                content = response.choices[0].message.content
                llm_span.outputs = {
                    "content": content,
                    "model": GROQ_MODEL,
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                }

            print(f"\n--- STEP {i+1} ---\n{content}")
            messages.append({"role": "assistant", "content": content})
            final_content = content

            if "Action:" in content and "(" in content:
                try:
                    # Robust parsing
                    action_part = content.split("Action:")[1].split("\n")[0].strip()
                    tool_name = action_part.split("(")[0].strip()
                    tool_arg = action_part.split("(")[1].split(")")[0].strip().strip("'\"")

                    if tool_name in TOOLS:
                        # --- Tool span ---
                        with tracer.span(tool_name, "tool", inputs={"arg": tool_arg}) as tool_span:
                            observation = TOOLS[tool_name](tool_arg)
                            tool_span.outputs = {"result": observation}
                        print(f"Observation: {observation}")
                        messages.append({"role": "user", "content": f"Observation: {observation}"})
                    else:
                        # SELF-CORRECTION TRIGGER
                        error_msg = f"Observation: Error - Tool '{tool_name}' does not exist. Use one of: {list(TOOLS.keys())}"
                        print(error_msg)
                        messages.append({"role": "user", "content": error_msg})
                except Exception as e:
                    messages.append({"role": "user", "content": f"Observation: Error parsing action. Use format tool_name(arg)."})
            else:
                break

        root.outputs = {"output": final_content}

    return final_content

if __name__ == "__main__":
    # Giving it a specific company context so it doesn't get confused
    run_agent("I am asking about 'TechCorp'. Who is the CEO and what is the vacation policy?")

    tracer.print_trace()
    storage.save(tracer, "workflow_trace.json")

    # ── Analysis ──────────────────────────────────────────────────────────
    report = analysis.state_diff(tracer)
    analysis.print_state_diff(report)

    branch_report = analysis.branching(tracer)
    analysis.print_branching(branch_report)

    sig_report = analysis.signature(tracer)
    analysis.print_signature(sig_report)

    # ── Decision Graph ────────────────────────────────────────────────────
    graph = analysis.build_graph(tracer)
    analysis.print_ascii(graph)
    analysis.render(graph, "decision_graph.png")

    # ── Architecture diagram (general state machine) ───────────────────────
    analysis.render_architecture(tracer, "agent_architecture.png")