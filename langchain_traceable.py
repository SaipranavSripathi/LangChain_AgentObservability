import os
import json
from openai import OpenAI
from langsmith import traceable
from langsmith.wrappers import wrap_openai

# Configuration
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.3-70b-versatile"
_api_key = os.environ.get("GROQ_API_KEY", "") 

if not _api_key:
    raise RuntimeError("Set GROQ_API_KEY in your environment.")

# Wrap the OpenAI client to automatically trace all LLM calls
client = wrap_openai(
    OpenAI(api_key=_api_key, base_url=GROQ_BASE_URL)
)

# --- TOOLS ---
# We mark these as "tool" run_type so they show up as specific spans in your graph
@traceable(run_type="tool")
def get_company_policy(topic: str) -> str:
    """Useful for internal company rules."""
    policies = {"vacation": "20 days per year.", "remote": "Hybrid allowed."}
    return policies.get(topic.lower(), "Policy not found.")

@traceable(run_type="tool")
def web_search(query: str) -> str:
    """Useful for general world knowledge."""
    return f"Search result for {query}: The current CEO of the company is Jane Doe."

TOOLS = {
    "get_company_policy": get_company_policy,
    "web_search": web_search
}

# --- THE AGENT LOOP ---
# [KEEPING ORIGINAL COMMENTED CODE AS REQUESTED]
# def run_agent(question: str):
#     messages = [
#         {"role": "system", "content": "You are a helpful assistant. Use tools if needed. "
#                                      "If you use a tool, YOU MUST use this format:\n"
#                                      "Thought: <reasoning>\n"
#                                      "Action: tool_name(argument)\n"
#                                      "If you have the final answer, just provide it without 'Action:'."},
#         {"role": "user", "content": question}
#     ]
#     
#     for i in range(3):
#         response = client.chat.completions.create(
#             model=GROQ_MODEL,
#             messages=messages,
#             stop=["Observation:"]
#         )
#         
#         content = response.choices[0].message.content
#         print(f"\n--- STEP {i+1} ---\n{content}")
#         messages.append({"role": "assistant", "content": content})
#
#         # IMPROVED PARSING
#         if "Action:" in content and "(" in content:
#             try:
#                 action_line = [l for l in content.split('\n') if "Action:" in l][0]
#                 # Extract tool name and argument safely
#                 parts = action_line.replace("Action:", "").strip().split('(')
#                 tool_name = parts[0].strip()
#                 tool_arg = parts[1].split(')')[0].strip().strip('"').strip("'")
#                 
#                 if tool_name in TOOLS:
#                     observation = TOOLS[tool_name](tool_arg)
#                     print(f"Observation: {observation}")
#                     messages.append({"role": "user", "content": f"Observation: {observation}"})
#                 else:
#                     print(f"Error: Tool '{tool_name}' not found.")
#                     break
#             except Exception as e:
#                 print(f"Parsing Error: {e}")
#                 break
#         elif "Action: None" in content or "Action:" not in content:
#             print("\n--- Final Answer Reached ---")
#             break
#
#     return content

# The @traceable decorator here captures the entire loop as one "Parent" trace
@traceable(run_type="chain", name="Custom_Agent_Loop")
def run_agent(question: str):
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools if needed.\n"
                                     "AVAILABLE TOOLS: " + ", ".join(TOOLS.keys()) + "\n"
                                     "Format: Thought: <reasoning>\nAction: tool_name(args)"},
        {"role": "user", "content": question}
    ]
    
    for i in range(5): # Increased steps for self-correction
        # This call is automatically traced because we used wrap_openai above
        response = client.chat.completions.create(
            model=GROQ_MODEL, 
            messages=messages, 
            stop=["Observation:"]
        )
        
        content = response.choices[0].message.content
        print(f"\n--- STEP {i+1} ---\n{content}")
        messages.append({"role": "assistant", "content": content})

        if "Action:" in content and "(" in content:
            try:
                # Robust parsing
                action_part = content.split("Action:")[1].split("\n")[0].strip()
                tool_name = action_part.split("(")[0].strip()
                tool_arg = action_part.split("(")[1].split(")")[0].strip().strip("'\"")
                
                if tool_name in TOOLS:
                    # This call is traced because we added @traceable to the tool functions
                    observation = TOOLS[tool_name](tool_arg)
                    print(f"Observation: {observation}")
                    messages.append({"role": "user", "content": f"Observation: {observation}"})
                else:
                    # SELF-CORRECTION TRIGGER
                    error_msg = f"Observation: Error - Tool '{tool_name}' does not exist. Use one of: {list(TOOLS.keys())}"
                    print(error_msg)
                    messages.append({"role": "user", "content": error_msg})
            except Exception as e:
                messages.append({"role": "user", "content": "Observation: Error parsing action. Use format tool_name(arg)."})
        else:
            # No action or final answer reached
            break

    return messages[-1]["content"]

if __name__ == "__main__":
    # Make sure your LANGSMITH_API_KEY and LANGSMITH_TRACING=true are in your environment
    run_agent("I am asking about 'TechCorp'. Who is the CEO and what is the vacation policy?")
