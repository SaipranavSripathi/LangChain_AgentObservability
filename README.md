# LangChain Agent Observability

Examples and a small **custom tracing library** for observing multi-step LLM agents: hierarchical spans (chain → LLM → tool), JSON export, and analysis that turns traces into **decision graphs** and **architecture diagrams**. The same agent patterns are also shown with **[LangSmith](https://docs.smith.langchain.com/)** using Groq’s OpenAI-compatible API.

**Repository:** [github.com/SaipranavSripathi/LangChain_AgentObservability](https://github.com/SaipranavSripathi/LangChain_AgentObservability)

---

## What’s in this repo

| Piece | Description |
|--------|-------------|
| **`agent_trace/`** | Reusable `Tracer` + `Span` model, local JSON storage, and analysis modules. |
| **`workflow.py`** | Demo agent (Groq + tools) instrumented with the custom tracer; saves a trace and runs full analysis + PNG exports. |
| **`complex_workflow.py`** | Richer due-diligence-style scenario: more tools, failures, and branching for stress-testing traces. |
| **`langchain_traceable.py`** | Same style of agent using **`@traceable`** and **`wrap_openai`** so runs show up in LangSmith (still calls Groq via `base_url`). |
| **`generate_architecture.py`** | Load a saved `*.json` trace and render an architecture diagram (no LLM call). |
| **`custom_tracer.py`** | Standalone earlier variant of the tracer + agent (useful as a single-file reference). |

### Analysis toolkit (`agent_trace.analysis`)

- **State diff** — how the agent’s “mental state” shifts across LLM steps.  
- **Branching** — where the conversation flow splits or retries.  
- **Signature** — compact fingerprint of the run pattern.  
- **Graph** — ASCII flow, Mermaid-friendly structure, and **matplotlib** renders (`decision_graph.png`, `agent_architecture.png`, etc.).

---

## Requirements

- Python **3.10+** recommended  
- A **[Groq](https://console.groq.com/)** API key (`GROQ_API_KEY`) for the runnable demos  
- Optional: **[LangSmith](https://smith.langchain.com/)** API key for `langchain_traceable.py` (`LANGSMITH_API_KEY`, `LANGSMITH_TRACING=true`)

---

## Quick start

```bash
git clone https://github.com/SaipranavSripathi/LangChain_AgentObservability.git
cd LangChain_AgentObservability

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt

export GROQ_API_KEY="your-groq-api-key"
```

### Custom tracer + graphs

```bash
python workflow.py
```

This writes `workflow_trace.json` and produces analysis in the terminal plus images such as `decision_graph.png` and `agent_architecture.png` (when matplotlib is available).

**Complex scenario:**

```bash
python complex_workflow.py
```

### Architecture diagram from an existing trace

```bash
python generate_architecture.py workflow_trace.json my_arch.png
```

### LangSmith + Groq

Set LangSmith env vars (shell **before** running — do not paste `export` lines into `.py` files):

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY="your-langsmith-api-key"
export GROQ_API_KEY="your-groq-api-key"

python langchain_traceable.py
```

---

## Design notes

- **Custom path:** Spans nest via a context-manager stack, similar in spirit to OpenTelemetry-style traces but stored as JSON for offline inspection and custom graph layout.  
- **LangSmith path:** Groq is used through the **OpenAI Python client** with `base_url=https://api.groq.com/openai/v1`, so `wrap_openai` records chat completions without a separate Groq SDK.  
- **Security:** Never commit API keys. Use environment variables or a secrets manager.

---

## License

Use and modify freely for learning and projects; add a `LICENSE` file if you want a formal OSS license.

---

## Author

[Saipranav Sripathi](https://github.com/SaipranavSripathi)
