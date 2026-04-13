"""
generate_architecture.py
------------------------
Load a saved trace file and render the agent architecture diagram from it.

Usage:
    python generate_architecture.py                        # uses workflow_trace.json
    python generate_architecture.py my_trace.json          # custom trace file
    python generate_architecture.py trace.json arch.png    # custom output path too
"""

import sys
from agent_trace import storage, analysis

trace_path = sys.argv[1] if len(sys.argv) > 1 else "workflow_trace.json"
out_path   = sys.argv[2] if len(sys.argv) > 2 else "agent_architecture.png"

print(f"Loading trace from  : {trace_path}")
tracer = storage.load_tracer(trace_path)

print(f"LLM spans found     : {len(tracer.get_llm_spans())}")
print(f"Tool spans found    : {len(tracer.get_tool_spans())}")

analysis.render_architecture(tracer, out_path)
