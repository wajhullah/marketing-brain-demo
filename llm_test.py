"""LLM-path verification against DeepSeek (deepseek-flash).

Run:  python llm_test.py
Prints: config, a direct structured-output probe, a full approve cycle,
and the LLM trace events so we can see whether function-calling and the
structured Proposal actually came from the model (vs the deterministic path).
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage, SystemMessage

from ad_platform import MockAdPlatform
from agent import MarketingBrainAgent, Proposal
from brain import CONTEXT_KIND, DECISION_KIND, DEFAULT_CONTEXT, MemoryStore
from trace import EVENT_LLM_CALL, TraceStore


def main() -> int:
    print("=== config ===")
    print("OPENAI_MODEL    =", os.getenv("OPENAI_MODEL"))
    print("OPENAI_BASE_URL =", os.getenv("OPENAI_BASE_URL"))
    key = os.getenv("OPENAI_API_KEY") or ""
    print("OPENAI_API_KEY  =", f"set (len {len(key)})" if key else "MISSING")

    with tempfile.TemporaryDirectory() as tmp:
        brain = MemoryStore(os.path.join(tmp, "brain.db"))
        platform = MockAdPlatform()
        trace = TraceStore(os.path.join(tmp, "trace.db"))
        brain.remember(CONTEXT_KIND, DEFAULT_CONTEXT)
        agent = MarketingBrainAgent(brain, platform, trace)

        if not agent.llm:
            print("\nNO LLM — check .env (OPENAI_API_KEY)")
            return 1

        # 1) direct structured-output probe
        print("\n=== structured output probe (Proposal) ===")
        try:
            so = agent.llm.with_structured_output(Proposal, include_raw=True)
            res = so.invoke([
                SystemMessage(content=(
                    "You are an ad-ops decision layer. Produce a single proposed action."
                )),
                HumanMessage(content=(
                    "Leak: cam_retargeting spend up 132% over 7d, ROAS 1.2 vs target 3.0 "
                    "and still falling. Propose a reallocate action."
                )),
            ])
            parsed = res.get("parsed")
            print("parsed type:", type(parsed).__name__ if parsed else None)
            print("parsed:", parsed.model_dump() if parsed else None)
            if res.get("parsing_error"):
                print("parsing_error:", res["parsing_error"])
        except Exception as e:
            print("structured output ERROR:", type(e).__name__, str(e)[:300])

        # 2) full cycle
        print("\n=== full agent cycle ===")
        tid = "llm-test"
        out = agent.run(tid)
        v = out["values"]
        analysis = v.get("analysis", {})
        print("llm_summary:", repr((analysis.get("llm_summary") or "")[:400]))
        print("leaks:", json.dumps(analysis.get("leaks"), default=str))
        print("proposal:", json.dumps(v.get("proposal"), default=str))
        print("next nodes:", out["next"])

        out2 = agent.resume(tid, "approve")
        print("decision:", out2["values"].get("decision"))
        print("result:", json.dumps(out2["values"].get("result"), default=str))

        # 3) trace diagnostics
        print("\n=== LLM trace events ===")
        llm_events = [e for e in trace.events(thread_id=tid) if e["event_type"] == EVENT_LLM_CALL]
        print("count:", len(llm_events))
        for e in llm_events:
            inp = json.loads(e["input"]) if e["input"] else {}
            print(f"  {e['name']}: tokens={e['token_count']} "
                  f"preview={inp.get('content_preview')!r} error={inp.get('error')!r}")

        # did the LLM actually drive the analysis (tool calls)?
        tool_events = [e for e in trace.events(thread_id=tid) if e["event_type"] == "tool_call"]
        print("\ntool-call events:", len(tool_events))

        brain.close()
        trace.close()

    print("\nDONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
