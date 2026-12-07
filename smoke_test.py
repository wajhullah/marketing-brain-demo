"""Offline end-to-end verification of the agent flow (no API key needed).

Run:  python smoke_test.py

Covers the acceptance criteria deterministically:
  analyze -> decide -> interrupt -> approve -> execute -> record
  and the reject path (nothing executes, rejection recorded).
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ad_platform import LEAK_CAMPAIGN_ID, MockAdPlatform
from agent import MarketingBrainAgent
from brain import CONTEXT_KIND, DECISION_KIND, DEFAULT_CONTEXT, MemoryStore
from trace import TraceStore


def build(tmp: str):
    brain = MemoryStore(os.path.join(tmp, "brain.db"))
    platform = MockAdPlatform()
    trace = TraceStore(os.path.join(tmp, "trace.db"))
    brain.remember(CONTEXT_KIND, DEFAULT_CONTEXT)
    agent = MarketingBrainAgent(brain, platform, trace, use_llm=False)
    return brain, platform, trace, agent


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        brain, platform, trace, agent = build(tmp)

        # 1) On load: detect leak, pause with a proposal.
        tid = "test-approve"
        old_budget = platform.campaigns[LEAK_CAMPAIGN_ID]["daily_budget"]
        out = agent.run(tid)
        proposal = out["values"].get("proposal")
        assert proposal and proposal["verdict"] == "propose", "expected a proposal on load"
        assert "human_approval" in out["next"], "expected to pause at human_approval"
        assert proposal["campaign_id"] == LEAK_CAMPAIGN_ID
        print(
            f"[ok] analyze+decide: leak detected -> {proposal['action']} "
            f"{proposal['campaign_id']} to ${proposal['new_daily_budget']}"
        )

        # 1b) Prove the graph HALTED at the interrupt — it did not run straight
        # through to execute/record before a human resumed it.
        snap = agent.graph.get_state({"configurable": {"thread_id": tid}})
        assert list(snap.next) == ["human_approval"], f"expected pause at human_approval, got {snap.next}"
        assert platform.campaigns[LEAK_CAMPAIGN_ID]["daily_budget"] == old_budget, \
            "execute ran before approval!"
        assert brain.recall(DECISION_KIND) == [], "record ran before approval!"
        interrupts = [getattr(i, "value", i) for i in snap.interrupts]
        assert interrupts and interrupts[0].get("type") == "approval_request", \
            "interrupt payload not surfaced"
        assert interrupts[0].get("proposal") == proposal, "interrupt payload missing the proposal"
        print("[ok] interrupt: paused at human_approval — nothing executed/recorded, payload surfaced")

        # 2) Approve -> execute + record.
        out2 = agent.resume(tid, "approve")
        v2 = out2["values"]
        assert v2.get("decision") == "approve" and v2.get("approved") is True
        assert (v2.get("result") or {}).get("status") == "executed"
        new_budget = platform.campaigns[LEAK_CAMPAIGN_ID]["daily_budget"]
        assert new_budget == proposal["new_daily_budget"] and new_budget < old_budget
        decisions = brain.recall(DECISION_KIND)
        assert len(decisions) == 1 and decisions[0]["decision"] == "approve"
        print(f"[ok] approve: budget reallocated {old_budget} -> {new_budget} | decision logged")

        # 3) Reject path (fresh thread, reset data).
        platform.reset()
        tid2 = "test-reject"
        agent.run(tid2)
        before = platform.campaigns[LEAK_CAMPAIGN_ID]["daily_budget"]
        out4 = agent.resume(tid2, "reject")
        v4 = out4["values"]
        assert v4.get("decision") == "reject" and v4.get("approved") is False
        assert platform.campaigns[LEAK_CAMPAIGN_ID]["daily_budget"] == before, "reject must not change budget"
        assert (v4.get("result") or {}).get("status") == "rejected"
        assert brain.recall(DECISION_KIND)[0]["decision"] == "reject"
        print("[ok] reject: nothing executed, rejection logged")

        # 4) Trace contains node + tool events for the thread.
        events = trace.events(thread_id=tid)
        types = {e["event_type"] for e in events}
        assert "tool_call" in types and "node_end" in types
        print(f"[ok] trace: {len(events)} events (types={sorted(types)})")

        brain.close()
        trace.close()

    print("\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
