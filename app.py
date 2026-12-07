"""Streamlit UI for the Marketing Brain demo.

Shows (a) the Brain's memory, (b) the campaign table with the leak highlighted,
(c) the agent's latest proposal with Approve/Reject buttons that resume the
LangGraph checkpoint, and (d) a scrolling trace/decision log.

On first load it auto-runs the agent, which detects the seeded budget leak and
pauses at the human-approval interrupt with a proposal on screen.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any

import pandas as pd
import streamlit as st

from ad_platform import MockAdPlatform
from agent import MarketingBrainAgent
from brain import CONTEXT_KIND, DECISION_KIND, DEFAULT_CONTEXT, MemoryStore
from trace import TraceStore

st.set_page_config(page_title="Marketing Brain — Ad-Ops Agent", page_icon="🧠", layout="wide")

DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DB_DIR, exist_ok=True)


@st.cache_resource
def build_runtime():
    """Build singletons once per process (keeps the LangGraph checkpoint alive
    across Streamlit reruns)."""
    brain = MemoryStore(os.path.join(DB_DIR, "brain.db"))
    platform = MockAdPlatform()
    trace = TraceStore(os.path.join(DB_DIR, "trace.db"))
    if not brain.recall(CONTEXT_KIND):
        brain.remember(CONTEXT_KIND, DEFAULT_CONTEXT)
    agent = MarketingBrainAgent(brain, platform, trace)
    return brain, platform, trace, agent


brain, platform, trace, agent = build_runtime()

# ------------------------------------------------------------------ session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id: str | None = None
    st.session_state.status: str = "idle"
    st.session_state.proposal: dict[str, Any] | None = None
    st.session_state.analysis: dict[str, Any] | None = None
    st.session_state.final_values: dict[str, Any] | None = None
    st.session_state.error: str | None = None


def start_run() -> None:
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.proposal = None
    st.session_state.analysis = None
    st.session_state.final_values = None
    st.session_state.error = None
    try:
        out = agent.run(st.session_state.thread_id)
        values = out["values"]
        st.session_state.analysis = values.get("analysis")
        proposal = values.get("proposal")
        st.session_state.proposal = proposal
        if proposal and proposal.get("verdict") == "propose" and "human_approval" in out["next"]:
            st.session_state.status = "pending_approval"
        else:
            st.session_state.status = "completed"
            st.session_state.final_values = values
    except Exception as exc:  # surface the error in the UI rather than crashing
        st.session_state.error = f"{type(exc).__name__}: {exc}"
        st.session_state.status = "error"


def resume_run(decision: str) -> None:
    try:
        out = agent.resume(st.session_state.thread_id, decision)
        st.session_state.final_values = out["values"]
        st.session_state.status = "completed"
    except Exception as exc:
        st.session_state.error = f"{type(exc).__name__}: {exc}"
        st.session_state.status = "error"


if st.session_state.status == "idle":
    start_run()

# ------------------------------------------------------------------ helpers
def campaign_rows(analysis: dict[str, Any] | None) -> pd.DataFrame:
    leak_ids = {l["campaign_id"] for l in (analysis or {}).get("leaks", [])}
    rows = []
    for c in platform.list_campaigns():
        m = platform.get_campaign_metrics(c["id"])
        rows.append(
            {
                "id": c["id"],
                "Campaign": c["name"],
                "Status": c["status"],
                "Daily budget": c["daily_budget"],
                "Spend today": m.get("spend_today"),
                "Spend 7d trend %": m.get("spend_trend_pct"),
                "ROAS": m.get("roas"),
                "ROAS 7d trend %": m.get("roas_trend_pct"),
                "Leak": "⚠️" if c["id"] in leak_ids else "",
            }
        )
    df = pd.DataFrame(rows)

    def highlight(row: pd.Series) -> list[str]:
        color = "background-color: #ffe9e9" if row["Leak"] else ""
        return [color] * len(row)

    return df.style.apply(highlight, axis=1)


def fmt(x: Any) -> str:
    if isinstance(x, float):
        return f"{x:,.2f}"
    return str(x)


# ------------------------------------------------------------------ layout
st.title("🧠 Marketing Brain — Ad-Ops Agent")
st.caption(
    "Shared memory + a semi-autonomous ad-ops agent with human-approval gating. "
    "Mirrors Nas.com's product pattern."
)

with st.sidebar:
    st.header("Controls")
    mode = "LLM" if agent.llm else "Deterministic (no OPENAI_API_KEY)"
    st.caption(f"Mode: **{mode}** · Model: `{os.getenv('OPENAI_MODEL', 'gpt-4o-mini')}`")
    if agent.llm is None:
        st.info("No `OPENAI_API_KEY` set — running the offline deterministic path. "
                "Add a key (and optional `OPENAI_BASE_URL`) to `.env` for LLM reasoning.")
    if st.button("↻ New analysis run", width="stretch"):
        start_run()
        st.rerun()
    if st.button("♻ Reset mock ad data", width="stretch"):
        platform.reset()
        start_run()
        st.rerun()
    st.divider()
    st.caption(f"Thread: `{st.session_state.thread_id[:8] if st.session_state.thread_id else '—'}…`")

if st.session_state.error:
    st.error(st.session_state.error)

tab_overview, tab_campaigns, tab_brain, tab_trace = st.tabs(
    ["Proposal & Decision", "Campaigns", "Marketing Brain", "Trace Log"]
)

# ------------------------------------------------------------ proposal tab
with tab_overview:
    proposal = st.session_state.proposal
    analysis = st.session_state.analysis

    if st.session_state.status == "pending_approval" and proposal:
        leak = (analysis or {}).get("leaks", [])
        st.subheader("⚠️ Budget leak detected")
        if leak:
            l = leak[0]
            st.error(
                f"**{l['name']}** — spend up **{l['spend_trend_pct']:.0f}%** over 7d, "
                f"ROAS **{l['roas']:.2f}** vs target **{l['target_roas']:.1f}** "
                f"(trend {l['roas_trend_pct']:.0f}%)."
            )

        st.subheader("Proposed action")
        st.info(
            f"**{proposal['action'].title()}** — set `{proposal['campaign_id']}` daily budget to "
            f"**${fmt(proposal['new_daily_budget'])}**"
            + (
                f", move freed budget to `{proposal['transfer_to_campaign_id']}`"
                if proposal.get("transfer_to_campaign_id")
                else ""
            )
            + f"\n\n> {proposal['justification']}"
        )

        c1, c2, c3 = st.columns([1, 1, 3])
        with c1:
            if st.button("✅ Approve", type="primary", width="stretch"):
                resume_run("approve")
                st.rerun()
        with c2:
            if st.button("❌ Reject", type="secondary", width="stretch"):
                resume_run("reject")
                st.rerun()

        st.caption("The graph is paused at the `human_approval` interrupt. "
                   "Nothing executes until you approve.")

    elif st.session_state.status == "completed":
        final = st.session_state.final_values or {}
        result = final.get("result") or {}
        decision = final.get("decision")
        if proposal and proposal.get("verdict") == "no_action":
            st.success("No budget leak — agent took no action.")
        elif decision == "approve":
            st.success("✅ Approved — the agent executed the change and recorded it in the Brain.")
            if result.get("steps"):
                st.json(result["steps"])
        elif decision == "reject":
            st.warning("❌ Rejected — nothing executed. The rejection was recorded in the Brain.")
        else:
            st.info("Run complete.")

    if analysis and analysis.get("llm_summary"):
        with st.expander("Agent analysis (LLM)"):
            st.write(analysis["llm_summary"])

    st.divider()
    st.subheader("Decision log (from the Brain)")
    decisions = brain.recall(DECISION_KIND)
    if not decisions:
        st.caption("No decisions recorded yet.")
    for d in decisions:
        p = d.get("proposal", {})
        st.markdown(
            f"`{d.get('_created_at', '')}` — **{d.get('decision')}** "
            f"({d.get('approved') and 'approved' or 'rejected'}) · action=`{p.get('action')}` "
            f"· status=`{(d.get('result') or {}).get('status')}`"
        )

# ------------------------------------------------------------ campaigns tab
with tab_campaigns:
    st.subheader("Campaign metrics")
    styled = campaign_rows(analysis)
    st.dataframe(styled, width="stretch", hide_index=True)
    st.caption("The leak row is highlighted. Budgets reflect the live mock state "
               "(so an approved reallocation changes the table above).")

    with st.expander("Raw ad-platform tool call log"):
        for entry in platform.get_call_log():
            st.markdown(
                f"`{entry['ts']}` — **{entry['tool']}** `{json.dumps(entry['args'])}` → "
                f"`{json.dumps(entry['result'], default=str)}`"
            )

# ----------------------------------------------------------------- brain tab
with tab_brain:
    st.subheader("Business context")
    st.json(brain.recall(CONTEXT_KIND), expanded=True)

    st.subheader("Decision log (kind=`decision`)")
    decisions = brain.recall(DECISION_KIND)
    if not decisions:
        st.caption("Empty — run an analysis and approve/reject to write the first decision.")
    for d in decisions:
        with st.expander(f"{d.get('decision')} · {d.get('_created_at', '')}"):
            st.json(d)

# ----------------------------------------------------------------- trace tab
with tab_trace:
    st.subheader("Trace log (nodes · tool calls · LLM calls)")
    events = trace.events(thread_id=st.session_state.thread_id)
    if not events:
        st.caption("No trace events for this thread yet.")
    with st.container(height=480):
        for e in events:
            tokens = e["token_count"] if e["token_count"] is not None else "—"
            latency = f"{e['latency_ms']}ms" if e["latency_ms"] is not None else "—"
            st.markdown(
                f"`{e['ts'][11:19]}` **{e['event_type']}** `{e['name']}` "
                f"· {latency} · {tokens} tok"
            )
            with st.expander("in / out"):
                st.json(
                    {
                        "input": json.loads(e["input"]) if e["input"] else None,
                        "output": json.loads(e["output"]) if e["output"] else None,
                    }
                )
