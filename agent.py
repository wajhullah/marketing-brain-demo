"""The semi-autonomous ad-ops agent, orchestrated with LangGraph.

Graph:  analyze -> decide -> human_approval (interrupt) -> execute -> record

Guardrail (the human-in-the-loop requirement): only *read* tools are available
during analysis. The *write* tools (``reallocate_budget``, ``pause_campaign``)
are invoked solely by the ``execute`` node, which runs only after a human
approves via the LangGraph ``interrupt``. Rejecting the proposal means those
tools never execute.

If ``OPENAI_API_KEY`` is set (optionally with ``OPENAI_BASE_URL`` for a
local/RunPod vLLM endpoint), the LLM writes the analysis and the proposal and is
given the read tools for real function-calling. If no key is present — or the
LLM errors — the agent falls back to a fully deterministic path so the demo and
its tests still run end-to-end offline.
"""
from __future__ import annotations

import json
import os
import time
from typing import Annotated, Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from ad_platform import MockAdPlatform
from brain import DECISION_KIND, MemoryStore
from trace import (
    EVENT_LLM_CALL,
    EVENT_NODE_END,
    EVENT_NODE_START,
    EVENT_TOOL_CALL,
    TraceStore,
)

load_dotenv()

try:  # langchain-openai is optional at import time so the offline path works.
    from langchain_openai import ChatOpenAI
    _HAS_LANGCHAIN_OPENAI = True
except ImportError:  # pragma: no cover
    ChatOpenAI = None  # type: ignore
    _HAS_LANGCHAIN_OPENAI = False

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TARGET_ROAS = 3.0

# Leak heuristic: spend growing fast AND ROAS below target AND still falling.
LEAK_SPEND_TREND_THRESHOLD = 50.0
MAX_TOOL_ROUNDS = 6

INITIAL_PROMPT = (
    "Analyze the current ad-campaign performance and flag any budget leak."
)

ANALYZE_SYSTEM = (
    "You are an ad-ops analyst. Use the tools to inspect campaign performance. "
    "Call list_campaigns first, then get_campaign_metrics for each campaign. "
    "Summarize what you find in plain language, focusing on any campaign whose "
    "spend is rising while ROAS falls below target.\n\n"
    "Marketing Brain context (targets, goals, brand):\n{context}"
)

DECIDE_SYSTEM = (
    "You are an ad-ops decision layer. Given the leak and the campaign table, "
    "produce a single proposed action. Prefer 'reallocate' (cut the leaking "
    "campaign's daily budget and note which high-ROAS campaign should receive "
    "the freed budget) unless pausing is clearly better.\n\n"
    "Leak detected:\n{leak}\n\nCampaigns:\n{campaigns}"
)


class AgentState(TypedDict, total=False):
    """LangGraph state. ``total=False`` — optional fields are read with .get()."""

    messages: Annotated[list, add_messages]
    analysis: dict[str, Any]
    proposal: dict[str, Any]
    decision: str
    approved: bool
    result: dict[str, Any]


class Proposal(BaseModel):
    """Structured output the decide node asks the LLM to produce."""

    verdict: Literal["propose", "no_action"]
    action: Literal["reallocate", "pause", "noop"]
    campaign_id: str | None = None
    new_daily_budget: float | None = None
    transfer_to_campaign_id: str | None = None
    justification: str = ""


NO_ACTION_PROPOSAL: dict[str, Any] = {
    "verdict": "no_action",
    "action": "noop",
    "campaign_id": None,
    "new_daily_budget": None,
    "transfer_to_campaign_id": None,
    "justification": "No budget leak detected — all active campaigns are within target ROAS.",
}


class MarketingBrainAgent:
    """Owns the graph plus its dependencies (brain, platform, trace, llm)."""

    def __init__(
        self,
        brain: MemoryStore,
        platform: MockAdPlatform,
        trace_store: TraceStore,
        llm: Any = None,
        use_llm: bool = True,
    ) -> None:
        self.brain = brain
        self.platform = platform
        self.trace = trace_store
        self.llm = llm if llm is not None else (self._build_llm() if use_llm else None)
        self.checkpointer = MemorySaver()
        self._make_tools()
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ llm
    def _build_llm(self) -> Any:
        if not _HAS_LANGCHAIN_OPENAI or not os.getenv("OPENAI_API_KEY"):
            return None
        kwargs: dict[str, Any] = {
            "model": os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
            "temperature": 0,
        }
        base_url = os.getenv("OPENAI_BASE_URL")
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)

    # ----------------------------------------------------------------- tools
    def _make_tools(self) -> None:
        platform = self.platform

        @tool
        def list_campaigns() -> list[dict[str, Any]]:
            """List every ad campaign with id, name, objective, budget, status."""
            return platform.list_campaigns()

        @tool
        def get_campaign_metrics(campaign_id: str) -> dict[str, Any]:
            """Get one campaign's performance snapshot + 7-day trends (spend, ROAS)."""
            return platform.get_campaign_metrics(campaign_id)

        @tool
        def reallocate_budget(campaign_id: str, new_daily_budget: float) -> dict[str, Any]:
            """Set a campaign's daily budget. WRITE tool — only after human approval."""
            return platform.reallocate_budget(campaign_id, new_daily_budget)

        @tool
        def pause_campaign(campaign_id: str) -> dict[str, Any]:
            """Pause a campaign. WRITE tool — only after human approval."""
            return platform.pause_campaign(campaign_id)

        self.read_tools = [list_campaigns, get_campaign_metrics]
        self.tool_map = {
            "list_campaigns": list_campaigns,
            "get_campaign_metrics": get_campaign_metrics,
            "reallocate_budget": reallocate_budget,
            "pause_campaign": pause_campaign,
        }

    # ---------------------------------------------------------------- helpers
    def _call_tool(self, name: str, args: dict[str, Any], thread_id: str) -> Any:
        t0 = time.perf_counter()
        result = self.tool_map[name].invoke(args)
        latency = int((time.perf_counter() - t0) * 1000)
        self.trace.log(thread_id, EVENT_TOOL_CALL, name, input=args, output=result, latency_ms=latency)
        return result

    def _log_llm(self, message: Any, thread_id: str, node: str) -> None:
        usage = getattr(message, "usage_metadata", None) or {}
        total = usage.get("total_tokens")
        if total is None:
            total = usage.get("input_tokens", 0) + usage.get("output_tokens", 0) or None
        preview = (message.content or "")[:200] if getattr(message, "content", None) else None
        self.trace.log(
            thread_id, EVENT_LLM_CALL, node,
            input={"content_preview": preview}, token_count=total or None,
        )

    def _target_roas(self, context: list[dict[str, Any]]) -> float:
        for item in context:
            kpis = item.get("kpis") or {}
            if isinstance(kpis, dict) and kpis.get("target_roas") is not None:
                return float(kpis["target_roas"])
        return DEFAULT_TARGET_ROAS

    def _extract_campaigns(self, tool_outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        campaigns: dict[str, dict[str, Any]] = {}
        for entry in tool_outputs:
            if entry["tool"] == "list_campaigns":
                for c in entry["result"]:
                    campaigns[c["id"]] = dict(c)
            elif entry["tool"] == "get_campaign_metrics":
                result = entry["result"]
                if "error" in result:
                    continue
                cid = entry["args"]["campaign_id"]
                if cid in campaigns:
                    campaigns[cid].update(result)
        return list(campaigns.values())

    def _detect_leaks(
        self, campaigns: list[dict[str, Any]], context: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        target_roas = self._target_roas(context)
        leaks: list[dict[str, Any]] = []
        for c in campaigns:
            if c.get("status") != "active":
                continue
            spend_trend = c.get("spend_trend_pct", 0.0)
            roas = c.get("roas", 0.0)
            roas_trend = c.get("roas_trend_pct", 0.0)
            if spend_trend >= LEAK_SPEND_TREND_THRESHOLD and roas < target_roas and roas_trend < 0:
                leaks.append(
                    {
                        "campaign_id": c["id"],
                        "name": c.get("name"),
                        "spend_trend_pct": spend_trend,
                        "roas": roas,
                        "roas_trend_pct": roas_trend,
                        "target_roas": target_roas,
                    }
                )
        return leaks

    def _direct_gather(self, thread_id: str) -> list[dict[str, Any]]:
        """Gather campaign data without an LLM (deterministic fallback)."""
        out: list[dict[str, Any]] = []
        camps = self._call_tool("list_campaigns", {}, thread_id)
        out.append({"tool": "list_campaigns", "args": {}, "result": camps})
        for c in camps:
            m = self._call_tool("get_campaign_metrics", {"campaign_id": c["id"]}, thread_id)
            out.append({"tool": "get_campaign_metrics", "args": {"campaign_id": c["id"]}, "result": m})
        return out

    def _llm_gather(self, context_str: str, thread_id: str) -> tuple[str | None, list[dict[str, Any]]]:
        system = SystemMessage(content=ANALYZE_SYSTEM.format(context=context_str))
        user = HumanMessage(
            content="Inspect current ad-campaign performance: call list_campaigns, "
                    "then get_campaign_metrics for each campaign, then summarize."
        )
        llm = self.llm.bind_tools(self.read_tools)
        messages: list = [system, user]
        tool_outputs: list[dict[str, Any]] = []
        for _ in range(MAX_TOOL_ROUNDS):
            resp = llm.invoke(messages)
            self._log_llm(resp, thread_id, "analyze")
            if not resp.tool_calls:
                return resp.content, tool_outputs
            messages.append(resp)
            for tc in resp.tool_calls:
                result = self._call_tool(tc["name"], tc["args"], thread_id)
                tool_outputs.append({"tool": tc["name"], "args": tc["args"], "result": result})
                messages.append(
                    ToolMessage(content=json.dumps(result, default=str), tool_call_id=tc["id"])
                )
        return None, tool_outputs

    def _pick_recipient(
        self, campaigns: list[dict[str, Any]], exclude: str
    ) -> str | None:
        best: dict[str, Any] | None = None
        for c in campaigns:
            if c["id"] == exclude or c.get("status") != "active":
                continue
            roas = c.get("roas", 0.0)
            if best is None or roas > best["roas"]:
                best = {"campaign_id": c["id"], "roas": roas}
        return best["campaign_id"] if best else None

    def _deterministic_proposal(
        self, leak: dict[str, Any], campaigns: list[dict[str, Any]]
    ) -> dict[str, Any]:
        cid = leak["campaign_id"]
        current_budget = 500.0
        for c in campaigns:
            if c["id"] == cid:
                current_budget = float(c.get("daily_budget", current_budget))
        new_budget = round(current_budget * 0.4, 2)
        recipient = self._pick_recipient(campaigns, exclude=cid)
        return {
            "verdict": "propose",
            "action": "reallocate",
            "campaign_id": cid,
            "new_daily_budget": new_budget,
            "transfer_to_campaign_id": recipient,
            "justification": (
                f"{leak['name']} spend is up {leak['spend_trend_pct']:.0f}% over 7 days while "
                f"ROAS has fallen to {leak['roas']:.2f} (target {leak['target_roas']:.1f}) and is "
                f"still dropping. Cut its daily budget to ${new_budget:.0f} and move the freed "
                f"budget to the highest-ROAS active campaign."
            ),
        }

    def _llm_proposal(
        self, leak: dict[str, Any], campaigns: list[dict[str, Any]], thread_id: str
    ) -> dict[str, Any] | None:
        if not self.llm:
            return None
        prompt = DECIDE_SYSTEM.format(
            leak=json.dumps(leak, default=str),
            campaigns=json.dumps(campaigns, default=str),
        )
        try:
            structured = self.llm.with_structured_output(Proposal, include_raw=True)
            res = structured.invoke([SystemMessage(content=prompt)])
            raw = res.get("raw")
            if raw is not None:
                self._log_llm(raw, thread_id, "decide")
            parsed = res.get("parsed")
            return parsed.model_dump() if parsed is not None else None
        except Exception as exc:  # structured output unsupported/failed -> fallback
            self.trace.log(thread_id, EVENT_LLM_CALL, "decide", input={"error": str(exc)})
            return None

    def _validate_proposal(
        self, proposal: dict[str, Any], leak: dict[str, Any], campaigns: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Guarantee the demo always produces a correct proposal for the leak."""
        cid = leak["campaign_id"]
        action = proposal.get("action")
        if proposal.get("verdict") != "propose" or action not in ("reallocate", "pause"):
            return self._deterministic_proposal(leak, campaigns)
        if proposal.get("campaign_id") != cid:
            proposal["campaign_id"] = cid
        if action == "reallocate" and proposal.get("new_daily_budget") is None:
            return self._deterministic_proposal(leak, campaigns)
        return proposal

    # ------------------------------------------------------------- graph nodes
    def _analyze(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = config["configurable"]["thread_id"]
        self.trace.log(thread_id, EVENT_NODE_START, "analyze", input={"step": "recall context + gather data"})
        t0 = time.perf_counter()

        context = self.brain.recall("context")
        context_str = json.dumps(context, default=str)

        summary: str | None = None
        tool_outputs: list[dict[str, Any]] = []
        if self.llm:
            try:
                summary, tool_outputs = self._llm_gather(context_str, thread_id)
            except Exception as exc:
                self.trace.log(thread_id, EVENT_LLM_CALL, "analyze", input={"error": str(exc)})
        if not tool_outputs:
            summary = summary or "Deterministic fallback: gathered campaign data directly."
            tool_outputs = self._direct_gather(thread_id)

        campaigns = self._extract_campaigns(tool_outputs)
        leaks = self._detect_leaks(campaigns, context)

        self.trace.log(
            thread_id, EVENT_NODE_END, "analyze",
            output={"campaigns_analyzed": len(campaigns), "leaks_found": len(leaks)},
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
        return {
            "analysis": {
                "context": context,
                "campaigns": campaigns,
                "leaks": leaks,
                "llm_summary": summary,
            }
        }

    def _decide(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = config["configurable"]["thread_id"]
        t0 = time.perf_counter()
        analysis = state.get("analysis", {})
        campaigns = analysis.get("campaigns", [])
        leaks = analysis.get("leaks", [])
        self.trace.log(thread_id, EVENT_NODE_START, "decide", input={"leaks": len(leaks)})

        if not leaks:
            proposal = NO_ACTION_PROPOSAL
        else:
            leak = leaks[0]
            proposal = self._llm_proposal(leak, campaigns, thread_id) or self._deterministic_proposal(
                leak, campaigns
            )
            proposal = self._validate_proposal(proposal, leak, campaigns)

        self.trace.log(
            thread_id, EVENT_NODE_END, "decide",
            output={"verdict": proposal["verdict"], "action": proposal["action"]},
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
        return {"proposal": proposal}

    def _human_approval(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = config["configurable"]["thread_id"]
        proposal = state.get("proposal", {})
        self.trace.log(thread_id, EVENT_NODE_START, "human_approval", input={"proposal": proposal})

        # Halts the graph here until the UI resumes it with Command(resume=...).
        decision = interrupt({"type": "approval_request", "proposal": proposal})
        decision = (decision or "").strip().lower()
        approved = decision in ("approve", "yes", "ok", "1", "true")

        self.trace.log(
            thread_id, EVENT_NODE_END, "human_approval",
            output={"decision": decision, "approved": approved},
        )
        if approved:
            return {"decision": "approve", "approved": True}
        return {"decision": "reject", "approved": False}

    def _execute(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = config["configurable"]["thread_id"]
        t0 = time.perf_counter()
        proposal = state.get("proposal", {})
        self.trace.log(thread_id, EVENT_NODE_START, "execute", input={"action": proposal.get("action")})

        if not state.get("approved"):
            self.trace.log(thread_id, EVENT_NODE_END, "execute", output={"status": "skipped (not approved)"})
            return {"result": {"status": "rejected", "message": "Human rejected — no tool executed."}}

        steps: list[dict[str, Any]] = []
        action = proposal.get("action")
        if action == "reallocate":
            steps.append(
                self._call_tool(
                    "reallocate_budget",
                    {
                        "campaign_id": proposal["campaign_id"],
                        "new_daily_budget": proposal["new_daily_budget"],
                    },
                    thread_id,
                )
            )
            recipient = proposal.get("transfer_to_campaign_id")
            old_budget = steps[0].get("old_daily_budget")
            new_budget = steps[0].get("new_daily_budget")
            if recipient and old_budget is not None and new_budget is not None:
                freed = old_budget - new_budget
                if freed > 0:
                    cur = next(
                        (c["daily_budget"] for c in self.platform.list_campaigns() if c["id"] == recipient),
                        None,
                    )
                    if cur is not None:
                        steps.append(
                            self._call_tool(
                                "reallocate_budget",
                                {"campaign_id": recipient, "new_daily_budget": round(cur + freed, 2)},
                                thread_id,
                            )
                        )
        elif action == "pause":
            steps.append(self._call_tool("pause_campaign", {"campaign_id": proposal["campaign_id"]}, thread_id))

        self.trace.log(
            thread_id, EVENT_NODE_END, "execute",
            output={"status": "executed", "steps": len(steps)},
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
        return {"result": {"status": "executed", "steps": steps}}

    def _record(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = config["configurable"]["thread_id"]
        decision = state.get("decision", "unknown")
        proposal = state.get("proposal", {})
        if decision == "reject":
            result = {"status": "rejected", "message": "Human rejected the proposal; no tool executed."}
        else:
            result = state.get("result", {})

        payload = {
            "thread_id": thread_id,
            "proposal": proposal,
            "decision": decision,
            "approved": state.get("approved", False),
            "result": result,
            "decided_by": "human (via Streamlit UI)",
        }
        row_id = self.brain.remember(DECISION_KIND, payload)
        self.trace.log(
            thread_id, EVENT_NODE_END, "record",
            output={"decision": decision, "brain_row_id": row_id, "status": result.get("status")},
        )
        return {"recorded": True, "result": result}

    # ------------------------------------------------------------------ graph
    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("analyze", self._analyze)
        graph.add_node("decide", self._decide)
        graph.add_node("human_approval", self._human_approval)
        graph.add_node("execute", self._execute)
        graph.add_node("record", self._record)

        graph.add_edge(START, "analyze")
        graph.add_edge("analyze", "decide")
        graph.add_conditional_edges(
            "decide",
            lambda s: "human_approval" if (s.get("proposal") or {}).get("verdict") == "propose" else "record",
            {"human_approval": "human_approval", "record": "record"},
        )
        graph.add_conditional_edges(
            "human_approval",
            lambda s: "execute" if s.get("approved") else "record",
            {"execute": "execute", "record": "record"},
        )
        graph.add_edge("execute", "record")
        graph.add_edge("record", END)
        return graph.compile(checkpointer=self.checkpointer)

    # ---------------------------------------------------------------- drivers
    def run(self, thread_id: str) -> dict[str, Any]:
        """Run until the approval interrupt (or completion). Returns state + next nodes."""
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        self._invoke_safe(self.graph, {"messages": [HumanMessage(content=INITIAL_PROMPT)]}, config)
        return self._snapshot(config)

    def resume(self, thread_id: str, decision: str) -> dict[str, Any]:
        """Resume a paused graph with the human's decision."""
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        self._invoke_safe(self.graph, Command(resume=decision), config)
        return self._snapshot(config)

    @staticmethod
    def _invoke_safe(graph, payload, config) -> None:
        try:
            graph.invoke(payload, config)
        except Exception as exc:
            # LangGraph may surface the interrupt as an exception in some versions;
            # the checkpoint still holds the state, so only re-raise real errors.
            if "interrupt" not in type(exc).__name__.lower():
                raise

    def _snapshot(self, config: RunnableConfig) -> dict[str, Any]:
        snap = self.graph.get_state(config)
        return {
            "values": dict(snap.values) if snap else {},
            "next": list(snap.next) if snap and snap.next else [],
        }
