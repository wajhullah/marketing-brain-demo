# 🧠 Marketing Brain — Ad-Ops Agent Demo

A small, runnable demo of a shared *Marketing Brain* (structured memory every
agent and the UI can read from and write to) plus a **semi-autonomous ad-ops
agent** that detects a budget leak, *proposes* a fix to a human, *waits* for
approval, and only then *executes* the change and writes the decision back to
shared memory.

No real ad-platform credentials, no cloud services. Everything runs locally:
LangGraph (orchestration), Streamlit (UI), SQLite (memory + trace log).

---

## 🎥 Demo (45 seconds)

<video src="demo-loop.mp4" controls width="720"></video>

The full loop: detect a budget leak → propose a reallocation → pause for human
approval → execute → write the decision back to the Brain. If the inline player
doesn't load, [open the video directly](demo-loop.mp4).

## Run guide

Requires **Python 3.11+**.

```bash
cd marketing-brain-demo

# 1. create + activate a virtualenv
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install
pip install -r requirements.txt

# 3. (optional, for LLM reasoning) configure the model
cp .env.example .env               # Windows: copy .env.example .env
#    edit .env -> OPENAI_API_KEY=sk-...

# 4. run
streamlit run app.py
```

Open the printed localhost URL. **On load the agent runs automatically**: it
detects the seeded budget leak and pauses with a proposal on screen. Click
**✅ Approve** to let it reallocate the budget, or **❌ Reject** to record a
rejection without executing anything. The trace log tab shows the full run.

> **No API key?** The demo still works — it falls back to a fully deterministic
> analysis path so the flow, guardrail, and trace are all exercisable offline.
> With `OPENAI_API_KEY` set, the LLM (`gpt-4o-mini` by default) writes the
> analysis and the proposal and is handed the *read* tools for real
> function-calling. Set `OPENAI_BASE_URL` to point at any OpenAI-compatible
> server (local/RunPod vLLM, Ollama, …) and `OPENAI_MODEL` to its model name.

### LLM mode

To have the LLM do real function-calling (read tools) and produce the structured
proposal, create `.env` with:

```ini
OPENAI_API_KEY=***
OPENAI_MODEL=deepseek-flash
OPENAI_BASE_URL=https://api.deepseek.com/v1
```

`OPENAI_BASE_URL` / `OPENAI_MODEL` are arbitrary — any OpenAI-compatible endpoint
works (OpenAI, DeepSeek, a local/RunPod vLLM, Ollama, …). This is **verified
against DeepSeek `deepseek-flash`**: the agent calls the read tools itself and
the proposal comes back as a parsed `Proposal` object — see `python llm_test.py`.
Without a key the demo falls back to the deterministic path automatically.

---

## Architecture

```
                 ┌─────────────────────────────────────────────────────┐
                 │                Streamlit UI  (app.py)               │
                 │  memory view · campaign table · proposal + approve/ │
                 │  reject · scrolling trace log                       │
                 └──────┬───────────────────────┬──────────────────────┘
                        │ resume(checkpoint)    │ read-only
                        │ approve / reject      │ (brain.recall)
        ┌───────────────▼───────────────┐   ┌───▼────────────────────┐
        │      LangGraph agent          │   │   Marketing Brain       │
        │         (agent.py)            │   │   (brain.py, SQLite)    │
        │                               │   │   context · decisions   │
        │  analyze ──► decide ──►       │   └───▲────────────────────┘
        │  (read tools)     │           │       │ remember()
        │                   ▼           │       │
        │          human_approval       │       │
        │            (interrupt)        │       │
        │           ┌────┴─────┐        │       │
        │        approve     reject     │       │
        │           │          │        │       │
        │           ▼          │        │   ┌───┴────────────────────┐
        │        execute ──────┼────────┼──►│   TraceStore           │
        │       (write tools)  │        │   │   (trace.py, SQLite)    │
        │           │          │        │   │   nodes·tools·tokens·   │
        │           ▼          ▼        │   │   latency               │
        │        record ◄────────────────┼──►│                        │
        └───────────┬──────────────────┘   └──────────────────────────┘
                    │  list_campaigns · get_campaign_metrics
                    │  reallocate_budget · pause_campaign
                    ▼
             MockAdPlatform (ad_platform.py)
             ~6 seeded campaigns, incl. one budget leak

             OpenAI-compatible LLM (gpt-4o-mini default;
             OPENAI_BASE_URL → local/RunPod vLLM)
```

**Flow:** `analyze` recalls Brain context and inspects campaigns (read-only
tools) → `decide` produces a proposal or a "no action" verdict → `human_approval`
pauses the graph via a LangGraph `interrupt` → on **approve**, `execute` invokes
the *write* tools and `record` writes the outcome to the Brain; on **reject**,
`execute` is skipped and the rejection is recorded.

---

## Components

| File | What it is |
|---|---|
| `brain.py` | `MemoryStore` — SQLite-backed shared memory. `remember(kind, payload)` / `recall(kind)`. Structured and queryable; no embeddings in v1. |
| `ad_platform.py` | `MockAdPlatform` — 6 seeded campaigns, one clear budget leak; the four tools (`list_campaigns`, `get_campaign_metrics`, `reallocate_budget`, `pause_campaign`), each logging every call. |
| `agent.py` | LangGraph graph: `analyze → decide → human_approval → execute → record`, with a checkpointer and the `interrupt`-based approval gate. |
| `app.py` | Streamlit UI: memory view, campaign table (leak highlighted), proposal + Approve/Reject, scrolling trace log. |
| `trace.py` | `TraceStore` — SQLite trace of node I/O, tool calls, token counts, and latency (the evaluation/tracing requirement, no LangSmith). |
| `smoke_test.py` | Offline end-to-end check of the approve **and** reject paths (no API key needed). |

---

## How this maps to a forward-deployed AI full-stack engineer role

**Built as a portfolio demo for a forward-deployed AI full-stack engineer role.**

| Role requirement | Where it lives | How it's shown |
|---|---|---|
| **Agent systems — tool use** | `ad_platform.py` tools wrapped as LangChain tools in `agent.py` | Read tools are bound to the LLM for real function-calling during `analyze`; write tools are invoked by `execute`. Every call is logged. |
| **Agent systems — context & memory** | `brain.py` `MemoryStore` | `analyze` recalls business context (brand, goals, target ROAS) from the Brain; `record` writes the decision back so memory persists across runs. |
| **Agent systems — state** | `agent.py` `AgentState` + LangGraph checkpointer | The graph state carries `analysis → proposal → decision → result`; the checkpointer is what lets the UI resume the exact paused graph. |
| **Guardrails + human-in-the-loop** | `human_approval` node (`interrupt`) + gated `execute` | The graph halts before any write; write tools are unreachable until a human approves. Reject ⇒ nothing executes. |
| **Evaluation / tracing** | `trace.py` | Every node's inputs/outputs, each tool call, token counts, and per-step latency land in a SQLite table shown in the UI — no LangSmith required. |
| **Integrations** | `ChatOpenAI` (OpenAI-compatible) + `MockAdPlatform` | Swaps between OpenAI and any OpenAI-compatible endpoint via `OPENAI_BASE_URL`/`OPENAI_MODEL`; the platform boundary is a clean seam for a real ad API later. |

**One agent, one approval flow** — deliberately kept small (a demo, not a
framework). The natural production extensions (persistent `SqliteSaver`, more
agents, vector recall) are out of scope for v1.

---

## Verification

```bash
python smoke_test.py        # offline; exercises approve + reject + trace
python llm_test.py          # LLM path vs DeepSeek (needs .env with a key)
```

## Recording a demo video

See [RECORDING.md](RECORDING.md) for a step-by-step checklist to capture a clean
~45–55s LLM-mode screen recording of the full product loop.
