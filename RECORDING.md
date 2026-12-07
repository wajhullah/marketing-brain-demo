# Recording a demo video (LLM mode)

A human checklist for capturing a clean ~45–55s screen recording of the full
product loop: leak detected → proposal → Approve → budget moves → memory updates
→ trace.

## Before you record

1. Configure LLM mode in `.env` (the sidebar must read "Mode: LLM · Model:
   deepseek-flash", not "Deterministic"):

   ```ini
   OPENAI_API_KEY=***
   OPENAI_MODEL=deepseek-flash
   OPENAI_BASE_URL=https://api.deepseek.com/v1
   ```

2. `streamlit run app.py`, open the app in a fresh browser window (~1400×900),
   and let it fully load until "⚠️ Budget leak detected" appears. **Pre-warm the
   app before starting the recorder** so the LLM call doesn't stall on camera.

3. Start a screen recorder capturing just the browser window (OBS, QuickTime,
   Windows Game Bar, Loom, …) at 1080p/30fps.

## The click sequence (~45–55s)

1. Start recording.
2. Hold on the **Proposal & Decision** tab ~3s so the leak card + proposal are
   readable.
3. Click **✅ Approve**.
4. Wait ~2–3s for "✅ Approved — the agent executed the change…".
5. Click **Campaigns** — show the reallocated budgets (leak campaign cut, freed
   budget moved to the top-ROAS campaign).
6. Click **Marketing Brain** — show the decision written to memory.
7. Click **Trace Log** — scroll once so node/tool/LLM events are visible.
8. Click back to **Proposal & Decision** — the decision log now shows the
   approval.
9. Stop recording.

## Post-processing

- Trim blank lead-in and dead air at the start/end.
- Target **45–55s**. Export MP4 (H.264) — plays inline on GitHub/Telegram.

## Re-recording from a clean state

Click **♻ Reset mock ad data** in the sidebar (or delete `data/` and restart the
server) so the leak is seeded fresh before each take.
