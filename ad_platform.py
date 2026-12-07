"""Mock ad-platform connector — no real credentials, realistic numbers.

Seeded with six campaigns, including one clear *budget leak*: ``cam_retargeting``
whose daily spend is climbing (+132% over 7d) while ROAS has collapsed to 1.20
(well below the Brain's target ROAS of 3.0) and is still falling.

Exposes the four tools the agent can call, and logs every call so the UI can
show exactly what the agent touched.
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any

# The campaign engineered to trip the leak detector.
LEAK_CAMPAIGN_ID = "cam_retargeting"


class MockAdPlatform:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.call_log: list[dict[str, Any]] = []
        self.campaigns = self._seed_campaigns()
        self.metrics = self._seed_metrics()

    # ------------------------------------------------------------------ seed
    def _seed_campaigns(self) -> dict[str, dict[str, Any]]:
        return {
            "cam_brand": {
                "id": "cam_brand",
                "name": "Search — Brand",
                "objective": "conversions",
                "daily_budget": 400.0,
                "status": "active",
            },
            "cam_prospecting": {
                "id": "cam_prospecting",
                "name": "Search — Prospecting",
                "objective": "conversions",
                "daily_budget": 600.0,
                "status": "active",
            },
            "cam_retargeting": {
                "id": "cam_retargeting",
                "name": "Display — Retargeting",
                "objective": "conversions",
                "daily_budget": 500.0,
                "status": "active",
            },
            "cam_awareness": {
                "id": "cam_awareness",
                "name": "Social — Awareness",
                "objective": "awareness",
                "daily_budget": 250.0,
                "status": "active",
            },
            "cam_seasonal": {
                "id": "cam_seasonal",
                "name": "Social — Holiday Push",
                "objective": "conversions",
                "daily_budget": 300.0,
                "status": "paused",
            },
            "cam_test": {
                "id": "cam_test",
                "name": "Video — Creative Test",
                "objective": "awareness",
                "daily_budget": 150.0,
                "status": "active",
            },
        }

    def _seed_metrics(self) -> dict[str, dict[str, Any]]:
        # Snapshot metrics + 7-day trend. The leak is cam_retargeting:
        # spend up 132%, ROAS 1.20 (target 3.0) and falling.
        return {
            "cam_brand": {
                "campaign_id": "cam_brand",
                "spend_today": 390.0,
                "spend_7d_avg": 355.0,
                "spend_trend_pct": 9.9,
                "revenue": 2050.0,
                "conversions": 82,
                "clicks": 4100,
                "impressions": 62000,
                "roas": 5.26,
                "roas_trend_pct": 4.1,
                "ctr": 6.6,
                "cpc": 0.095,
            },
            "cam_prospecting": {
                "campaign_id": "cam_prospecting",
                "spend_today": 580.0,
                "spend_7d_avg": 570.0,
                "spend_trend_pct": 1.8,
                "revenue": 1750.0,
                "conversions": 47,
                "clicks": 5900,
                "impressions": 98000,
                "roas": 3.02,
                "roas_trend_pct": -2.4,
                "ctr": 6.0,
                "cpc": 0.098,
            },
            "cam_retargeting": {
                "campaign_id": "cam_retargeting",
                "spend_today": 488.0,
                "spend_7d_avg": 210.0,
                "spend_trend_pct": 132.4,
                "revenue": 585.0,
                "conversions": 19,
                "clicks": 2900,
                "impressions": 41000,
                "roas": 1.20,
                "roas_trend_pct": -58.0,
                "ctr": 7.1,
                "cpc": 0.168,
            },
            "cam_awareness": {
                "campaign_id": "cam_awareness",
                "spend_today": 240.0,
                "spend_7d_avg": 235.0,
                "spend_trend_pct": 2.1,
                "revenue": 0.0,
                "conversions": 0,
                "clicks": 1800,
                "impressions": 150000,
                "roas": 0.0,
                "roas_trend_pct": 0.0,
                "ctr": 1.2,
                "cpc": 0.133,
            },
            "cam_seasonal": {
                "campaign_id": "cam_seasonal",
                "spend_today": 0.0,
                "spend_7d_avg": 120.0,
                "spend_trend_pct": -100.0,
                "revenue": 0.0,
                "conversions": 0,
                "clicks": 0,
                "impressions": 0,
                "roas": 0.0,
                "roas_trend_pct": 0.0,
                "ctr": 0.0,
                "cpc": 0.0,
            },
            "cam_test": {
                "campaign_id": "cam_test",
                "spend_today": 140.0,
                "spend_7d_avg": 135.0,
                "spend_trend_pct": 3.7,
                "revenue": 0.0,
                "conversions": 0,
                "clicks": 2600,
                "impressions": 90000,
                "roas": 0.0,
                "roas_trend_pct": 0.0,
                "ctr": 2.9,
                "cpc": 0.054,
            },
        }

    # ------------------------------------------------------------------ log
    def _log(self, tool: str, args: dict[str, Any], result: Any) -> dict[str, Any]:
        entry = {
            "tool": tool,
            "args": args,
            "result": result,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self.call_log.append(entry)
        return entry

    # ---------------------------------------------------------------- tools
    def list_campaigns(self) -> list[dict[str, Any]]:
        """List every campaign with id, name, objective, budget and status."""
        result = [dict(c) for c in self.campaigns.values()]
        self._log("list_campaigns", {}, {"count": len(result)})
        return result

    def get_campaign_metrics(self, campaign_id: str) -> dict[str, Any]:
        """Return a campaign's current performance snapshot + 7-day trends."""
        m = self.metrics.get(campaign_id)
        if m is None:
            self._log(
                "get_campaign_metrics", {"campaign_id": campaign_id},
                {"error": "unknown campaign_id"},
            )
            return {"error": f"unknown campaign_id {campaign_id!r}"}
        result = dict(m)
        campaign = self.campaigns[campaign_id]
        result.update(
            {
                "name": campaign["name"],
                "daily_budget": campaign["daily_budget"],
                "status": campaign["status"],
            }
        )
        self._log("get_campaign_metrics", {"campaign_id": campaign_id}, result)
        return result

    def reallocate_budget(self, campaign_id: str, new_daily_budget: float) -> dict[str, Any]:
        """Set a campaign's daily budget (write — gated behind human approval)."""
        if campaign_id not in self.campaigns:
            self._log(
                "reallocate_budget",
                {"campaign_id": campaign_id, "new_daily_budget": new_daily_budget},
                {"error": "unknown campaign_id"},
            )
            return {"error": f"unknown campaign_id {campaign_id!r}"}
        old = self.campaigns[campaign_id]["daily_budget"]
        self.campaigns[campaign_id]["daily_budget"] = float(new_daily_budget)
        result = {
            "campaign_id": campaign_id,
            "old_daily_budget": old,
            "new_daily_budget": float(new_daily_budget),
            "status": "ok",
        }
        self._log(
            "reallocate_budget",
            {"campaign_id": campaign_id, "new_daily_budget": new_daily_budget},
            result,
        )
        return result

    def pause_campaign(self, campaign_id: str) -> dict[str, Any]:
        """Pause a campaign (write — gated behind human approval)."""
        if campaign_id not in self.campaigns:
            self._log("pause_campaign", {"campaign_id": campaign_id}, {"error": "unknown campaign_id"})
            return {"error": f"unknown campaign_id {campaign_id!r}"}
        self.campaigns[campaign_id]["status"] = "paused"
        result = {"campaign_id": campaign_id, "status": "paused"}
        self._log("pause_campaign", {"campaign_id": campaign_id}, result)
        return result

    # ---------------------------------------------------------------- utils
    def get_call_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.call_log)

    def reset(self) -> None:
        """Restore the seed data so the demo can be replayed from scratch."""
        with self._lock:
            self.campaigns = self._seed_campaigns()
            self.metrics = self._seed_metrics()
            self.call_log.clear()
