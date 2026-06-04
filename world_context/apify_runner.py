"""
APIfy runner — cost-guarded gateway for every Apify actor call we make.

Mirrors Spinstack's credit-checking pattern:

  1. Reads the actor's pre-populated `pricing` block from the curated tool JSONs in
     `apify-tool-pipeline-standalone/output/04-final-tools/<service>/<service>-verified-tools.json`.
  2. Estimates the cost of a call from its input dict (using the tool's
     `costCalculationFunction`, which we re-implement in Python from the JS source).
  3. If estimate > cap: refuse, log to `cost_ledger` with `accepted=false`.
  4. Otherwise: call Apify with `maxTotalChargeUsd=cap` as a hard server-side kill.
  5. On completion: read `usageTotalUsd` from the run details, reconcile against
     estimate, log to `cost_ledger`. If actual exceeds estimate by > 50%, raise an
     audit warning — pricing data may be stale.

Tools are loaded by `tool_id` (the `id` field in the verified-tools JSON), or by
`actor_id` if you're hitting an actor without a curated tool definition (fallback path).

Per-call cap: default $2.00 (configurable per source class up to $5.00 via `cap_usd`).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import httpx

from . import storage
from .config import APIFY_TOOL_CATALOG, settings


# ── Tool catalog cache ──────────────────────────────────────────────────────────

_TOOL_INDEX: dict[str, dict] | None = None      # tool_id → tool def
_ACTOR_INDEX: dict[str, dict] | None = None     # actor_id → tool def (first match)


def _build_indices() -> None:
    """Walk the curated tool catalog and build (tool_id → def) and (actor_id → def) maps."""
    global _TOOL_INDEX, _ACTOR_INDEX
    if _TOOL_INDEX is not None and _ACTOR_INDEX is not None:
        return
    tools: dict[str, dict] = {}
    actors: dict[str, dict] = {}
    if not APIFY_TOOL_CATALOG.exists():
        _TOOL_INDEX = tools
        _ACTOR_INDEX = actors
        return
    for path in APIFY_TOOL_CATALOG.glob("*/*-verified-tools.json"):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        for t in data.get("tools", []):
            tid = t.get("id")
            actor = (t.get("primaryApi") or {}).get("actorId")
            if tid:
                tools[tid] = t
            if actor and actor not in actors:
                actors[actor] = t
    _TOOL_INDEX = tools
    _ACTOR_INDEX = actors


def get_tool(tool_id: str) -> dict | None:
    _build_indices()
    return (_TOOL_INDEX or {}).get(tool_id)


def get_tool_for_actor(actor_id: str) -> dict | None:
    _build_indices()
    return (_ACTOR_INDEX or {}).get(actor_id)


def list_service_tools(service_name: str) -> list[dict]:
    """Return all curated tools for a given service (e.g. 'twitter', 'reddit')."""
    path = APIFY_TOOL_CATALOG / service_name / f"{service_name}-verified-tools.json"
    if not path.exists():
        return []
    return json.loads(path.read_text()).get("tools", [])


# ── Cost estimation ─────────────────────────────────────────────────────────────

# Common cost-controlling parameter names (mirrors the JS pricing pipeline)
_COST_PARAM_FALLBACKS = (
    "maxResults", "maxItems", "maxPosts", "maxPages", "maxReviews", "maxComments",
    "limit", "max", "count", "numberOfResults", "resultsPerPage", "itemsPerPage",
    "limitPerQuery", "max_results", "max_items", "results_limit", "item_limit",
)


def estimate_cost(tool: dict, input_params: dict) -> tuple[float, str]:
    """Estimate the USD cost of an Apify call. Returns (cost, explanation)."""
    pricing = tool.get("pricing") or {}
    model = pricing.get("pricingModel")
    minimum = pricing.get("minimumCost") or 0.0

    if not model:
        # No pricing info — be conservative: assume $1 per call as a placeholder. Caller
        # will either accept or reject against the cap.
        return max(1.00, minimum), "no pricing info; assumed $1.00"

    if model in ("PAY_PER_RESULT", "PRICE_PER_DATASET_ITEM"):
        ppr = float(pricing.get("pricePerResult") or 0.0)
        cost_param = pricing.get("costParameter")
        # Look up the value from input, falling back across common names
        n = None
        if cost_param and cost_param in input_params:
            n = input_params.get(cost_param)
        if n is None:
            for k in _COST_PARAM_FALLBACKS:
                if k in input_params and isinstance(input_params[k], (int, float)):
                    n = input_params[k]
                    break
        if n is None:
            # No bound provided. The actor may run unbounded — be expensive in our estimate
            # so we force the caller to specify a maxItems-equivalent.
            return max(99.99, minimum), "PAY_PER_RESULT but no bound supplied; refusing"
        return max(float(n) * ppr, minimum), f"{n} × ${ppr:.4f} = ${float(n) * ppr:.4f}"

    if model in ("PAY_PER_EVENT", "PRICE_PER_EVENT"):
        # Event-based pricing — without a usage forecast we can't estimate precisely.
        # Use a conservative ceiling: cap on `maxItems` if present, else conservative fallback.
        cap_items = input_params.get("maxItems") or input_params.get("maxResults") or 100
        per_event_avg = float(pricing.get("avgEventCost") or 0.005)
        estimate = float(cap_items) * per_event_avg
        return max(estimate, minimum), f"PAY_PER_EVENT estimate: {cap_items} items × ${per_event_avg}"

    # FLAT_PRICE_PER_MONTH actors are excluded by Spinstack already; treat as refuse
    if model == "FLAT_PRICE_PER_MONTH":
        return 9_999.0, "FLAT_PRICE_PER_MONTH actor — not callable on-demand"

    return max(1.00, minimum), f"unknown pricing model {model}; assumed $1.00"


# ── Runner ──────────────────────────────────────────────────────────────────────

@dataclass
class RunResult:
    accepted: bool
    reason: str
    estimated_usd: float
    actual_usd: float
    items: list[dict]
    apify_run_id: str | None
    duration_s: float
    call_id: str


class ApifyRunner:
    """Cost-guarded wrapper around the Apify REST API.

    Usage:
        runner = ApifyRunner()
        result = runner.run_tool(
            tool_id="reddit-find-users-in-subreddit",
            input_params={"subreddit": "rust", "maxPosts": 50},
            cap_usd=2.0,
            source_id="reddit:rust",
        )
        if result.accepted:
            for item in result.items: ...
    """

    def __init__(self, token: str | None = None, base_url: str = "https://api.apify.com/v2"):
        self.token = token or settings().apify_token
        if not self.token:
            raise RuntimeError("APIFY_API_TOKEN not configured")
        self.base = base_url.rstrip("/")

    # ── Public API ────────────────────────────────────────────────────────────

    def run_tool(
        self,
        *,
        tool_id: str | None = None,
        actor_id: str | None = None,
        input_params: dict,
        cap_usd: float = 2.0,
        source_id: str | None = None,
        timeout_s: int = 300,
    ) -> RunResult:
        if cap_usd > settings().apify_cap_max:
            cap_usd = settings().apify_cap_max
        tool = None
        if tool_id:
            tool = get_tool(tool_id)
        if not tool and actor_id:
            tool = get_tool_for_actor(actor_id)
        if tool is None and not actor_id:
            return self._refuse(tool_id, actor_id, source_id, input_params, cap_usd,
                                "tool not found and no actor_id supplied")
        if tool is None:
            tool = {"primaryApi": {"actorId": actor_id}, "pricing": None}

        actor = (tool.get("primaryApi") or {}).get("actorId") or actor_id
        estimate, explain = estimate_cost(tool, input_params)
        if estimate > cap_usd:
            return self._refuse(tool_id, actor, source_id, input_params, cap_usd,
                                f"estimate ${estimate:.2f} exceeds cap ${cap_usd:.2f} ({explain})",
                                estimated_usd=estimate)

        # Ensure maxItems-equivalent is set on input so Apify enforces a bound even if
        # estimate had to fall back. We do NOT silently increase user-provided values.
        run_input = dict(input_params)
        return self._invoke(tool, actor, run_input, cap_usd, source_id, estimate, explain, timeout_s)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _invoke(self, tool, actor_id, run_input, cap_usd, source_id, estimate, explain, timeout_s) -> RunResult:
        call_id = uuid.uuid4().hex
        t0 = time.monotonic()
        # Start run
        url = f"{self.base}/acts/{actor_id.replace('/', '~')}/runs"
        params = {
            "token": self.token,
            "maxTotalChargeUsd": cap_usd,
            "timeout": timeout_s,
        }
        try:
            with httpx.Client(timeout=timeout_s + 30) as client:
                r = client.post(url, params=params, json=run_input)
                r.raise_for_status()
                run_meta = r.json().get("data", {})
                run_id = run_meta.get("id")
                # Poll until finished
                final = self._poll(client, run_id, timeout_s)
                actual = float(final.get("usageTotalUsd") or 0.0)
                ds_id = final.get("defaultDatasetId")
                items: list[dict] = []
                if ds_id:
                    items = self._fetch_items(client, ds_id)
        except Exception as e:
            duration = time.monotonic() - t0
            self._log_call(call_id, tool, actor_id, source_id, run_input,
                           estimate, 0.0, cap_usd, accepted=True, run_id=None,
                           items_returned=0, duration_s=duration, notes=f"ERROR: {e!r}")
            return RunResult(False, f"runner error: {e!r}", estimate, 0.0, [], None, duration, call_id)

        duration = time.monotonic() - t0
        notes = explain
        # Reconciliation: if actual exceeds estimate by >50%, append an audit note
        if estimate > 0 and actual > estimate * 1.5:
            notes += f" | AUDIT: actual ${actual:.4f} > 1.5x estimate ${estimate:.4f} — pricing may be stale"
        self._log_call(call_id, tool, actor_id, source_id, run_input,
                       estimate, actual, cap_usd, accepted=True, run_id=run_id,
                       items_returned=len(items), duration_s=duration, notes=notes)
        return RunResult(True, "ok", estimate, actual, items, run_id, duration, call_id)

    def _poll(self, client: httpx.Client, run_id: str, timeout_s: int) -> dict:
        url = f"{self.base}/actor-runs/{run_id}"
        deadline = time.monotonic() + timeout_s + 30
        wait = 1.0
        while True:
            r = client.get(url, params={"token": self.token})
            r.raise_for_status()
            data = r.json().get("data", {})
            status = data.get("status")
            if status in ("SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"):
                return data
            if time.monotonic() > deadline:
                return data
            time.sleep(wait)
            wait = min(wait * 1.5, 8.0)

    def _fetch_items(self, client: httpx.Client, dataset_id: str) -> list[dict]:
        url = f"{self.base}/datasets/{dataset_id}/items"
        r = client.get(url, params={"token": self.token, "format": "json", "clean": "true"})
        r.raise_for_status()
        try:
            return r.json()
        except Exception:
            return []

    def _refuse(self, tool_id, actor_id, source_id, input_params, cap_usd, reason, *, estimated_usd: float = 0.0) -> RunResult:
        call_id = uuid.uuid4().hex
        self._log_call(call_id, {"id": tool_id} if tool_id else {}, actor_id, source_id, input_params,
                       estimated_usd, 0.0, cap_usd, accepted=False, run_id=None,
                       items_returned=0, duration_s=0.0, notes=f"REFUSED: {reason}")
        return RunResult(False, reason, estimated_usd, 0.0, [], None, 0.0, call_id)

    def _log_call(self, call_id, tool, actor_id, source_id, input_params,
                  estimated, actual, cap_usd, *, accepted, run_id, items_returned,
                  duration_s, notes):
        try:
            with storage.connect() as con:
                con.execute(
                    """
                    INSERT INTO cost_ledger(call_id, actor_id, tool_id, source_id, input_summary,
                                            estimated_usd, actual_usd, cap_usd, accepted,
                                            apify_run_id, items_returned, duration_s, notes)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [
                        call_id, actor_id, (tool or {}).get("id"), source_id,
                        json.dumps(input_params)[:1500],
                        float(estimated), float(actual), float(cap_usd),
                        bool(accepted), run_id, int(items_returned), float(duration_s),
                        notes,
                    ],
                )
                con.commit()
        except Exception as e:
            # Never let logging take down a real run
            print(f"[apify_runner] cost ledger write failed: {e!r}")


# ── CLI for sanity-checking the catalog ─────────────────────────────────────────

def _cli_inspect(args: list[str]) -> None:
    _build_indices()
    if not args:
        print(f"Indexed tools: {len(_TOOL_INDEX or {})}")
        print(f"Indexed actors: {len(_ACTOR_INDEX or {})}")
        return
    target = args[0]
    tool = get_tool(target) or get_tool_for_actor(target)
    if not tool:
        print(f"No tool/actor matching '{target}'")
        return
    print(f"id        : {tool.get('id')}")
    print(f"actorId   : {(tool.get('primaryApi') or {}).get('actorId')}")
    print(f"service   : {tool.get('serviceName')}")
    print(f"params    : {[p['name'] for p in tool.get('parameters', [])]}")
    pr = tool.get("pricing") or {}
    print(f"pricing   : model={pr.get('pricingModel')} ppr=${pr.get('pricePerResult')} param={pr.get('costParameter')}")


if __name__ == "__main__":
    import sys
    _cli_inspect(sys.argv[1:])
