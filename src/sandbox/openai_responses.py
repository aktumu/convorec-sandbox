"""OpenAI Responses helpers and per-conversation usage accounting."""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI


OPENAI_MAX_RETRIES = 7

# USD per million short-context tokens, verified against the official OpenAI
# pricing page on 2026-08-30 (GPT-5.6 Luna) and 2026-09-22 (GPT-6 Luna).
# Costs are estimates, while token counts and the
# service tier come from each API response.
MODEL_PRICES = {
    "gpt-6-luna": {
        "standard": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
        "flex": {"input": 0.05, "cached_input": 0.005, "output": 0.25},
    },
    "gpt-5.6-luna": {
        "standard": {"input": 0.20, "cached_input": 0.02, "output": 1.20},
        "flex": {"input": 0.10, "cached_input": 0.01, "output": 0.60},
    },
}
LONG_CONTEXT_THRESHOLD = 272_000


class _EvaluationOpenAI(OpenAI):
    """Use uncapped fourfold backoff for SDK-retryable requests."""

    def _calculate_retry_timeout(
        self,
        remaining_retries: int,
        options: Any,
        response_headers: Any = None,
    ) -> float:
        retry_after = self._parse_retry_after_header(response_headers)
        if retry_after is not None and retry_after > 0:
            return retry_after
        retry_number = options.get_max_retries(self.max_retries) - remaining_retries
        return 0.5 * (4 ** retry_number) * (1 - 0.25 * random.random())


def make_client() -> OpenAI:
    return _EvaluationOpenAI(max_retries=OPENAI_MAX_RETRIES)


def _price_for_model(model: str, service_tier: str) -> dict[str, float] | None:
    tiers = next(
        (rates for prefix, rates in MODEL_PRICES.items() if model.startswith(prefix)),
        None,
    )
    if tiers is None:
        return None
    return tiers["flex" if service_tier == "flex" else "standard"]


def summarize_calls(calls: list[dict[str, Any]], *, cost_digits: int = 8) -> dict[str, Any]:
    """Total usage and cost, retaining unknown cost when any call is unpriced."""
    known_costs = [
        float(call["estimated_cost_usd"])
        for call in calls
        if isinstance(call.get("estimated_cost_usd"), (int, float))
    ]
    unpriced_requests = len(calls) - len(known_costs)
    return {
        "requests": len(calls),
        "input_tokens": sum(int(call.get("input_tokens") or 0) for call in calls),
        "cached_input_tokens": sum(int(call.get("cached_input_tokens") or 0) for call in calls),
        "output_tokens": sum(int(call.get("output_tokens") or 0) for call in calls),
        "latency_s": round(sum(float(call.get("latency_s") or 0) for call in calls), 3),
        "estimated_cost_usd": (
            round(sum(known_costs), cost_digits) if not unpriced_requests else None
        ),
        "unpriced_requests": unpriced_requests,
    }


@dataclass
class UsageTracker:
    calls: list[dict[str, Any]] = field(default_factory=list)

    def record(self, response: Any, *, kind: str, latency_s: float) -> None:
        usage = getattr(response, "usage", None)
        model = str(getattr(response, "model", "") or "")
        service_tier = str(getattr(response, "service_tier", "") or "standard")
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        details = getattr(usage, "input_tokens_details", None)
        cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)
        rates = _price_for_model(model, service_tier)
        estimated_cost = None
        if rates is not None:
            input_multiplier = 2 if input_tokens > LONG_CONTEXT_THRESHOLD else 1
            output_multiplier = 1.5 if input_tokens > LONG_CONTEXT_THRESHOLD else 1
            estimated_cost = (
                max(0, input_tokens - cached_tokens)
                * rates["input"]
                * input_multiplier
                + cached_tokens * rates["cached_input"] * input_multiplier
                + output_tokens * rates["output"] * output_multiplier
            ) / 1_000_000
        self.calls.append(
            {
                "kind": kind,
                "model": model,
                "service_tier": service_tier,
                "response_id": getattr(response, "id", None),
                "input_tokens": input_tokens,
                "cached_input_tokens": cached_tokens,
                "output_tokens": output_tokens,
                "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                "latency_s": round(latency_s, 3),
                "estimated_cost_usd": (
                    round(estimated_cost, 8) if estimated_cost is not None else None
                ),
            }
        )

    def summary(self) -> dict[str, Any]:
        return {
            **summarize_calls(self.calls),
            "pricing_usd_per_million_tokens": MODEL_PRICES,
            "calls": list(self.calls),
        }


def create_response(
    client: OpenAI,
    tracker: UsageTracker,
    *,
    kind: str,
    **kwargs: Any,
) -> Any:
    tier_override = os.environ.get("OPENAI_SERVICE_TIER", "").strip()
    if tier_override:
        if tier_override not in {"auto", "default", "flex"}:
            raise ValueError("OPENAI_SERVICE_TIER must be auto, default, or flex")
        kwargs["service_tier"] = tier_override
    else:
        kwargs.setdefault("service_tier", "default")
    started = time.perf_counter()
    response = client.responses.create(**kwargs)
    tracker.record(response, kind=kind, latency_s=time.perf_counter() - started)
    return response
