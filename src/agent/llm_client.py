"""Unified LLM client supporting Gemini, Groq, OpenAI, and deterministic local fallback."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import httpx

from src.config import Settings, get_settings
from src.schemas import SignalTicket


def _extract_json_block(raw_text: str) -> dict[str, Any]:
    """Parse JSON object from raw model output, stripping markdown fences if present."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    return json.loads(cleaned)


def _extract_dominant_tokens(tickets: list[SignalTicket]) -> dict[str, str]:
    """Extract versions, HTTP codes, channels, and top terms from cluster tickets."""
    versions = Counter(t.app_version for t in tickets if t.app_version and t.app_version != "unknown")
    channels = Counter(t.channel for t in tickets)
    combined = " ".join(t.text for t in tickets)
    http_codes = Counter(re.findall(r"\b(?:401|403|404|429|500|502|503|504)\b", combined))

    top_version = versions.most_common(1)[0][0] if versions else "recent release"
    top_channel = channels.most_common(1)[0][0] if channels else "support"
    top_code = f"HTTP {http_codes.most_common(1)[0][0]}" if http_codes else "intermittent failure"

    return {
        "version": top_version,
        "channel": top_channel,
        "error_signal": top_code,
    }


def _local_deterministic_analysis(
    cluster_label: str,
    keywords: list[str],
    tickets: list[SignalTicket],
    peak_multiplier: float,
    has_active_spike: bool,
) -> dict[str, Any]:
    """Generate structured, strictly ticket-grounded diagnosis without external LLM APIs."""
    signals = _extract_dominant_tokens(tickets)
    kw_str = ", ".join(keywords[:4]) if keywords else cluster_label.lower()
    top_tickets = tickets[:3]

    lower_blob = " ".join(t.text.lower() for t in tickets)
    if "upi" in lower_blob or "payment" in lower_blob or "checkout" in lower_blob:
        surface = "Payments & UPI Checkout Gateway"
        fix = (
            f"Roll back or hotfix payment webhook timeout handling in {signals['version']}, "
            "add idempotent callback retries, and alert on 5xx gateway latency."
        )
    elif "oauth" in lower_blob or "login" in lower_blob or "session" in lower_blob or "cookie" in lower_blob:
        surface = "Authentication & OAuth Session Service"
        fix = (
            f"Inspect /auth/callback cookie domain/SameSite flags introduced in {signals['version']} "
            "and fix refresh-token rotation race conditions."
        )
    elif "invoice" in lower_blob or "billing" in lower_blob or "tax" in lower_blob:
        surface = "Billing & Invoicing Portal"
        fix = "Audit invoice PDF webhook delivery queue and expose self-serve tax ID updates."
    elif "export" in lower_blob or "csv" in lower_blob or "excel" in lower_blob:
        surface = "Reporting & Async Export Pipeline"
        fix = "Move large CSV exports to async background jobs and standardize timezone formatting."
    elif "sso" in lower_blob or "permission" in lower_blob or "role" in lower_blob:
        surface = "Workspace RBAC & SSO Onboarding"
        fix = "Update SAML group-sync documentation and add role-filter controls in workspace settings."
    else:
        surface = "Core Product & Mobile UX"
        fix = f"Triage recurring issues around ({kw_str}) affecting {signals['channel']} users."

    spike_note = (
        f"Volume surged {peak_multiplier:.1f}x above historical baseline, heavily concentrated on {signals['version']}."
        if has_active_spike
        else f"Steady-state signal volume observed primarily via {signals['channel']}."
    )

    root_cause_summary = (
        f"Cluster '{cluster_label}' ({len(tickets)} signals) centers on {kw_str} "
        f"with {signals['error_signal']} reports. {spike_note}"
    )

    citations = [
        {"ticket_id": t.ticket_id, "excerpt": t.text[:180]}
        for t in top_tickets
    ]

    return {
        "root_cause_summary": root_cause_summary,
        "affected_surface": surface,
        "recommended_fix": fix,
        "citations": citations,
    }


class UnifiedLLMClient:
    """Calls Gemini, Groq, or OpenAI REST APIs, with clean fallback to deterministic local mode."""

    def __init__(self, settings: Settings | None = None, timeout_sec: float = 20.0) -> None:
        self.settings = settings or get_settings()
        self.timeout_sec = timeout_sec

    def resolve_provider(self, override: str | None = None) -> str:
        """Select active provider based on override, configured setting, and available keys."""
        candidate = (override or self.settings.llm_provider or "local").lower()
        if candidate == "gemini" and self.settings.gemini_api_key:
            return "gemini"
        if candidate == "groq" and self.settings.groq_api_key:
            return "groq"
        if candidate == "openai" and self.settings.openai_api_key:
            return "openai"
        return "local"

    def analyze_cluster(
        self,
        cluster_label: str,
        keywords: list[str],
        tickets: list[SignalTicket],
        peak_multiplier: float,
        has_active_spike: bool,
        provider_override: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Analyze a cluster and return (structured_payload, provider_used)."""
        provider = self.resolve_provider(provider_override)
        if provider == "local":
            payload = _local_deterministic_analysis(
                cluster_label, keywords, tickets, peak_multiplier, has_active_spike
            )
            return payload, "local-deterministic"

        prompt = self._build_prompt(cluster_label, keywords, tickets, peak_multiplier, has_active_spike)
        try:
            if provider == "gemini":
                return self._call_gemini(prompt), f"gemini:{self.settings.gemini_model}"
            if provider == "groq":
                return self._call_openai_compatible(
                    url="https://api.groq.com/openai/v1/chat/completions",
                    api_key=self.settings.groq_api_key,
                    model=self.settings.groq_model,
                    prompt=prompt,
                ), f"groq:{self.settings.groq_model}"
            if provider == "openai":
                return self._call_openai_compatible(
                    url="https://api.openai.com/v1/chat/completions",
                    api_key=self.settings.openai_api_key,
                    model=self.settings.openai_model,
                    prompt=prompt,
                ), f"openai:{self.settings.openai_model}"
        except Exception:
            # Graceful fallback ensures pipeline reliability even on transient API errors
            payload = _local_deterministic_analysis(
                cluster_label, keywords, tickets, peak_multiplier, has_active_spike
            )
            return payload, f"local-fallback(from:{provider})"

        payload = _local_deterministic_analysis(
            cluster_label, keywords, tickets, peak_multiplier, has_active_spike
        )
        return payload, "local-deterministic"

    @staticmethod
    def _build_prompt(
        cluster_label: str,
        keywords: list[str],
        tickets: list[SignalTicket],
        peak_multiplier: float,
        has_active_spike: bool,
    ) -> str:
        evidence_lines = "\n".join(
            f"- [{t.ticket_id}] (tier={t.user_tier}, version={t.app_version}, channel={t.channel}): {t.text}"
            for t in tickets[:12]
        )
        return (
            "You are a Staff Incident & Data Intelligence Engineer.\n"
            "Analyze ONLY the provided tickets. Do NOT invent ticket IDs or symptoms.\n"
            "Return strict JSON with keys:\n"
            '  "root_cause_summary" (2-3 sentences),\n'
            '  "affected_surface" (short component/service name),\n'
            '  "recommended_fix" (concrete engineering action),\n'
            '  "citations" (array of 2-3 objects: {"ticket_id": "...", "excerpt": "..."} using exact IDs below).\n\n'
            f"Cluster Label: {cluster_label}\n"
            f"Top Keywords: {', '.join(keywords)}\n"
            f"Active Spike: {has_active_spike} (Peak multiplier: {peak_multiplier:.2f}x)\n"
            f"Sample Tickets:\n{evidence_lines}\n"
        )

    def _call_gemini(self, prompt: str) -> dict[str, Any]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent?key={self.settings.gemini_api_key}"
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        return _extract_json_block(raw_text)

    def _call_openai_compatible(
        self, url: str, api_key: str, model: str, prompt: str
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {api_key}"}
        body = {
            "model": model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
        raw_text = data["choices"][0]["message"]["content"]
        return _extract_json_block(raw_text)
