"""
Shared Gemini API Quota Tracker & Smart Cooldown Manager.
- Tracks per-model token consumption (prompt/candidates/total) from response.usage_metadata
- Parses 429 RESOURCE_EXHAUSTED error details: retryDelay, quotaId, quotaDimensions.model
- Links shared quota buckets (e.g., gemini-3.5-flash & gemini-3.6-flash) to avoid wasted retries
- Maintains sticky working model and fail-fast behavior when all models are cooling down
"""

import logging
import re
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger("GeminiQuota")

# Known shared quota bucket aliases observed on Gemini Free Tier
KNOWN_QUOTA_BUCKETS: Dict[str, str] = {
    "gemini-3.5-flash": "gemini-3.6-flash",
    "gemini-3.6-flash": "gemini-3.6-flash",
    "gemini-3.7-flash": "gemini-3.8-flash",
    "gemini-3.8-flash": "gemini-3.8-flash",
}

DEFAULT_VISION_MODELS = (
    "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.6-flash,gemma-4-26b-a4b-it"
)

DEFAULT_AUDIO_MODELS = (
    "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-4-hydrogen"
)


def parse_retry_delay_seconds(err_str: str) -> Optional[float]:
    """Extract retry delay in seconds from Gemini 429 error text."""
    # Match "'retryDelay': '56617s'" or '"retryDelay": "15.5s"'
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", err_str)
    if m:
        return float(m.group(1))

    # Match "Please retry in 15h43m43.99s" / "Please retry in 42.5s" / "retry in 1m20s"
    m2 = re.search(
        r"retry\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s",
        err_str,
        flags=re.IGNORECASE,
    )
    if m2:
        hours = float(m2.group(1) or 0)
        mins = float(m2.group(2) or 0)
        secs = float(m2.group(3) or 0)
        return hours * 3600.0 + mins * 60.0 + secs

    return None


def parse_quota_bucket_model(err_str: str, requested_model: str) -> str:
    """Extract quotaDimensions.model from Gemini 429 error text if present."""
    m = re.search(r"['\"]model['\"]\s*:\s*['\"]([a-zA-Z0-9._-]+)['\"]", err_str)
    if m:
        return m.group(1)
    return KNOWN_QUOTA_BUCKETS.get(requested_model, requested_model)


def is_daily_quota_error(err_str: str) -> bool:
    low = err_str.lower()
    return (
        "perday" in low
        or "requestsperday" in low
        or "requests per day" in low
        or "daily" in low
    )


class GeminiQuotaManager:
    """Thread-safe shared quota/cooldown manager for Vision and Audio Gemini clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bucket_aliases: Dict[str, str] = dict(KNOWN_QUOTA_BUCKETS)
        # bucket_name -> (cooldown_until_monotonic, reason, is_hard_limit)
        self._cooldowns: Dict[str, Tuple[float, str, bool]] = {}
        # scope ("vision" | "audio") -> last successful model
        self._sticky_model: Dict[str, str] = {}
        # model_name -> usage counters
        self._usage: Dict[str, Dict[str, Any]] = {}
        # model_name -> deque of (monotonic_ts, tokens) for last 60s window
        self._recent_window: Dict[str, Deque[Tuple[float, int]]] = {}

    def get_bucket(self, model_name: str) -> str:
        with self._lock:
            return self._bucket_aliases.get(model_name, model_name)

    def is_in_cooldown(self, model_name: str) -> bool:
        """Fast real-time check inside retry loops so parallel workers skip newly-failed buckets immediately."""
        now = time.monotonic()
        with self._lock:
            bucket = self._bucket_aliases.get(model_name, model_name)
            cd = self._cooldowns.get(bucket)
            return cd is not None and cd[0] > now

    def deduplicate_models(self, models: List[str]) -> List[str]:
        """Deduplicate model list while also dropping redundant aliases in the same bucket."""
        seen_models = set()
        seen_buckets = set()
        result: List[str] = []
        with self._lock:
            for m in models:
                m = m.strip()
                if not m or m in seen_models:
                    continue
                bucket = self._bucket_aliases.get(m, m)
                if bucket in seen_buckets:
                    continue
                seen_models.add(m)
                seen_buckets.add(bucket)
                result.append(m)
        return result

    def get_candidate_models(self, models: List[str], scope: str = "vision") -> List[str]:
        """
        Return models eligible to call right now:
        1. Sticky last-working model goes first (if healthy).
        2. Skip any model whose quota bucket is currently in cooldown.
        3. NEVER retry models in hard cooldown (429 PerDay / 404 / 400).
        4. If all models are in soft cooldown (503/timeout), allow at most 1 model
           whose cooldown is closest to expiring (only if <= 5s left) to avoid multi-model stall.
        """
        now = time.monotonic()
        with self._lock:
            sticky = self._sticky_model.get(scope, "")
            ordered = list(models)
            if sticky and sticky in ordered:
                ordered.remove(sticky)
                ordered.insert(0, sticky)

            ready: List[str] = []
            seen_buckets = set()
            soft_candidates: List[Tuple[float, str]] = []

            for m in ordered:
                bucket = self._bucket_aliases.get(m, m)
                if bucket in seen_buckets:
                    continue
                seen_buckets.add(bucket)

                cd = self._cooldowns.get(bucket)
                if cd is None or cd[0] <= now:
                    ready.append(m)
                else:
                    until, _reason, is_hard = cd
                    if not is_hard:
                        soft_candidates.append((until - now, m))

            if ready:
                return ready

            # All models are cooling down: only probe 1 soft-cooled model if it's nearly ready
            if soft_candidates:
                soft_candidates.sort(key=lambda x: x[0])
                if soft_candidates[0][0] <= 5.0:
                    return [soft_candidates[0][1]]

            return []

    def record_success(
        self,
        model_name: str,
        scope: str,
        usage_metadata: Any = None,
        latency_ms: float = 0.0,
    ) -> None:
        now = time.monotonic()
        prompt_tokens = int(getattr(usage_metadata, "prompt_token_count", 0) or 0)
        cand_tokens = int(getattr(usage_metadata, "candidates_token_count", 0) or 0)
        total_tokens = int(getattr(usage_metadata, "total_token_count", 0) or (prompt_tokens + cand_tokens))

        with self._lock:
            self._sticky_model[scope] = model_name
            bucket = self._bucket_aliases.get(model_name, model_name)
            self._cooldowns.pop(bucket, None)

            stats = self._usage.setdefault(
                model_name,
                {
                    "requests": 0,
                    "prompt_tokens": 0,
                    "candidates_tokens": 0,
                    "total_tokens": 0,
                    "errors": 0,
                    "avg_latency_ms": 0.0,
                },
            )
            stats["requests"] += 1
            stats["prompt_tokens"] += prompt_tokens
            stats["candidates_tokens"] += cand_tokens
            stats["total_tokens"] += total_tokens
            if latency_ms > 0:
                n = stats["requests"]
                stats["avg_latency_ms"] = round(
                    ((stats["avg_latency_ms"] * (n - 1)) + latency_ms) / n, 1
                )

            win = self._recent_window.setdefault(model_name, deque())
            win.append((now, total_tokens))
            while win and (now - win[0][0]) > 60.0:
                win.popleft()

    def record_failure(self, model_name: str, exc: Exception, scope: str = "vision") -> Tuple[float, str]:
        """Classify error, link shared bucket if present, and apply exact cooldown."""
        err_str = str(exc)
        bucket = parse_quota_bucket_model(err_str, model_name)
        is_hard = False

        if "404" in err_str or "NOT_FOUND" in err_str:
            cooldown = 86400.0
            reason = "model_not_found"
            is_hard = True
        elif "400" in err_str or "INVALID_ARGUMENT" in err_str:
            # Never ban a healthy model for 24h on a bad request / parameter error
            cooldown = 5.0
            reason = "invalid_argument"
            is_hard = False
        elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
            parsed_delay = parse_retry_delay_seconds(err_str)
            if is_daily_quota_error(err_str):
                cooldown = (parsed_delay + 5.0) if parsed_delay else 3600.0
                reason = "429_daily_quota"
                is_hard = True
            else:
                cooldown = (parsed_delay + 2.0) if parsed_delay else 62.0
                reason = "429_rate_limit"
                is_hard = True
        elif "503" in err_str or "UNAVAILABLE" in err_str or "overloaded" in err_str.lower():
            cooldown = 8.0
            reason = "503_unavailable"
            is_hard = False
        elif "timeout" in err_str.lower() or "timed out" in err_str.lower() or "504" in err_str or "DEADLINE_EXCEEDED" in err_str:
            cooldown = 10.0
            reason = "timeout"
            is_hard = False
        else:
            cooldown = 20.0
            reason = "transient_error"
            is_hard = False

        now = time.monotonic()
        with self._lock:
            if bucket != model_name:
                self._bucket_aliases[model_name] = bucket
            self._cooldowns[bucket] = (now + cooldown, reason, is_hard)
            if self._sticky_model.get(scope) == model_name:
                self._sticky_model.pop(scope, None)

            stats = self._usage.setdefault(
                model_name,
                {
                    "requests": 0,
                    "prompt_tokens": 0,
                    "candidates_tokens": 0,
                    "total_tokens": 0,
                    "errors": 0,
                    "avg_latency_ms": 0.0,
                },
            )
            stats["errors"] += 1

        logger.warning(
            "Gemini %s model %s (bucket=%s) failed [%s], cooldown=%.0fs",
            scope,
            model_name,
            bucket,
            reason,
            cooldown,
        )
        return cooldown, reason

    def get_status(self) -> Dict[str, Any]:
        """Return live local usage & cooldown snapshot for /health and /api/quota."""
        now = time.monotonic()
        with self._lock:
            models_info: Dict[str, Any] = {}
            all_names = set(self._usage.keys()) | set(self._cooldowns.keys())
            for name in sorted(all_names):
                bucket = self._bucket_aliases.get(name, name)
                stats = dict(self._usage.get(name, {}))
                win = self._recent_window.get(name, deque())
                while win and (now - win[0][0]) > 60.0:
                    win.popleft()
                rpm = len(win)
                tpm = sum(t for _, t in win)

                cd = self._cooldowns.get(bucket)
                cd_left = max(0.0, round(cd[0] - now, 1)) if cd else 0.0
                cd_reason = cd[1] if (cd and cd_left > 0) else "ready"

                models_info[name] = {
                    "bucket": bucket,
                    "status": cd_reason,
                    "cooldown_remaining_sec": cd_left,
                    "rpm_60s": rpm,
                    "tpm_60s": tpm,
                    **stats,
                }
            return {
                "sticky_models": dict(self._sticky_model),
                "models": models_info,
            }


# Process-wide singleton shared by Vision and Audio
SHARED_QUOTA_MANAGER = GeminiQuotaManager()
