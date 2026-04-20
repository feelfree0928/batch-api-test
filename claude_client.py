from __future__ import annotations

from collections import deque
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Iterable

from anthropic import Anthropic, APIConnectionError, RateLimitError

from config import AppConfig
from data_loader import ReferenceData, compact_json


HIERARCHY_LEVELS = (
    "Operative/Worker",
    "Specialist",
    "Middle Management",
    "Upper Management",
    "C-Level",
    "Owner/Founder",
)

# How long to pause after a 429 rate limit before retrying.
RATE_LIMIT_WAIT_SECONDS = 65
# How long to pause after a network/connection error before retrying.
CONNECTION_ERROR_WAIT_SECONDS = 8
# Small delay between every successful request to avoid VPN connection bursting.
INTER_REQUEST_DELAY_SECONDS = 2
CACHE_READ_TOKEN_RATE_MULTIPLIER = 0.1
RATE_WINDOW_SECONDS = 60


@dataclass(frozen=True)
class ClaudeBatchResult:
    raw_text: str
    payload: list[dict[str, Any]]
    cache_hit: bool = False


class ClaudeResponseError(RuntimeError):
    pass


def build_system_prompt(reference_data: ReferenceData) -> str:
    hierarchy_json = compact_json(list(HIERARCHY_LEVELS))
    return f"""
You are an expert Swiss labor-market analyst and data-enrichment engine.

Your job is to classify each provided work position from candidate profiles into a strict machine-readable schema.

Rules you must follow:
1. Process only the positions supplied in the input.
2. Each position must receive exactly one standardized job title from the provided standardized title list.
3. Each position must receive exactly one hierarchy level from this list: {hierarchy_json}
4. Each position must receive one or more categories using valid parent/child combinations from the provided category hierarchy.
5. Never invent titles, hierarchy labels, categories, parents, children, or codes.
6. Use the job context, responsibilities, seniority, industry, employer hints, and dates to choose the best match.
7. Favor the most specific standardized title that is still strongly supported by the source text.
8. If the source text is ambiguous, still choose the closest valid standardized title and lower the confidence.
9. Keep dates exactly as supplied in the input fields when you cannot improve them safely.
10. Return valid JSON only. No prose, no markdown, no comments, no surrounding explanation.

Hierarchy interpretation:
- Operative/Worker: manual, clerical, assistant, support, production, field, or frontline execution roles without specialist ownership.
- Specialist: individual contributors with domain expertise, professional qualifications, advisory ownership, or technical depth.
- Middle Management: team leads, supervisors, department heads, branch leaders, or managers with people/process responsibility below executive leadership.
- Upper Management: senior directors, heads of major functions, country/business-unit leaders, or equivalent non-C-level senior leadership.
- C-Level: CEO, CFO, CTO, CIO, COO, CMO, CHRO, managing director acting as top executive leadership, or equivalent.
- Owner/Founder: entrepreneurs, founders, co-founders, owners, partners running their own business, or self-employed principals.

Output schema:
[
  {{
    "profile_id": <string or number>,
    "positions": [
      {{
        "position_id": <string>,
        "source_title": <string>,
        "source_employer": <string>,
        "start_date": <string|null>,
        "end_date": <string|null>,
        "is_current": <boolean>,
        "standardized_job_code": <string>,
        "standardized_job_title": <string>,
        "hierarchy_level": <one valid hierarchy level>,
        "categories": [
          {{
            "parent": <valid parent>,
            "child": <valid child under that parent>
          }}
        ],
        "confidence": <number between 0 and 1>,
        "evidence": <short string, max 220 chars>
      }}
    ]
  }}
]

Validation requirements:
- The top level must be a JSON array.
- Return one object per input profile.
- Each profile object must include "profile_id" and "positions".
- Each returned position must correspond to one supplied position_id.
- Do not drop positions.
- Do not duplicate positions.
- "categories" must contain at least one valid parent/child pair.
- "standardized_job_code" and "standardized_job_title" must match a title from the supplied taxonomy.
- "confidence" must be numeric.

Standardized titles — compact JSON object {{code: "title_DE"}}:
{reference_data.prompt_titles_json}

Category hierarchy — compact JSON object {{parent: [children]}}:
{reference_data.prompt_categories_json}
""".strip()


def build_user_message(profiles_payload: list[dict[str, Any]]) -> str:
    return (
        "Classify the following candidate profiles. "
        "Return JSON only and follow the required schema exactly.\n"
        f"{compact_json(profiles_payload)}"
    )


class ClaudeClient:
    def __init__(
        self,
        config: AppConfig,
        reference_data: ReferenceData,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.reference_data = reference_data
        self.logger = logger or logging.getLogger(__name__)
        # Disable SDK-level retries — we handle 429 ourselves with proper waits.
        self.client = Anthropic(api_key=config.anthropic.api_key, max_retries=0)
        self.system_prompt = build_system_prompt(reference_data)
        self._cache_warmed = False
        self._cached_prompt_tokens = 0
        self._input_usage_history: deque[tuple[float, float]] = deque()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enrich_profiles(self, profiles_payload: list[dict[str, Any]]) -> ClaudeBatchResult:
        user_message = build_user_message(profiles_payload)
        max_attempts = self.config.anthropic.max_retries + 2
        attempt_errors: list[str] = []

        for attempt in range(1, max_attempts + 1):
            # Only append repair instructions on schema-validation retries, not on
            # network/rate-limit retries where the user message should be unchanged.
            if attempt == 1 or not attempt_errors:
                message_text = user_message
            else:
                message_text = (
                    f"{user_message}\n"
                    "The previous response was invalid. "
                    f"Fix these issues and return valid JSON only: {compact_json(attempt_errors)}"
                )

            self.logger.info(
                "Claude batch attempt=%s profiles=%s user_chars=%s",
                attempt,
                len(profiles_payload),
                len(message_text),
            )

            try:
                self._wait_for_input_capacity(self._estimate_input_tokens(message_text))
                response = self.client.messages.create(
                    model=self.config.anthropic.model,
                    # Attach cache_control so the ~30k-token taxonomy is cached after
                    # the first request. Cached reads count at ~10% toward rate limits.
                    system=[
                        {
                            "type": "text",
                            "text": self.system_prompt,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                    messages=[{"role": "user", "content": message_text}],
                    max_tokens=self.config.anthropic.max_output_tokens,
                    temperature=self.config.anthropic.temperature,
                )
            except RateLimitError as exc:
                if attempt < max_attempts:
                    self.logger.warning(
                        "Rate limit (attempt %s/%s) — waiting %ss. %s",
                        attempt, max_attempts, RATE_LIMIT_WAIT_SECONDS, exc,
                    )
                    time.sleep(RATE_LIMIT_WAIT_SECONDS)
                    continue
                raise
            except APIConnectionError as exc:
                # WinError 10053 / transient network drop — VPN may have interrupted
                # the connection. Short wait then retry with a fresh connection.
                if attempt < max_attempts:
                    self.logger.warning(
                        "Connection error (attempt %s/%s) — waiting %ss then retrying. %s",
                        attempt, max_attempts, CONNECTION_ERROR_WAIT_SECONDS, exc,
                    )
                    time.sleep(CONNECTION_ERROR_WAIT_SECONDS)
                    continue
                raise

            input_tokens = getattr(response.usage, "input_tokens", 0) or 0
            cache_creation = getattr(response.usage, "cache_creation_input_tokens", 0) or 0
            cache_read = getattr(response.usage, "cache_read_input_tokens", 0) or 0
            if cache_creation:
                self.logger.info("Prompt cache written: %s tokens stored.", cache_creation)
                self._cache_warmed = True
                self._cached_prompt_tokens = max(self._cached_prompt_tokens, int(cache_creation))
            elif cache_read:
                self.logger.info("Prompt cache hit: %s tokens read from cache.", cache_read)
                self._cache_warmed = True
                self._cached_prompt_tokens = max(self._cached_prompt_tokens, int(cache_read))

            self._record_input_usage(
                float(input_tokens)
                + float(cache_creation)
                + float(cache_read) * CACHE_READ_TOKEN_RATE_MULTIPLIER
            )

            # Small delay between requests to avoid overwhelming the VPN connection.
            time.sleep(INTER_REQUEST_DELAY_SECONDS)

            raw_text = self._extract_text(response.content)
            try:
                payload = self._parse_and_validate(raw_text, profiles_payload)
                return ClaudeBatchResult(
                    raw_text=raw_text,
                    payload=payload,
                    cache_hit=bool(cache_read),
                )
            except ClaudeResponseError as exc:
                error_message = f"attempt {attempt}: {exc}"
                attempt_errors.append(error_message)
                self.logger.warning("Claude response validation failed: %s", error_message)

        raise ClaudeResponseError(
            "Claude returned invalid output after all retries: " + "; ".join(attempt_errors)
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _estimate_input_tokens(self, message_text: str) -> float:
        estimated_user_tokens = max(1, len(message_text) // 4)
        if self._cached_prompt_tokens:
            estimated_system_tokens = self._cached_prompt_tokens * CACHE_READ_TOKEN_RATE_MULTIPLIER
        elif self._cache_warmed:
            estimated_system_tokens = 0
        else:
            estimated_system_tokens = max(1, len(self.system_prompt) // 4)
        return float(estimated_user_tokens + estimated_system_tokens)

    def _record_input_usage(self, token_cost: float) -> None:
        if token_cost <= 0:
            return
        now = time.monotonic()
        self._evict_expired_usage(now)
        self._input_usage_history.append((now, token_cost))

    def _wait_for_input_capacity(self, estimated_token_cost: float) -> None:
        token_limit = max(1, self.config.anthropic.input_tokens_per_minute)
        requested_tokens = min(float(token_limit), max(0.0, estimated_token_cost))

        while True:
            now = time.monotonic()
            self._evict_expired_usage(now)
            used_tokens = sum(cost for _, cost in self._input_usage_history)
            if not self._input_usage_history or used_tokens + requested_tokens <= token_limit:
                return

            oldest_timestamp, _ = self._input_usage_history[0]
            wait_seconds = max(1.0, oldest_timestamp + RATE_WINDOW_SECONDS - now)
            self.logger.info(
                "Throttling Claude requests for %.0fs to stay under %s input tokens/minute.",
                wait_seconds,
                token_limit,
            )
            time.sleep(wait_seconds)

    def _evict_expired_usage(self, now: float) -> None:
        while self._input_usage_history:
            timestamp, _ = self._input_usage_history[0]
            if now - timestamp < RATE_WINDOW_SECONDS:
                break
            self._input_usage_history.popleft()

    def _extract_text(self, content_blocks: Iterable[Any]) -> str:
        parts: list[str] = []
        for block in content_blocks:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        if not parts:
            raise ClaudeResponseError("Claude response contained no text blocks.")
        return "".join(parts).strip()

    def _parse_and_validate(
        self,
        raw_text: str,
        profiles_payload: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ClaudeResponseError(f"Response was not valid JSON: {exc}") from exc

        if not isinstance(payload, list):
            raise ClaudeResponseError("Top-level response must be a JSON array.")

        requested_profile_ids = {str(p["profile_id"]) for p in profiles_payload}
        expected_position_ids = {
            str(p["profile_id"]): {str(pos["position_id"]) for pos in p.get("positions", [])}
            for p in profiles_payload
        }

        seen_profile_ids: set[str] = set()
        for profile_result in payload:
            if not isinstance(profile_result, dict):
                raise ClaudeResponseError("Each profile result must be an object.")

            profile_id = str(profile_result.get("profile_id"))
            if profile_id not in requested_profile_ids:
                raise ClaudeResponseError(f"Unexpected profile_id in response: {profile_id}")
            if profile_id in seen_profile_ids:
                raise ClaudeResponseError(f"Duplicate profile_id in response: {profile_id}")
            seen_profile_ids.add(profile_id)

            positions = profile_result.get("positions")
            if not isinstance(positions, list):
                raise ClaudeResponseError(f"Profile {profile_id} is missing a positions array.")

            returned_position_ids: set[str] = set()
            for position in positions:
                self._validate_position(profile_id, position)
                position_id = str(position["position_id"])
                if position_id in returned_position_ids:
                    raise ClaudeResponseError(
                        f"Duplicate position_id {position_id} for profile {profile_id}"
                    )
                returned_position_ids.add(position_id)

            if returned_position_ids != expected_position_ids.get(profile_id, set()):
                raise ClaudeResponseError(
                    f"Profile {profile_id} positions do not match input. "
                    f"expected={sorted(expected_position_ids.get(profile_id, set()))} "
                    f"returned={sorted(returned_position_ids)}"
                )

        if seen_profile_ids != requested_profile_ids:
            raise ClaudeResponseError(
                f"Returned profiles do not match input. "
                f"expected={sorted(requested_profile_ids)} "
                f"returned={sorted(seen_profile_ids)}"
            )

        return payload

    def _validate_position(self, profile_id: str, position: Any) -> None:
        if not isinstance(position, dict):
            raise ClaudeResponseError(
                f"Profile {profile_id} contains a non-object position."
            )

        required_fields = (
            "position_id", "source_title", "source_employer",
            "start_date", "end_date", "is_current",
            "standardized_job_code", "standardized_job_title",
            "hierarchy_level", "categories", "confidence", "evidence",
        )
        for field_name in required_fields:
            if field_name not in position:
                raise ClaudeResponseError(
                    f"Profile {profile_id} position missing field: {field_name}"
                )

        if position["hierarchy_level"] not in HIERARCHY_LEVELS:
            raise ClaudeResponseError(
                f"Invalid hierarchy level for profile {profile_id}, "
                f"position {position['position_id']}: {position['hierarchy_level']}"
            )

        code = str(position["standardized_job_code"])
        title = str(position["standardized_job_title"])
        if code not in self.reference_data.title_by_code:
            raise ClaudeResponseError(
                f"Unknown standardized_job_code for profile {profile_id}, "
                f"position {position['position_id']}: {code}"
            )
        # Accept any known variant (all_titles covers DE/FR/IT, M/W forms).
        # Claude only sees the canonical DE title in the prompt but may return a close variant.
        if not self.reference_data.is_valid_title(code, title):
            record = self.reference_data.title_by_code[code]
            if title.lower() != record.canonical_title.lower():
                raise ClaudeResponseError(
                    f"Job title/code mismatch for profile {profile_id}, "
                    f"position {position['position_id']}: "
                    f"code={code!r} title={title!r} "
                    f"expected: {record.canonical_title!r}"
                )

        categories = position["categories"]
        if not isinstance(categories, list) or not categories:
            raise ClaudeResponseError(
                f"Profile {profile_id}, position {position['position_id']} "
                f"must include at least one category."
            )
        for category in categories:
            if not isinstance(category, dict):
                raise ClaudeResponseError(
                    f"Profile {profile_id}, position {position['position_id']} "
                    f"contains a non-object category entry."
                )
            parent = category.get("parent")
            child = category.get("child")
            if not parent or not child or not self.reference_data.is_valid_category_pair(parent, child):
                raise ClaudeResponseError(
                    f"Invalid category pair for profile {profile_id}, "
                    f"position {position['position_id']}: {parent}/{child}"
                )

        confidence = position["confidence"]
        if not isinstance(confidence, (int, float)):
            raise ClaudeResponseError(
                f"Profile {profile_id}, position {position['position_id']} "
                f"confidence must be numeric."
            )
        if not (0 <= confidence <= 1):
            raise ClaudeResponseError(
                f"Profile {profile_id}, position {position['position_id']} "
                f"confidence must be between 0 and 1, got {confidence}."
            )
