"""WordPress / Noo job board source adapter.

Fetches candidate profiles from wp_posts (post_type='noo_resume') + wp_postmeta,
deserializes PHP-serialized work-experience arrays, and produces ProfileExtraction
objects ready for Claude enrichment.

Two data formats exist in the DB:
  OLD  a:1:{i:0;a:1:{s:22:"job_field_beschreibung";s:N:"<free text>";}}
  NEW  a:N:{i:0;a:6:{s:28:"job_field_stellenbezeichnung";s:N:"<title>";
               s:32:"job_field_stellenbezeichnung_von";s:4:"2020";
               s:32:"job_field_stellenbezeichnung_bis";s:4:"2024";
               s:24:"job_field_name_des_unter";s:N:"<company>";
               ...}}
"""
from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Sequence

import phpserialize

from config import AppConfig
from enricher import (
    CandidateProfile,
    ProfileExtraction,
    WorkPosition,
    parse_work_experience,
    parse_year_month,
    position_is_recent,
    subtract_years,
)


# PHP meta keys (bytes because phpserialize returns bytes keys)
_KEY_TITLE   = b"job_field_stellenbezeichnung"
_KEY_FROM    = b"job_field_stellenbezeichnung_von"
_KEY_TO      = b"job_field_stellenbezeichnung_bis"
_KEY_COMPANY = b"job_field_name_des_unter"
_KEY_DESC    = b"job_field_beschreibung"

CURRENT_MARKERS = frozenset({"0", "", "heute", "present", "current", "bis heute", "ongoing", "now"})

TOTAL_WP_PROFILES_QUERY = """
    SELECT COUNT(DISTINCT p.ID) AS cnt
    FROM wp_posts p
    WHERE p.post_type = 'noo_resume' AND p.post_status != 'trash'
"""

FETCH_WP_PROFILES_QUERY = """
    SELECT
        p.ID AS profile_id,
        MAX(CASE WHEN pm.meta_key = '_noo_resume_field__taetigkeiten'
                 THEN pm.meta_value END) AS taetigkeiten,
        MAX(CASE WHEN pm.meta_key = '_noo_resume_field_job_field_diplome'
                 THEN pm.meta_value END) AS diplome,
        MAX(CASE WHEN pm.meta_key = '_noo_resume_field_job_field_technische_kenntnisse'
                 THEN pm.meta_value END) AS technische_kenntnisse,
        MAX(CASE WHEN pm.meta_key = '_noo_resume_field_job_field_most_experience_branches'
                 THEN pm.meta_value END) AS industry
    FROM wp_posts p
    LEFT JOIN wp_postmeta pm ON pm.post_id = p.ID
    {where_clause}
    GROUP BY p.ID
    ORDER BY p.ID ASC
    LIMIT %s OFFSET %s
"""


def count_wp_profiles(connection) -> int:
    with connection.cursor() as cursor:
        cursor.execute(TOTAL_WP_PROFILES_QUERY)
        return cursor.fetchone()["cnt"]


def fetch_wp_rows(
    connection,
    *,
    limit: int,
    offset: int = 0,
    profile_ids: Sequence[Any] | None = None,
    resume_from_id: Any | None = None,
    end_id: Any | None = None,
) -> list[dict]:
    conditions = ["p.post_type = 'noo_resume'", "p.post_status != 'trash'"]
    params: list[Any] = []

    if profile_ids:
        placeholders = ", ".join(["%s"] * len(profile_ids))
        conditions.append(f"p.ID IN ({placeholders})")
        params.extend(profile_ids)
    if resume_from_id is not None:
        conditions.append("p.ID >= %s")
        params.append(resume_from_id)
    if end_id is not None:
        conditions.append("p.ID <= %s")
        params.append(end_id)

    where_clause = "WHERE " + " AND ".join(conditions)
    query = FETCH_WP_PROFILES_QUERY.format(where_clause=where_clause)
    params.extend([limit, offset])

    with connection.cursor() as cursor:
        cursor.execute(query, params)
        return cursor.fetchall()


def build_wp_extractions(
    rows: list[dict],
    config: AppConfig,
    logger: logging.Logger | None = None,
) -> list[ProfileExtraction]:
    logger = logger or logging.getLogger(__name__)
    cutoff = subtract_years(date.today(), 15)
    extractions: list[ProfileExtraction] = []

    for row in rows:
        profile_id = row["profile_id"]
        raw_taetigkeiten = row.get("taetigkeiten") or ""
        education = (row.get("diplome") or "").strip()
        it_skills = (row.get("technische_kenntnisse") or "").strip()
        industry = (row.get("industry") or "").strip()

        profile = CandidateProfile(
            profile_id=profile_id,
            work_experience=raw_taetigkeiten,
            education=education,
            it_skills=it_skills,
            industry=industry,
        )

        positions, skipped_old, skipped_undated = _parse_taetigkeiten(
            raw_taetigkeiten,
            profile_id,
            cutoff,
            config,
            logger,
        )

        extractions.append(ProfileExtraction(
            profile=profile,
            positions=positions,
            skipped_old_positions=skipped_old,
            skipped_undated_positions=skipped_undated,
        ))

    return extractions


def _parse_taetigkeiten(
    raw: str,
    profile_id: Any,
    cutoff: date,
    config: AppConfig,
    logger: logging.Logger,
) -> tuple[list[WorkPosition], int, int]:
    if not raw or not raw.strip():
        return [], 0, 0

    php_entries = _deserialize_php(raw, profile_id, logger)

    if php_entries is None:
        # Fallback: treat raw as plain text (very old profiles)
        positions_text = parse_work_experience(raw, profile_id)
        recent, skipped_old, skipped_undated = _filter_recent(
            positions_text, cutoff, config
        )
        return recent, skipped_old, skipped_undated

    recent: list[WorkPosition] = []
    skipped_old = 0
    skipped_undated = 0

    for idx, entry in enumerate(php_entries[: config.runtime.max_positions_per_profile]):
        position = _entry_to_position(entry, profile_id, idx)
        if position is None:
            continue

        if position.is_current:
            recent.append(position)
        elif position.start_date or position.end_date:
            if position_is_recent(position, cutoff):
                recent.append(position)
            else:
                skipped_old += 1
        elif config.runtime.include_undated_positions:
            recent.append(position)
        else:
            skipped_undated += 1

    return recent, skipped_old, skipped_undated


def _deserialize_php(raw: str, profile_id: Any, logger: logging.Logger) -> list[dict] | None:
    """Deserialize PHP-serialized taetigkeiten into a list of entry dicts.
    Returns None if the format is unrecognized (fall back to plain text).
    """
    for encoding in ("utf-8", "latin-1"):
        try:
            data = phpserialize.loads(
                raw.encode(encoding) if isinstance(raw, str) else raw,
                decode_strings=False,
            )
            break
        except Exception:
            data = None
    else:
        logger.debug("Profile %s: could not deserialize PHP taetigkeiten.", profile_id)
        return None

    if not isinstance(data, dict):
        return None

    entries: list[dict] = []
    for _, entry in sorted(data.items()):
        if isinstance(entry, dict):
            entries.append(entry)

    return entries if entries else None


def _entry_to_position(entry: dict, profile_id: Any, idx: int) -> WorkPosition | None:
    """Convert one deserialized PHP entry to a WorkPosition."""
    # NEW format: has structured fields
    title   = _d(entry.get(_KEY_TITLE))
    company = _d(entry.get(_KEY_COMPANY))
    from_yr = _d(entry.get(_KEY_FROM))
    to_yr   = _d(entry.get(_KEY_TO))
    desc    = _d(entry.get(_KEY_DESC))

    # OLD format: only has free-text description
    if not title and not from_yr and not to_yr and not company and desc:
        return WorkPosition(
            position_id=f"{profile_id}:{idx}",
            profile_id=profile_id,
            raw_text=desc,
            source_title=desc[:120],
            source_employer="",
            start_date=None,
            end_date=None,
            is_current=False,
        )

    if not title and not desc:
        return None

    is_current = to_yr.lower() in CURRENT_MARKERS
    start_date = _year_to_ym(from_yr)
    end_date = None if is_current else _year_to_ym(to_yr)

    display_to = "heute" if is_current else (to_yr or "?")
    raw_text = f"{title or desc} | {company} | {from_yr or '?'} – {display_to}"

    return WorkPosition(
        position_id=f"{profile_id}:{idx}",
        profile_id=profile_id,
        raw_text=raw_text.strip(" |"),
        source_title=(title or desc[:80] or "Unbekannt").strip(),
        source_employer=company.strip(),
        start_date=start_date,
        end_date=end_date,
        is_current=is_current,
    )


def _filter_recent(
    positions: list[WorkPosition],
    cutoff: date,
    config: AppConfig,
) -> tuple[list[WorkPosition], int, int]:
    recent: list[WorkPosition] = []
    skipped_old = 0
    skipped_undated = 0
    for position in positions:
        if position.is_current:
            recent.append(position)
        elif position.start_date or position.end_date:
            if position_is_recent(position, cutoff):
                recent.append(position)
            else:
                skipped_old += 1
        elif config.runtime.include_undated_positions:
            recent.append(position)
        else:
            skipped_undated += 1
    return recent, skipped_old, skipped_undated


def _d(value: bytes | str | None) -> str:
    """Decode bytes from phpserialize to str."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        for enc in ("utf-8", "latin-1"):
            try:
                return value.decode(enc)
            except UnicodeDecodeError:
                continue
        return value.decode("utf-8", errors="replace")
    return str(value).strip()


def _year_to_ym(value: str) -> str | None:
    value = value.strip()
    if not value or value.lower() in CURRENT_MARKERS:
        return None
    if re.fullmatch(r"\d{4}", value):
        return f"{value}-01"
    if re.fullmatch(r"\d{1,2}[./-]\d{4}", value):
        parts = re.split(r"[./-]", value)
        return f"{parts[-1]}-{int(parts[0]):02d}"
    # Attempt any numeric year extraction
    match = re.search(r"(19|20)\d{2}", value)
    if match:
        return f"{match.group()}-01"
    return None
