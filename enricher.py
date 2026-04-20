from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import pymysql
from pymysql import err as mysql_err
from dateutil import parser as date_parser
from pymysql.cursors import DictCursor

from claude_client import ClaudeClient
from config import AppConfig, DatabaseConfig
from data_loader import ReferenceData


PROFILE_ID_CANDIDATES = ("profile_id", "candidate_id", "id")
WORK_EXPERIENCE_CANDIDATES = ("work_experience", "experience", "work_history", "resume_text", "cv_text")
EDUCATION_CANDIDATES = ("education", "education_text", "studies")
IT_SKILLS_CANDIDATES = ("it_skills", "skills", "technical_skills")
INDUSTRY_CANDIDATES = ("industry", "sector")

PRESENT_MARKERS = {"present", "current", "today", "heute", "aktuell", "bis heute", "ongoing", "now"}
DATE_RANGE_PATTERN = re.compile(
    r"(?P<start>(?:\d{1,2}[./-])?\d{4})\s*(?:-|–|—|to|bis|until)\s*(?P<end>(?:\d{1,2}[./-])?\d{4}|present|current|today|heute|aktuell|bis heute|ongoing|now)",
    re.IGNORECASE,
)
SINCE_PATTERN = re.compile(
    r"(?:since|seit)\s+(?P<start>(?:\d{1,2}[./-])?\d{4})",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")


class DiscoveryError(RuntimeError):
    pass


@dataclass(frozen=True)
class SourceSchema:
    table_name: str
    id_column: str
    work_experience_column: str
    education_column: str | None
    it_skills_column: str | None
    industry_column: str | None


@dataclass(frozen=True)
class CandidateProfile:
    profile_id: Any
    work_experience: str
    education: str
    it_skills: str
    industry: str


@dataclass(frozen=True)
class WorkPosition:
    position_id: str
    profile_id: Any
    raw_text: str
    source_title: str
    source_employer: str
    start_date: str | None
    end_date: str | None
    is_current: bool


@dataclass(frozen=True)
class ProfileExtraction:
    profile: CandidateProfile
    positions: list[WorkPosition]
    skipped_old_positions: int
    skipped_undated_positions: int


@dataclass(frozen=True)
class EnrichmentSummary:
    profiles_requested: int
    profiles_processed: int
    positions_extracted: int
    positions_sent_to_claude: int
    skipped_old_positions: int
    skipped_undated_positions: int
    low_confidence_positions: int
    invalid_positions: int


def create_db_connection(config: DatabaseConfig):
    try:
        return pymysql.connect(
            host=config.host,
            port=config.port,
            user=config.user,
            password=config.password,
            database=config.database,
            cursorclass=DictCursor,
            connect_timeout=config.connect_timeout_seconds,
            read_timeout=config.read_timeout_seconds,
            write_timeout=config.write_timeout_seconds,
            charset="utf8mb4",
            autocommit=False,
        )
    except (mysql_err.OperationalError, TimeoutError, OSError) as exc:
        raise ConnectionError(
            f"Could not connect to MySQL/MariaDB at {config.host}:{config.port} ({exc}). "
            "Typical causes: not on the VPN or office network, firewall blocking 3306, wrong host, "
            "or the DB only accepts connections from certain IPs. "
            "Fix connectivity (VPN/firewall) or use an SSH tunnel, e.g. "
            "`ssh -L 3306:10.0.0.4:3306 user@jump-host` then set DB_HOST=127.0.0.1 and DB_PORT=3306 in .env. "
            "To test Claude + parsing without DB, use `--dry-run --offline-json path/to/profiles.json`."
        ) from exc


def load_candidate_profiles_from_json(path: Path) -> list[CandidateProfile]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Offline JSON root must be an array of profile objects.")

    profiles: list[CandidateProfile] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Offline JSON item at index {index} must be an object.")

        profile_id = item.get("profile_id")
        if profile_id is None:
            raise ValueError(f"Offline JSON item at index {index} must include profile_id.")

        work_experience = (item.get("work_experience") or "").strip()
        profiles.append(
            CandidateProfile(
                profile_id=profile_id,
                work_experience=work_experience,
                education=(item.get("education") or "").strip(),
                it_skills=(item.get("it_skills") or "").strip(),
                industry=(item.get("industry") or "").strip(),
            )
        )

    return profiles


def discover_source_schema(connection, config: DatabaseConfig) -> SourceSchema:
    table_name = config.source_table or _discover_table_name(connection)
    columns = _get_table_columns(connection, config.database, table_name)

    id_column = _resolve_column(columns, config.id_column, PROFILE_ID_CANDIDATES, required=True, label="id")
    work_experience_column = _resolve_column(
        columns,
        config.work_experience_column,
        WORK_EXPERIENCE_CANDIDATES,
        required=True,
        label="work_experience",
    )
    education_column = _resolve_column(
        columns,
        config.education_column,
        EDUCATION_CANDIDATES,
        required=False,
        label="education",
    )
    it_skills_column = _resolve_column(
        columns,
        config.it_skills_column,
        IT_SKILLS_CANDIDATES,
        required=False,
        label="it_skills",
    )
    industry_column = _resolve_column(
        columns,
        config.industry_column,
        INDUSTRY_CANDIDATES,
        required=False,
        label="industry",
    )

    return SourceSchema(
        table_name=table_name,
        id_column=id_column,
        work_experience_column=work_experience_column,
        education_column=education_column,
        it_skills_column=it_skills_column,
        industry_column=industry_column,
    )


def _discover_table_name(connection) -> str:
    with connection.cursor() as cursor:
        cursor.execute("SHOW TABLES")
        rows = cursor.fetchall()

    if not rows:
        raise DiscoveryError("No tables found in the configured database.")

    table_names = [next(iter(row.values())) for row in rows]
    for preferred in ("profiles", "candidates"):
        if preferred in table_names:
            return preferred

    candidates = []
    database_name = getattr(connection, "db", b"")
    if isinstance(database_name, bytes):
        database_name = database_name.decode()

    for table_name in table_names:
        columns = _get_table_columns(connection, str(database_name), table_name)
        if any(column in columns for column in WORK_EXPERIENCE_CANDIDATES):
            candidates.append(table_name)

    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise DiscoveryError(
            f"Multiple possible source tables found: {candidates}. Set SOURCE_TABLE explicitly."
        )
    raise DiscoveryError("Could not infer source table. Set SOURCE_TABLE explicitly.")


def _get_table_columns(connection, database_name: str, table_name: str) -> list[str]:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT COLUMN_NAME
            FROM information_schema.COLUMNS
            WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
            ORDER BY ORDINAL_POSITION
            """,
            (database_name, table_name),
        )
        rows = cursor.fetchall()
    columns = [row["COLUMN_NAME"] for row in rows]
    if not columns:
        raise DiscoveryError(f"Table not found or has no columns: {table_name}")
    return columns


def _resolve_column(
    columns: Sequence[str],
    preferred: str | None,
    fallbacks: Sequence[str],
    required: bool,
    label: str,
) -> str | None:
    available = set(columns)
    if preferred and preferred in available:
        return preferred
    for fallback in fallbacks:
        if fallback in available:
            return fallback
    if required:
        raise DiscoveryError(f"Unable to resolve required {label} column from {list(columns)}")
    return None


def fetch_profiles(
    connection,
    schema: SourceSchema,
    *,
    limit: int,
    offset: int = 0,
    profile_ids: Sequence[Any] | None = None,
    resume_from_profile_id: Any | None = None,
    end_profile_id: Any | None = None,
) -> list[CandidateProfile]:
    selected_columns = [
        f"`{schema.id_column}` AS profile_id",
        f"`{schema.work_experience_column}` AS work_experience",
    ]
    if schema.education_column:
        selected_columns.append(f"`{schema.education_column}` AS education")
    else:
        selected_columns.append("NULL AS education")
    if schema.it_skills_column:
        selected_columns.append(f"`{schema.it_skills_column}` AS it_skills")
    else:
        selected_columns.append("NULL AS it_skills")
    if schema.industry_column:
        selected_columns.append(f"`{schema.industry_column}` AS industry")
    else:
        selected_columns.append("NULL AS industry")

    query = f"SELECT {', '.join(selected_columns)} FROM `{schema.table_name}`"
    conditions: list[str] = []
    params: list[Any] = []

    if profile_ids:
        placeholders = ", ".join(["%s"] * len(profile_ids))
        conditions.append(f"`{schema.id_column}` IN ({placeholders})")
        params.extend(profile_ids)
    if resume_from_profile_id is not None:
        conditions.append(f"`{schema.id_column}` >= %s")
        params.append(resume_from_profile_id)
    if end_profile_id is not None:
        conditions.append(f"`{schema.id_column}` <= %s")
        params.append(end_profile_id)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += f" ORDER BY `{schema.id_column}` ASC LIMIT %s OFFSET %s"
    params.extend([limit, offset])

    with connection.cursor() as cursor:
        cursor.execute(query, params)
        rows = cursor.fetchall()

    return [
        CandidateProfile(
            profile_id=row["profile_id"],
            work_experience=(row.get("work_experience") or "").strip(),
            education=(row.get("education") or "").strip(),
            it_skills=(row.get("it_skills") or "").strip(),
            industry=(row.get("industry") or "").strip(),
        )
        for row in rows
    ]


def parse_profiles(
    profiles: Sequence[CandidateProfile],
    config: AppConfig,
    logger: logging.Logger | None = None,
) -> list[ProfileExtraction]:
    logger = logger or logging.getLogger(__name__)
    extractions: list[ProfileExtraction] = []
    cutoff = subtract_years(date.today(), 15)

    for profile in profiles:
        parsed_positions = parse_work_experience(profile.work_experience, profile.profile_id)
        limited_positions = parsed_positions[: config.runtime.max_positions_per_profile]
        recent_positions: list[WorkPosition] = []
        skipped_old_positions = 0
        skipped_undated_positions = 0

        for position in limited_positions:
            if position_is_recent(position, cutoff):
                recent_positions.append(position)
            elif position.start_date or position.end_date:
                skipped_old_positions += 1
            elif config.runtime.include_undated_positions:
                recent_positions.append(position)
            else:
                skipped_undated_positions += 1

        if len(parsed_positions) > len(limited_positions):
            logger.info(
                "Profile %s truncated from %s to %s positions before Claude processing.",
                profile.profile_id,
                len(parsed_positions),
                len(limited_positions),
            )

        extractions.append(
            ProfileExtraction(
                profile=profile,
                positions=recent_positions,
                skipped_old_positions=skipped_old_positions,
                skipped_undated_positions=skipped_undated_positions,
            )
        )

    return extractions


def parse_work_experience(work_experience: str, profile_id: Any) -> list[WorkPosition]:
    if not work_experience.strip():
        return []

    blocks = split_work_experience_blocks(work_experience)
    positions: list[WorkPosition] = []
    for index, block in enumerate(blocks):
        start_date, end_date, is_current = extract_date_range(block)
        source_title, source_employer = infer_title_and_employer(block)
        positions.append(
            WorkPosition(
                position_id=f"{profile_id}:{index}",
                profile_id=profile_id,
                raw_text=block,
                source_title=source_title,
                source_employer=source_employer,
                start_date=start_date,
                end_date=end_date,
                is_current=is_current,
            )
        )
    return positions


def split_work_experience_blocks(work_experience: str) -> list[str]:
    text = work_experience.replace("\r\n", "\n").replace("\r", "\n").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    blocks = re.split(r"\n\s*\n|(?=\n[-*•]\s+)", text)
    cleaned_blocks = [clean_block(block) for block in blocks if clean_block(block)]
    return cleaned_blocks if cleaned_blocks else [clean_block(text)]


def clean_block(block: str) -> str:
    block = re.sub(r"^[\s\-*•]+", "", block.strip())
    block = re.sub(r"\s+", " ", block)
    return block.strip()


def infer_title_and_employer(block: str) -> tuple[str, str]:
    line = block.split(". ")[0]
    line = DATE_RANGE_PATTERN.sub("", line).strip(" ,-")
    line = SINCE_PATTERN.sub("", line).strip(" ,-")

    for separator in (" bei ", " at ", " @ ", " | ", " - "):
        if separator in line:
            left, right = line.split(separator, 1)
            return left.strip() or "Unknown", right.strip()

    parts = [part.strip() for part in re.split(r",|/|\|", line) if part.strip()]
    if len(parts) >= 2:
        return parts[0], parts[1]
    if parts:
        return parts[0], ""
    return "Unknown", ""


def extract_date_range(block: str) -> tuple[str | None, str | None, bool]:
    match = DATE_RANGE_PATTERN.search(block)
    if match:
        start_raw = match.group("start")
        end_raw = match.group("end")
        is_current = end_raw.strip().lower() in PRESENT_MARKERS
        start_date = normalize_date_string(start_raw)
        end_date = None if is_current else normalize_date_string(end_raw)
        return start_date, end_date, is_current

    match = SINCE_PATTERN.search(block)
    if match:
        start_date = normalize_date_string(match.group("start"))
        return start_date, None, True

    years = YEAR_PATTERN.findall(block)
    if years:
        normalized_years = list(dict.fromkeys(years))
        if normalized_years:
            start_date = f"{normalized_years[0]}-01"
            end_date = f"{normalized_years[-1]}-12" if len(normalized_years) > 1 else None
            return start_date, end_date, False

    return None, None, False


def normalize_date_string(raw_value: str) -> str | None:
    raw_value = raw_value.strip()
    if not raw_value:
        return None
    if raw_value.lower() in PRESENT_MARKERS:
        return None
    try:
        parsed = date_parser.parse(raw_value, default=datetime(1900, 1, 1), fuzzy=True, dayfirst=True)
        if re.fullmatch(r"\d{4}", raw_value):
            return parsed.strftime("%Y-01")
        return parsed.strftime("%Y-%m")
    except (ValueError, OverflowError):
        return None


def position_is_recent(position: WorkPosition, cutoff: date) -> bool:
    if position.is_current:
        return True
    end_candidate = position.end_date or position.start_date
    if end_candidate:
        parsed_end = parse_year_month(end_candidate)
        return parsed_end is not None and parsed_end >= cutoff
    return False


def parse_year_month(value: str | None) -> date | None:
    if not value:
        return None
    try:
        if re.fullmatch(r"\d{4}-\d{2}", value):
            return datetime.strptime(value, "%Y-%m").date()
        return date_parser.parse(value).date()
    except (ValueError, OverflowError):
        return None


def subtract_years(value: date, years: int) -> date:
    try:
        return value.replace(year=value.year - years)
    except ValueError:
        return value.replace(month=2, day=28, year=value.year - years)


def build_claude_payload(extractions: Sequence[ProfileExtraction]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for extraction in extractions:
        payload.append(
            {
                "profile_id": extraction.profile.profile_id,
                "industry": extraction.profile.industry or None,
                "education": extraction.profile.education or None,
                "it_skills": extraction.profile.it_skills or None,
                "positions": [
                    {
                        "position_id": position.position_id,
                        "source_title": position.source_title,
                        "source_employer": position.source_employer,
                        "start_date": position.start_date,
                        "end_date": position.end_date,
                        "is_current": position.is_current,
                        "raw_text": position.raw_text,
                    }
                    for position in extraction.positions
                ],
            }
        )
    return payload


def chunked(items: Sequence[Any], size: int) -> Iterator[list[Any]]:
    for index in range(0, len(items), size):
        yield list(items[index : index + size])


def enrich_profiles(
    client: ClaudeClient,
    extractions: Sequence[ProfileExtraction],
    claude_profile_batch_size: int,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    logger = logger or logging.getLogger(__name__)
    enriched_batches: list[dict[str, Any]] = []
    ready = [extraction for extraction in extractions if extraction.positions]
    for batch in chunked(ready, max(1, claude_profile_batch_size)):
        payload = build_claude_payload(batch)
        logger.info("Submitting Claude batch with %s profiles.", len(payload))
        result = client.enrich_profiles(payload)
        enriched_batches.extend(result.payload)
    return enriched_batches


def evaluate_quality(
    extractions: Sequence[ProfileExtraction],
    enriched_profiles_payload: Sequence[dict[str, Any]],
    reference_data: ReferenceData,
) -> EnrichmentSummary:
    positions_extracted = sum(len(extraction.positions) for extraction in extractions)
    skipped_old_positions = sum(extraction.skipped_old_positions for extraction in extractions)
    skipped_undated_positions = sum(extraction.skipped_undated_positions for extraction in extractions)
    positions_sent_to_claude = positions_extracted
    low_confidence_positions = 0
    invalid_positions = 0

    for profile in enriched_profiles_payload:
        for position in profile.get("positions", []):
            if float(position.get("confidence", 0)) < 0.6:
                low_confidence_positions += 1
            code = str(position.get("standardized_job_code", ""))
            title = str(position.get("standardized_job_title", ""))
            if code not in reference_data.title_by_code or not reference_data.is_valid_title(code, title):
                invalid_positions += 1

    return EnrichmentSummary(
        profiles_requested=len(extractions),
        profiles_processed=len(enriched_profiles_payload),
        positions_extracted=positions_extracted,
        positions_sent_to_claude=positions_sent_to_claude,
        skipped_old_positions=skipped_old_positions,
        skipped_undated_positions=skipped_undated_positions,
        low_confidence_positions=low_confidence_positions,
        invalid_positions=invalid_positions,
    )


def serialize_extractions(extractions: Sequence[ProfileExtraction]) -> list[dict[str, Any]]:
    return [
        {
            "profile": asdict(extraction.profile),
            "positions": [asdict(position) for position in extraction.positions],
            "skipped_old_positions": extraction.skipped_old_positions,
            "skipped_undated_positions": extraction.skipped_undated_positions,
        }
        for extraction in extractions
    ]


def write_enriched_positions(
    connection,
    enriched_profiles_payload: Sequence[dict[str, Any]],
    *,
    target_table: str = "profile_enriched_positions",
    source_table: str | None = None,
    model_name: str | None = None,
) -> int:
    insert_count = 0
    insert_sql = f"""
        INSERT INTO `{target_table}` (
            profile_id,
            position_index,
            source_table,
            source_title,
            source_employer,
            start_date,
            end_date,
            is_current,
            standardized_job_code,
            standardized_job_title,
            hierarchy_level,
            categories_json,
            raw_position_json,
            model_name,
            processed_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
        ON DUPLICATE KEY UPDATE
            source_title = VALUES(source_title),
            source_employer = VALUES(source_employer),
            start_date = VALUES(start_date),
            end_date = VALUES(end_date),
            is_current = VALUES(is_current),
            standardized_job_code = VALUES(standardized_job_code),
            standardized_job_title = VALUES(standardized_job_title),
            hierarchy_level = VALUES(hierarchy_level),
            categories_json = VALUES(categories_json),
            raw_position_json = VALUES(raw_position_json),
            model_name = VALUES(model_name),
            processed_at = NOW()
    """

    with connection.cursor() as cursor:
        for profile in enriched_profiles_payload:
            profile_id = profile["profile_id"]
            for position_index, position in enumerate(profile.get("positions", [])):
                position_key = str(position.get("position_id", ""))
                if ":" in position_key:
                    _, _, suffix = position_key.rpartition(":")
                    if suffix.isdigit():
                        position_index = int(suffix)
                cursor.execute(
                    insert_sql,
                    (
                        profile_id,
                        position_index,
                        source_table,
                        position.get("source_title"),
                        position.get("source_employer"),
                        position.get("start_date"),
                        position.get("end_date"),
                        int(bool(position.get("is_current"))),
                        position.get("standardized_job_code"),
                        position.get("standardized_job_title"),
                        position.get("hierarchy_level"),
                        json.dumps(position.get("categories", []), ensure_ascii=False),
                        json.dumps(position, ensure_ascii=False),
                        model_name,
                    ),
                )
                insert_count += 1

    connection.commit()
    return insert_count


def write_json_file(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
