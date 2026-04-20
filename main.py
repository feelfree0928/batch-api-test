from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

from claude_client import ClaudeClient
from config import load_config
from data_loader import load_reference_data
from enricher import (
    CandidateProfile,
    DiscoveryError,
    create_db_connection,
    discover_source_schema,
    enrich_profiles,
    evaluate_quality,
    fetch_profiles,
    load_candidate_profiles_from_json,
    parse_profiles,
    serialize_extractions,
    write_enriched_positions,
    write_json_file,
)
from wp_source import (
    build_wp_extractions,
    count_wp_profiles,
    fetch_wp_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Candidate enrichment pipeline using Claude and MariaDB.")
    parser.add_argument("--test", nargs="?", const=50, type=int, help="Run a dry-run smoke test.")
    parser.add_argument("--batch-size", type=int, help="MariaDB fetch batch size.")
    parser.add_argument("--claude-batch-size", type=int, help="Profiles per Claude request.")
    parser.add_argument("--limit", type=int, help="Maximum number of profiles to process.")
    parser.add_argument("--offset", type=int, default=0, help="Starting SQL offset for batch reads.")
    parser.add_argument("--profile-ids", type=str, help="Comma-separated list of profile IDs.")
    parser.add_argument("--resume-from-profile-id", type=str, help="Resume from this profile ID (inclusive).")
    parser.add_argument("--end-profile-id", type=str, help="Stop at this profile ID (inclusive).")
    parser.add_argument("--dry-run", action="store_true", help="Print and save JSON without writing to MariaDB.")
    parser.add_argument("--write-db", action="store_true", help="Write enriched rows to MariaDB.")
    parser.add_argument(
        "--offline-json",
        type=str,
        default=None,
        metavar="PATH",
        help="Load profiles from JSON (array of objects with profile_id, work_experience, ...). Skips MariaDB.",
    )
    parser.add_argument(
        "--wordpress",
        action="store_true",
        default=None,
        help=(
            "Use WordPress / Noo job board mode: reads from wp_posts + wp_postmeta. "
            "Auto-detected when SOURCE_TABLE is not set and plain table discovery fails."
        ),
    )
    parser.add_argument("--output-dir", type=str, help="Directory for JSON output artifacts.")
    parser.add_argument("--target-table", type=str, default="profile_enriched_positions", help="Destination table.")
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def normalize_profile_ids(raw_value: str | None) -> list[str] | None:
    if not raw_value:
        return None
    values = [value.strip() for value in raw_value.split(",") if value.strip()]
    return values or None


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def run_offline_pipeline(
    *,
    args: argparse.Namespace,
    config,
    reference_data,
    claude_client: ClaudeClient,
    output_dir: Path,
    limit: int,
    logger: logging.Logger,
) -> None:
    if args.profile_ids or args.offset or args.resume_from_profile_id or args.end_profile_id:
        raise SystemExit("Offline mode (--offline-json) does not support --profile-ids, --offset, or resume range flags.")

    path = Path(args.offline_json).expanduser()
    if not path.is_file():
        raise SystemExit(f"Offline JSON not found: {path}")

    profiles: list[CandidateProfile] = load_candidate_profiles_from_json(path)
    profiles = profiles[:limit] if limit else profiles

    extractions = parse_profiles(profiles, config, logger=logging.getLogger("parser"))
    enriched_profiles = enrich_profiles(
        claude_client,
        extractions,
        args.claude_batch_size or config.runtime.default_claude_profile_batch_size,
        logger=logging.getLogger("enrichment"),
    )

    empty_profiles = [
        {"profile_id": extraction.profile.profile_id, "positions": []}
        for extraction in extractions
        if not extraction.positions
    ]
    enriched_profiles.extend(empty_profiles)
    enriched_profiles.sort(key=lambda profile: str(profile["profile_id"]))

    write_json_file(output_dir / "batch_0001_parsed.json", serialize_extractions(extractions))
    write_json_file(output_dir / "batch_0001_enriched.json", enriched_profiles)

    summary = evaluate_quality(extractions, enriched_profiles, reference_data)
    summary_payload = {
        "generated_at": utc_timestamp(),
        "source_table": f"offline_json:{path.name}",
        "offline_json": str(path),
        "write_db": False,
        "target_table": args.target_table,
        "db_rows_written": 0,
        "summary": summary.__dict__,
    }
    write_json_file(output_dir / "run_summary.json", summary_payload)
    logger.info("Run summary: %s", summary_payload)


def main() -> None:
    args = parse_args()
    config = load_config(require_database=not bool(args.offline_json))
    configure_logging(config.runtime.log_level)
    logger = logging.getLogger("candidate_enrichment_pipeline")

    if args.write_db and args.offline_json:
        raise SystemExit("--write-db cannot be used with --offline-json.")

    if args.test is not None:
        args.limit = args.test if args.limit is None else min(args.limit, args.test)
        args.dry_run = True if not args.write_db else args.dry_run

    batch_size = args.batch_size or config.runtime.default_profile_batch_size
    claude_batch_size = args.claude_batch_size or config.runtime.default_claude_profile_batch_size
    limit = args.limit or config.runtime.default_fetch_limit
    profile_ids = normalize_profile_ids(args.profile_ids)
    output_dir = Path(args.output_dir) if args.output_dir else config.ensure_output_dir()

    reference_data = load_reference_data(config)
    claude_client = ClaudeClient(config, reference_data, logger=logging.getLogger("claude_client"))

    if args.offline_json:
        run_offline_pipeline(
            args=args,
            config=config,
            reference_data=reference_data,
            claude_client=claude_client,
            output_dir=output_dir,
            limit=limit,
            logger=logger,
        )
        return

    all_extractions = []
    all_enriched_profiles = []
    total_db_writes = 0

    logger.info("Connecting to MariaDB.")
    connection = create_db_connection(config.database)
    try:
        # Auto-detect WordPress mode when SOURCE_TABLE is not configured
        use_wordpress = bool(args.wordpress)
        source_table_label = "wp_posts[noo_resume]"

        if not use_wordpress and not args.offline_json:
            try:
                schema = discover_source_schema(connection, config.database)
                source_table_label = schema.table_name
                logger.info("Using source table %s (plain mode).", schema.table_name)
            except DiscoveryError as exc:
                logger.info("Plain table discovery failed (%s). Auto-switching to --wordpress mode.", exc)
                use_wordpress = True

        if use_wordpress:
            total_profiles = count_wp_profiles(connection)
            logger.info("WordPress mode: %s noo_resume profiles available.", total_profiles)

        remaining = len(profile_ids) if profile_ids else limit
        current_offset = args.offset
        batch_index = 0

        while remaining > 0:
            current_limit = min(batch_size, remaining)
            current_profile_ids: list | None = None
            if profile_ids is not None:
                current_profile_ids = profile_ids[batch_index * batch_size : (batch_index + 1) * batch_size]
                if not current_profile_ids:
                    break
                current_limit = len(current_profile_ids)

            if use_wordpress:
                rows = fetch_wp_rows(
                    connection,
                    limit=current_limit,
                    offset=current_offset if profile_ids is None else 0,
                    profile_ids=current_profile_ids,
                    resume_from_id=args.resume_from_profile_id,
                    end_id=args.end_profile_id,
                )
                if not rows:
                    logger.info("No more profiles fetched; stopping.")
                    break
                extractions = build_wp_extractions(rows, config, logger=logging.getLogger("wp_source"))
                fetched_count = len(rows)
            else:
                profiles = fetch_profiles(
                    connection,
                    schema,
                    limit=current_limit,
                    offset=current_offset if profile_ids is None else 0,
                    profile_ids=current_profile_ids,
                    resume_from_profile_id=args.resume_from_profile_id,
                    end_profile_id=args.end_profile_id,
                )
                if not profiles:
                    logger.info("No more profiles fetched; stopping.")
                    break
                extractions = parse_profiles(profiles, config, logger=logging.getLogger("parser"))
                fetched_count = len(profiles)

            enriched_profiles = enrich_profiles(
                claude_client,
                extractions,
                claude_batch_size,
                logger=logging.getLogger("enrichment"),
            )

            empty_profiles = [
                {"profile_id": extraction.profile.profile_id, "positions": []}
                for extraction in extractions
                if not extraction.positions
            ]
            enriched_profiles.extend(empty_profiles)
            enriched_profiles.sort(key=lambda p: str(p["profile_id"]))

            batch_label = f"batch_{batch_index + 1:04d}"
            write_json_file(output_dir / f"{batch_label}_parsed.json", serialize_extractions(extractions))
            write_json_file(output_dir / f"{batch_label}_enriched.json", enriched_profiles)

            if args.write_db and not args.dry_run:
                db_writes = write_enriched_positions(
                    connection,
                    enriched_profiles,
                    target_table=args.target_table,
                    source_table=source_table_label,
                    model_name=config.anthropic.model,
                )
                total_db_writes += db_writes
                logger.info("Wrote %s enriched rows to %s.", db_writes, args.target_table)

            all_extractions.extend(extractions)
            all_enriched_profiles.extend(enriched_profiles)

            remaining -= fetched_count if profile_ids is None else len(current_profile_ids or [])
            current_offset += fetched_count
            batch_index += 1

            if profile_ids is not None and batch_index * batch_size >= len(profile_ids):
                break

        summary = evaluate_quality(all_extractions, all_enriched_profiles, reference_data)
        summary_payload = {
            "generated_at": utc_timestamp(),
            "source_table": source_table_label,
            "write_db": args.write_db and not args.dry_run,
            "target_table": args.target_table,
            "db_rows_written": total_db_writes,
            "summary": summary.__dict__,
        }
        write_json_file(output_dir / "run_summary.json", summary_payload)
        logger.info("Run summary: %s", summary_payload)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
