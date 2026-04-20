"""Quick parse test: fetch 3 WordPress profiles and show extracted positions (no Claude)."""
import json
from config import load_config
from enricher import create_db_connection
from wp_source import fetch_wp_rows, build_wp_extractions

config = load_config()
conn = create_db_connection(config.database)

rows = fetch_wp_rows(conn, limit=15, offset=27000)
extractions = build_wp_extractions(rows, config)
conn.close()

for ext in extractions:
    print(f"\n=== Profile {ext.profile.profile_id} "
          f"| {len(ext.positions)} recent positions "
          f"| skipped_old={ext.skipped_old_positions} "
          f"| skipped_undated={ext.skipped_undated_positions}")
    for pos in ext.positions:
        print(f"  [{pos.start_date} – {pos.end_date or 'heute'}] "
              f"{pos.source_title!r} @ {pos.source_employer!r}  "
              f"current={pos.is_current}")
