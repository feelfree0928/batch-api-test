"""One-time inspector: show full taetigkeiten for one profile with data."""
from config import load_config
from enricher import create_db_connection

config = load_config()
conn = create_db_connection(config.database)
with conn.cursor() as c:
    # Find a profile that actually has taetigkeiten data
    c.execute("""
        SELECT p.ID, pm.meta_value
        FROM wp_posts p
        JOIN wp_postmeta pm ON pm.post_id = p.ID
        WHERE p.post_type = 'noo_resume'
          AND p.post_status != 'trash'
          AND pm.meta_key = '_noo_resume_field__taetigkeiten'
          AND pm.meta_value LIKE 'a:%'
          AND LENGTH(pm.meta_value) > 100
        ORDER BY p.ID
        LIMIT 5
    """)
    rows = c.fetchall()
    for row in rows:
        print(f"\n=== Profile ID {row['ID']} ===")
        print(row["meta_value"][:2000])
conn.close()
