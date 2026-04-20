from config import load_config
from enricher import create_db_connection

config = load_config()
conn = create_db_connection(config.database)
with conn.cursor() as c:
    c.execute("SELECT COUNT(*) AS cnt FROM wp_posts WHERE post_type='noo_resume' AND post_status != 'trash'")
    print("Total noo_resume posts:", c.fetchone()["cnt"])

    c.execute(
        "SELECT ID, post_title, post_status FROM wp_posts "
        "WHERE post_type='noo_resume' AND post_status != 'trash' LIMIT 3"
    )
    posts = c.fetchall()
    for p in posts:
        print()
        print(f"--- POST ID {p['ID']} --- {p['post_title']} | {p['post_status']}")
        c.execute(
            "SELECT meta_key, meta_value FROM wp_postmeta WHERE post_id = %s ORDER BY meta_key",
            (p["ID"],),
        )
        metas = c.fetchall()
        for m in metas:
            val = (m["meta_value"] or "")[:200]
            print(f"  {m['meta_key']}: {val}")

conn.close()
