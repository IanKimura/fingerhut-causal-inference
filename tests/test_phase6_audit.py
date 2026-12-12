import duckdb

from scripts.phase6_audit import DAY_US, duplicate_query, eligibility_query


def test_eligibility_boundaries_and_covariates():
    with duckdb.connect() as db:
        db.execute("SET TimeZone='UTC'")
        db.execute("""
            CREATE TABLE events(customer_id VARCHAR, ts TIMESTAMPTZ, event_name VARCHAR, ed_id VARCHAR);
            INSERT INTO events VALUES
              ('eligible', '2021-02-13 23:59:59+00', 'place_order_web', '7'),
              ('eligible', '2021-02-14 00:00:00+00', 'catalog_(mail)', '21'),
              ('eligible', '2021-02-14 00:00:00+00', 'place_order_phone', '18'),
              ('eligible', '2021-02-14 00:00:00+00', 'place_order_phone', '18'),
              ('eligible', '2021-02-13 23:59:59+00', 'promotion_created', '1'),
              ('eligible', '2021-02-14 00:00:00+00', 'promotion_created', '1'),
              ('eligible', '2021-12-16 00:00:00+00', 'browse_products', '4'),
              ('eligible', '2022-02-14 00:00:00+00', 'place_order_phone', '18'),
              ('eligible', '2022-02-14 00:00:00+00', 'catalog_(mail)', '21'),
              ('eligible', '2022-02-14 00:00:00+00', 'catalog_(mail)', '21'),
              ('eligible', '2022-02-14 00:00:00+00', 'promotion_created', '1'),
              ('eligible', '2022-02-14 00:00:01+00', 'catalog_(mail)', '21'),
              ('too_recent', '2021-12-16 00:00:00.000001+00', 'browse_products', '4'),
              ('no_prior', '2022-02-14 00:00:00+00', 'browse_products', '4'),
              ('older_shopping', '2021-02-01 00:00:00+00', 'view_cart', '5'),
              ('older_shopping', '2022-02-14 00:00:00+00', 'catalog_(mail)', '24'),
              ('older_shopping', '2022-02-14 00:00:01+00', 'catalog_(mail)', '21');
        """)
        rows = db.execute(eligibility_query() + " ORDER BY customer_id").fetchall()
    assert rows == [
        ("eligible", True, 60 * DAY_US, 2, 2, 1, 1, 365 * DAY_US + 1_000_000),
        ("older_shopping", False, 378 * DAY_US, 0, 0, 0, 0, 378 * DAY_US),
    ]


def test_duplicate_group_rows_and_excess_are_distinct_counts():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE events AS SELECT * FROM (VALUES
                ('c', 1, 'view_cart', 'a'), ('c', 1, 'view_cart', 'a'),
                ('c', 1, 'view_cart', 'b'), ('c', 1, 'browse_products', 'a')
            ) AS t(customer_id, ts, event_name, account_id)
        """)
        keys = ("customer_id", "ts", "event_name")
        assert db.execute(duplicate_query(keys, by_event=True)).fetchall() == [
            ("browse_products", 1, 0, 0, 0), ("view_cart", 3, 1, 2, 3)
        ]
        assert db.execute(duplicate_query((*keys, "account_id"))).fetchone() == (4, 1, 1, 2)
