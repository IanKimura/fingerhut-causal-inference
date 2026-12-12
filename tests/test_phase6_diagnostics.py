import duckdb
import pytest

from scripts.phase6_audit import DAY_US
from scripts.phase6_diagnostics import distribution_query, repeated_keys_query, smd, tenure_expression


def test_repeated_keys_use_eligible_history_and_preserve_multiplicity():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE eligible AS SELECT 'c' AS customer_id, true AS treated;
            CREATE TABLE events(customer_id VARCHAR, ts TIMESTAMPTZ, event_name VARCHAR, ed_id VARCHAR);
            INSERT INTO events VALUES
            ('c','2021-02-14 00:00:00+00','place_order_web','7'),
            ('c','2021-02-13 19:00:00-05','place_order_web','7'),
            ('c','2021-02-14 00:00:00+00','place_order_phone','18'),
            ('c','2021-02-13 23:59:59+00','place_order_web','7'),
            ('c','2022-02-14 00:00:00+00','catalog_(mail)','21'),
            ('c','2021-03-01 00:00:00+00','catalog_(mail)','24'),
            ('other','2021-03-01 00:00:00+00','promotion_created','1');
        """)
        keys = db.execute(f"SELECT event_name, n, n-1 FROM ({repeated_keys_query()}) ORDER BY 1").fetchall()
    assert keys == [("place_order_phone", 1, 0), ("place_order_web", 2, 1)]


def test_distribution_summary_uses_customer_counts_and_sample_sd():
    with duckdb.connect() as db:
        db.execute("CREATE TABLE eligible AS SELECT * FROM (VALUES (true,0),(true,2),(false,3),(false,5)) t(treated,x)")
        treated, untreated = db.execute(distribution_query("x")).fetchall()
    assert treated == pytest.approx((True, 2, 1, 2**.5, 0, .02, .5, 1, 1.5, 1.98, 2, 1))
    assert untreated[1:3] == (2, 4)


def test_tenure_boundaries_use_unrounded_elapsed_time():
    values = [d * DAY_US + offset for d in (90, 180, 270, 365) for offset in (-1, 0)]
    with duckdb.connect() as db:
        actual = db.execute(f"SELECT {tenure_expression()} FROM unnest(?) t(tenure_us)", [values]).fetchall()
    assert actual == [(0,), (1,), (1,), (2,), (2,), (3,), (3,), (4,)]


def test_smd_sign_and_pooled_variance():
    assert smd(5, 1, 2, 2) == pytest.approx(3 / 2.5**.5)
    assert smd(2, 2, 5, 1) == pytest.approx(-3 / 2.5**.5)
    assert smd(1, 0, 1, 0) is None
