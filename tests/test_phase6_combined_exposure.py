import duckdb

from scripts.phase6_combined_exposure import (
    BASELINE, PROVISIONAL_HISTORY_START, baseline_query, exposure_query,
)


def test_provisional_history_and_exact_eligibility_boundaries():
    with duckdb.connect() as db:
        db.execute("""
          SET TimeZone='UTC';
          CREATE TABLE events(customer_id VARCHAR, ts TIMESTAMPTZ, event_name VARCHAR, ed_id VARCHAR);
          INSERT INTO events VALUES
            ('eligible','2021-02-10 23:59:59+00','place_order_phone','18'),
            ('eligible','2021-02-11 00:00:00+00','catalog_(mail)','21'),
            ('eligible','2021-12-13 00:00:00+00','browse_products','4'),
            ('eligible','2022-02-11 00:00:00+00','place_order_web','7'),
            ('eligible','2022-02-11 00:00:00+00','promotion_created','1'),
            ('too_recent','2021-12-13 00:00:00.000001+00','browse_products','4'),
            ('no_prior','2022-02-11 00:00:00+00','view_cart','5');
        """)
        rows = db.execute(baseline_query(BASELINE, PROVISIONAL_HISTORY_START)).fetchall()
    assert len(rows) == 1
    row = rows[0]
    assert row[:6] == ("eligible", 60., 1, 0, 1, 0)
    assert 365 < row[6] < 366


def test_two_exposure_boundaries_and_raw_multiplicity():
    with duckdb.connect() as db:
        db.execute("""
          CREATE TABLE events(customer_id VARCHAR, ts TIMESTAMPTZ, event_name VARCHAR, ed_id VARCHAR);
          INSERT INTO events VALUES
            ('both','2022-02-11 00:00:00+00','promotion_created','1'),
            ('both','2022-02-11 23:59:59.999999+00','promotion_created','1'),
            ('both','2022-02-12 00:00:00+00','promotion_created','1'),
            ('both','2022-02-14 00:00:00+00','catalog_(mail)','21'),
            ('both','2022-02-14 00:00:00.000001+00','catalog_(mail)','21'),
            ('promo','2022-02-11 20:00:00+00','promotion_created','1'),
            ('promo','2022-02-14 00:00:00+00','catalog_(mail)','24'),
            ('catalog','2022-02-14 00:00:00+00','catalog_(mail)','21'),
            ('neither','2022-02-10 23:59:59.999999+00','promotion_created','1');
        """)
        rows = db.execute(exposure_query() + " ORDER BY customer_id").fetchall()
    assert rows == [("both", 2, 1), ("catalog", 0, 1), ("promo", 1, 0)]
