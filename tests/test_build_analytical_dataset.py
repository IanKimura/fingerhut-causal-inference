import duckdb
import pytest

from scripts.build_analytical_dataset import construction_query
from scripts.phase6_audit import eligibility_query


@pytest.mark.parametrize(("rows", "expected"), [
    ([("2022-02-14 00:00:00+00", "browse_products")], 0),
    ([("2022-02-14 00:00:00.000001+00", "view_cart")], 1),
    ([("2022-02-28 00:00:00+00", "add_to_cart")], 1),
    ([("2022-02-28 00:00:00.000001+00", "begin_checkout")], 0),
    ([("2022-02-21 00:00:00+00", "promotion_created")], 0),
    ([("2022-02-15 00:00:00+00", "place_order_web"),
      ("2022-02-16 00:00:00+00", "place_order_phone"),
      ("2022-02-16 00:00:00+00", "place_order_phone")], 1),
    ([], 0),
])
def test_outcome_boundaries_and_no_pretreatment_leakage(rows, expected):
    with duckdb.connect() as db:
        db.execute("SET TimeZone='UTC'")
        db.execute("""
            CREATE TABLE events(customer_id VARCHAR, ts TIMESTAMPTZ, event_name VARCHAR, ed_id VARCHAR);
            INSERT INTO events VALUES
              ('synthetic', '2021-12-16 00:00:00+00', 'place_order_web', '7'),
              ('synthetic', '2022-02-14 00:00:00+00', 'catalog_(mail)', '21'),
              ('ineligible', '2022-02-15 00:00:00+00', 'browse_products', '4');
        """)
        for timestamp, label in rows:
            db.execute("INSERT INTO events VALUES ('synthetic', ?, ?, 'synthetic_code')", [timestamp, label])
        db.execute(f"CREATE TEMP TABLE eligible AS {eligibility_query()}")
        actual = db.execute(construction_query()).fetchall()
    assert actual == [("synthetic", 1, expected, 60.0, 1, 1, 0, 0, 60.0)]
