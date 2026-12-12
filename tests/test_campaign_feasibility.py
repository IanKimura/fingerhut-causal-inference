import duckdb

from scripts.campaign_feasibility import candidate_counts, marketing_counts


def test_campaign_cutoffs_and_marketing_boundaries():
    with duckdb.connect() as db:
        db.execute("""
            SET TimeZone = 'UTC';
            CREATE TABLE events AS SELECT * FROM (VALUES
                ('mailed','browse_products','4','2021-12-16 00:00:00+00'::TIMESTAMPTZ),
                ('mailed','catalog_(mail)','21','2022-02-14 00:00:00+00'::TIMESTAMPTZ),
                ('mailed','promotion_created','1','2022-02-14 00:00:00+00'::TIMESTAMPTZ),
                ('mailed','promotion_created','1','2022-02-21 00:00:00+00'::TIMESTAMPTZ),
                ('other','browse_products','4','2021-12-15 00:00:00+00'::TIMESTAMPTZ),
                ('other','catalog_(mail)','21','2022-03-14 00:00:00+00'::TIMESTAMPTZ)
            ) t(customer_id,event_name,ed_id,ts)
        """)
        assert candidate_counts(db, "2022-02-14 00:00:00+00")[-1] == (60,2,1,1)
        results = marketing_counts(db, expected_customers=2)
    assert results[0] == (7,True,1,0,1,0,0)
    assert results[1] == (7,False,1,0,0,0,1)
    assert results[7] == (28,False,1,1,0,0,0)
