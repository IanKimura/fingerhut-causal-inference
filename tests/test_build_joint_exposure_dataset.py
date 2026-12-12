import duckdb

from scripts.build_joint_exposure_dataset import JOINT_SCHEMA, classify_query, concordant_query


def test_joint_population_retains_only_concordant_sequences_and_has_no_outcome():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE baseline AS SELECT customer_id, 60.0::DOUBLE AS shopping_recency,
                1::BIGINT AS shopping_frequency, 0::BIGINT AS purchase_count, 0::BIGINT AS catalog_count,
                0::BIGINT AS promotion_count, 100.0::DOUBLE AS observed_tenure
            FROM (VALUES ('both'), ('neither'), ('promotion'), ('catalog')) t(customer_id);
            CREATE TABLE exposures AS SELECT * FROM (VALUES
                ('both', 2, 1), ('promotion', 1, 0), ('catalog', 0, 3), ('ineligible', 1, 1)
            ) t(customer_id,feb11_promos,feb14_catalogs);
        """)
        db.execute("CREATE TEMP TABLE classified AS " + classify_query())
        assert db.execute("SELECT count(*) FROM classified").fetchone() == (4,)
        query = concordant_query()
        assert db.execute(f"SELECT customer_id,promotion_exposure,catalog_exposure,treatment FROM ({query}) ORDER BY 1").fetchall() == [
            ("both", 1, 1, 1), ("neither", 0, 0, 0)
        ]
        assert [(r[0],r[1]) for r in db.execute("DESCRIBE (" + query + ")").fetchall()] == JOINT_SCHEMA
