import duckdb
import numpy as np
import pytest

from scripts.phase6_joint_estimation import outcome_query, rates, refit_bootstrap
from scripts.phase6_propensity import fit_logistic


def test_outcome_preserves_population_and_enforces_both_boundaries():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE blinded AS SELECT * FROM (VALUES
                ('baseline',1),('inside',1),('endpoint',0),('after',0),('nonshop',0),('noevent',0)
            ) t(customer_id,treatment);
            CREATE TABLE events(customer_id VARCHAR,ts TIMESTAMPTZ,event_name VARCHAR);
            INSERT INTO events VALUES
                ('baseline','2022-02-14 00:00:00+00','browse_products'),
                ('inside','2022-02-14 00:00:00.000001+00','view_cart'),
                ('inside','2022-02-16 00:00:00+00','add_to_cart'),
                ('endpoint','2022-02-28 00:00:00+00','begin_checkout'),
                ('after','2022-02-28 00:00:00.000001+00','place_order_web'),
                ('nonshop','2022-02-15 00:00:00+00','promotion_created'),
                ('ineligible','2022-02-15 00:00:00+00','place_order_phone');
        """)
        result = db.execute(f"SELECT customer_id,outcome FROM ({outcome_query()}) ORDER BY customer_id").fetchall()
    assert result == [('after',0),('baseline',0),('endpoint',1),('inside',1),('noevent',0),('nonshop',0)]


def test_normalized_ett_rates_and_multiplicity():
    treated = np.array([True,True,False,False])
    outcome = np.array([1,0,0,1])
    assert rates(treated,outcome,np.array([1.,1.,3.,1.])) == pytest.approx((.5,.25,.25))
    assert rates(treated,outcome,np.array([2.,1.,3.,1.])) == pytest.approx((2/3,.25,2/3-.25))


def test_frequency_weighted_bootstrap_refit_matches_physically_repeated_rows():
    x = np.column_stack((np.ones(8), np.repeat([0.,1.],4)))
    treated = np.array([True, False, False, False, True, True, True, False])
    counts = np.array([4,2,0,1,1,1,2,3])
    beta, *_ = fit_logistic(x,treated)
    refitted, *_ = refit_bootstrap(x,treated,counts,beta)
    expanded, *_ = fit_logistic(np.repeat(x,counts,axis=0), np.repeat(treated,counts))
    assert refitted == pytest.approx(expanded,abs=1e-8)
