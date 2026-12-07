"""Independently validate Q5 semantics and saved experiment coverage."""
import csv
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.database import extract

# Separately written from sql/q5_join.sql: retain the original Q5 GROUP BY.
GROUPED_Q5 = """
SELECT n_name,
       SUM(CAST(ROUND(l_extendedprice*100) AS INTEGER)
           * (100-CAST(ROUND(l_discount*100) AS INTEGER))) AS revenue_units,
       COUNT(*)
FROM customer, orders, lineitem, supplier, nation, region
WHERE c_custkey=o_custkey AND l_orderkey=o_orderkey
  AND l_suppkey=s_suppkey AND c_nationkey=s_nationkey
  AND s_nationkey=n_nationkey AND n_regionkey=r_regionkey
  AND r_name=:region AND o_orderdate>=:start_date AND o_orderdate<:end_date
GROUP BY n_name ORDER BY revenue_units DESC
"""


def main():
    output = ROOT / "results/q5"
    config = json.loads((output / "config.json").read_text())
    metadata = json.loads((output / "metadata.json").read_text())
    summaries = list(csv.DictReader((output / "summary.csv").open()))
    draws = list(csv.DictReader((output / "draws.csv").open()))
    lp = list(csv.DictReader((output / "lp_optima.csv").open()))
    checks = []
    for entry in metadata:
        sf = entry["scale_factor"]
        path = ROOT / "data" / ("sf_" + format(sf, "g")) / "tpch.sqlite"
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        grouped = connection.execute(GROUPED_Q5, config["query"]).fetchall()
        data, info = extract(connection, config["query"])
        assert sum(x[1] for x in grouped) == info["true_answer_units"]
        assert sum(x[2] for x in grouped) == info["join_rows"]
        assert info["true_answer_units"] == entry["true_answer_units"]
        # Explicit FK completion must not change either rows or revenue.
        sql = (ROOT / "sql/q5_join.sql").read_text()
        completed = sql.replace("WHERE c.c_nationkey", """
JOIN partsupp ps ON ps.ps_partkey=l.l_partkey AND ps.ps_suppkey=l.l_suppkey
JOIN part p ON p.p_partkey=ps.ps_partkey
WHERE c.c_nationkey""")
        completed_rows = connection.execute(completed, config["query"]).fetchall()
        original_rows = connection.execute(sql, config["query"]).fetchall()
        assert completed_rows == original_rows
        connection.close()
        grid = [r for r in lp if float(r["scale_factor"]) == sf]
        assert [float(r["tau_dollars"]) for r in grid] == [2**j for j in range(1, 27)]
        assert all(float(r["max_violation"]) <= 1e-5 for r in grid)
        cells = 0
        for epsilon in config["epsilons"]:
            for mechanism in ["R2T-LP", "Laplace", "Fixed-LP"]:
                select = lambda r: (float(r["scale_factor"]) == sf
                                    and float(r["epsilon"]) == epsilon
                                    and r["mechanism"] == mechanism)
                cell = [r for r in draws if select(r)]
                summary = [r for r in summaries if select(r)]
                assert len(cell) == config["repetitions"] and len(summary) == 1
                assert sorted(int(r["repetition"]) for r in cell) == list(range(config["repetitions"]))
                errors = [abs(float(r["output_dollars"])-data.true_answer) for r in cell]
                assert abs(sum(errors)/len(errors)-float(summary[0]["mean_absolute_error"])) < 1e-5
                cells += 1
        checks.append(dict(scale_factor=sf, original_grouped_q5_sum_matches=True,
                           explicit_fk_completion_matches=True, join_rows=info["join_rows"],
                           original_nation_groups=len(grouped), lp_thresholds=len(grid),
                           checked_experiment_cells=cells,
                           raw_draws=cells*config["repetitions"]))
        print(f"SF={sf:g}: original Q5, FK completion, LP grid and all raw runs verified", flush=True)
    (output / "requirements_audit.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
