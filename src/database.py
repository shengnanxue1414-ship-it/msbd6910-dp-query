"""SQLite loading and exact-money Q5 contribution extraction."""
import csv
import os
from decimal import Decimal
from pathlib import Path
import sqlite3
import time

import numpy as np

from src.mechanisms import Contributions

ROOT = Path(__file__).resolve().parents[1]
TABLES = ["region", "nation", "part", "supplier", "partsupp", "customer", "orders", "lineitem"]


def load_database(directory):
    path = directory / "tpch.sqlite"
    if path.exists():
        connection = sqlite3.connect(path)
        if connection.execute("PRAGMA user_version").fetchone()[0] == 1:
            return connection, 0.0
        connection.close()
        raise RuntimeError(f"Incomplete/unrecognized database: {path}")
    start = time.perf_counter()
    connection = sqlite3.connect(path)
    connection.executescript((Path(os.environ.get("TPCH_DBGEN_DIR", str(ROOT / "TPC-H V3.0.1/dbgen"))) / "dss.ddl").read_text())
    for table in TABLES:
        n = len(connection.execute(f"PRAGMA table_info({table})").fetchall())
        with (directory / (table + ".tbl")).open() as stream:
            rows = csv.reader(stream, delimiter="|")
            connection.executemany(
                f"INSERT INTO {table} VALUES ({','.join(['?'] * n)})",
                (row[:-1] for row in rows),
            )
    for table, cols in [("customer", "c_custkey"), ("orders", "o_orderkey"),
                        ("supplier", "s_suppkey"), ("nation", "n_nationkey"),
                        ("region", "r_regionkey"), ("part", "p_partkey"),
                        ("partsupp", "ps_partkey, ps_suppkey"),
                        ("lineitem", "l_orderkey, l_linenumber")]:
        connection.execute(f"CREATE UNIQUE INDEX pk_{table} ON {table}({cols})")
    # Complete foreign-key paths omitted by the written Q5: lineitem→partsupp→part.
    checks = [
        ("nation n LEFT JOIN region r ON n.n_regionkey=r.r_regionkey", "r.r_regionkey"),
        ("customer c LEFT JOIN nation n ON c.c_nationkey=n.n_nationkey", "n.n_nationkey"),
        ("supplier s LEFT JOIN nation n ON s.s_nationkey=n.n_nationkey", "n.n_nationkey"),
        ("orders o LEFT JOIN customer c ON o.o_custkey=c.c_custkey", "c.c_custkey"),
        ("lineitem l LEFT JOIN orders o ON l.l_orderkey=o.o_orderkey", "o.o_orderkey"),
        ("lineitem l LEFT JOIN partsupp p ON l.l_partkey=p.ps_partkey AND l.l_suppkey=p.ps_suppkey", "p.ps_partkey"),
        ("partsupp p LEFT JOIN supplier s ON p.ps_suppkey=s.s_suppkey", "s.s_suppkey"),
        ("partsupp p LEFT JOIN part a ON p.ps_partkey=a.p_partkey", "a.p_partkey"),
    ]
    for join, key in checks:
        if connection.execute(f"SELECT COUNT(*) FROM {join} WHERE {key} IS NULL").fetchone()[0]:
            raise RuntimeError("Foreign-key validation failed: " + join)
    connection.execute("PRAGMA user_version=1")
    connection.commit()
    return connection, time.perf_counter() - start


def extract(connection, params):
    sql = (ROOT / "sql/q5_join.sql").read_text()
    start = time.perf_counter()
    rows = connection.execute(sql, params).fetchall()
    seconds = time.perf_counter() - start
    exact_units = sum(row[4] for row in rows)
    # Independently execute aggregate SQL; never infer the reference only from LP.
    aggregate = connection.execute(
        "SELECT COALESCE(SUM(revenue_units),0) FROM (" + sql + ")", params
    ).fetchone()[0]
    if exact_units != aggregate:
        raise RuntimeError("Contribution sum differs from SQL SUM")
    # Independently check SQLite's scaled money arithmetic against Decimal inputs.
    money_sql = sql.replace(
        "CAST(ROUND(l.l_extendedprice * 100) AS INTEGER)\n"
        "         * (100 - CAST(ROUND(l.l_discount * 100) AS INTEGER)) AS revenue_units",
        "CAST(l.l_extendedprice AS TEXT), CAST(l.l_discount AS TEXT)",
    )
    decimal_sum = sum((Decimal(r[4]) * (1 - Decimal(r[5]))
                       for r in connection.execute(money_sql, params)), Decimal(0))
    if decimal_sum != Decimal(exact_units) / 10000:
        raise RuntimeError("Decimal revenue disagrees with scaled SQL")
    data = Contributions([r[0] for r in rows], [r[1] for r in rows],
                         [r[4] / 10000 for r in rows])
    return data, {"join_seconds": seconds, "join_rows": len(rows),
                  "true_answer_units": exact_units, "true_answer_dollars": exact_units / 10000,
                  "sql_sum_verified": True, "decimal_sum_verified": True}
