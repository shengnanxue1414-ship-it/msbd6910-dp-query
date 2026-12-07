-- Q5 adapted to a scalar SUM: remove nation output, GROUP BY and ORDER BY.
-- Keep bag semantics; (orderkey, linenumber) identifies each result.
-- Revenue is exact in units of USD 0.0001 for TPC-H's two-decimal inputs.
SELECT c.c_custkey AS customer_id, s.s_suppkey AS supplier_id,
       l.l_orderkey AS order_id, l.l_linenumber AS line_number,
       CAST(ROUND(l.l_extendedprice * 100) AS INTEGER)
         * (100 - CAST(ROUND(l.l_discount * 100) AS INTEGER)) AS revenue_units
FROM customer c
JOIN orders o ON c.c_custkey = o.o_custkey
JOIN lineitem l ON l.l_orderkey = o.o_orderkey
JOIN supplier s ON l.l_suppkey = s.s_suppkey
JOIN nation n ON s.s_nationkey = n.n_nationkey
JOIN region r ON n.n_regionkey = r.r_regionkey
WHERE c.c_nationkey = s.s_nationkey
  AND r.r_name = :region
  AND o.o_orderdate >= :start_date
  AND o.o_orderdate < :end_date
ORDER BY l.l_orderkey, l.l_linenumber
