# Methods and interpretation

## Query and adjacency

The query sums `extendedprice * (1 - discount)` over qualifying Q5 line items. ASIA and dates `[1994-01-01, 1995-01-01)` are fixed. SQL returns customer, supplier, order and line-number identifiers with revenue in units of USD 0.0001. Customer and Supplier identifiers occupy separate namespaces.

In the main model, adjacent databases differ in any set of records referring to a single customer or supplier, with foreign-key integrity preserved. Orders, Lineitem and Partsupp are secondary private relations; Nation, Region and Part are public. Public-domain restriction: any protected entity contributes at most USD 2^26 to the scalar query on every allowed database. This is an assumption, not a general TPC-H guarantee or a bound inferred from observed data.

For threshold t, maximize retained revenue subject to each retained line-item value lying between zero and its original weight, and total retained contribution per customer and supplier at most t. A neighboring change affects at most one capacity constraint, yielding sensitivity at most t for the ideal optimum. R2T uses t=2^j, j=1,...,26. Each candidate adds Laplace noise of scale 26t/epsilon and subtracts `(26t/epsilon)*ln(26/beta)`; the output is the maximum of all candidates and zero. Beta=0.1 is a utility failure parameter, not a privacy delta.

The Laplace baseline uses scale 2^26/epsilon. The fixed LP baseline uses t=2^16 and noise scale t/epsilon, with no additional output clamp.

## Shifted Inverse

Only Customer is protected (`l=1`); Supplier is public. Each value is publicly clipped to 2^32 integer money units, total SUM is bounded by 2^50 units, count by 2^24, and per-customer contribution by USD 2^26. None of the supplied synthetic query rows was point-clipped.

For SUM, sort customer totals descending and subtract successive totals to obtain deletion profile g_j. For fixed-k selection, use Algorithm 3 of Fang et al.; a Fenwick tree maintains frequencies of owner counts. Missing kth values are zero. Algorithm 2 shifts by `ceil((2/epsilon)*ln((D+1)/beta))` on public output domain `{0,...,D}`. Constant-score intervals are sampled with mass proportional to interval cardinality times `exp(epsilon*score/2)`, followed by a uniform integer draw. The otherwise region, upper tail, zero and tied breakpoints are included.

MAX is k=1. MIN reflects v to D-v, applies MAX, and reflects back (empty-instance target D). MEDIAN targets the upper median, the ceil(n/2)-th largest (empty target zero). Following the paper's footnote 2, estimate count privately using epsilon/2 and beta/2, choose `max(1,ceil(private_count/2))`, and perform fixed-rank selection with the remaining halves. Computing k directly from private true count would omit necessary privacy accounting.

The matched R2T-Customer baseline caps each customer total separately, which is the exact one-root LP optimum. It is not the dual-root baseline from the main study.

## Evidence and limits

Tests check small optimization references, partial entity-record deletions, exhaustive deletion profiles, directly enumerated output distributions and a composed median distribution on neighbors. Audits independently verify SQL targets and saved error summaries. Passing tests supports implementation correctness; it does not prove exact computational DP for floating-point code.

At SF=1 and epsilon=1, customer-only SUM mean absolute errors are USD 13,101,683.09 for Shifted Inverse and USD 45,698,916.40 for R2T-Customer. These finite-sample results do not establish universal superiority. R2T has frequent zero outputs and rare large positive errors on small datasets; all draws are retained without trimming.

Recorded timings are single local measurements excluding generation/loading. Profile construction and a 200-output median batch are distinct from per-output latency. Seeded generators, floating-point exponentials and LP tolerances make this a numerical research prototype. Publishing true answers, domain diagnostics, profiles or seeds alongside confidential-data results would require separate analysis. Releasing multiple private answers requires cumulative accounting.
