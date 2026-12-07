"""Reproduce scalar Q5, LP optima, epsilon sweeps, tables and figures."""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy
from src.database import extract, load_database
from src.mechanisms import check_domain, sample_r2t, thresholds, truncate_lp
from scripts.generate_data import generate


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(config, scales, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    metadata, lp_rows, draws, summary = [], [], [], []
    taus = thresholds(config["delta_bound_dollars"])
    for sf in scales:
        print(f"SF={sf}: generating/loading", flush=True)
        directory = generate(sf)
        connection, load_seconds = load_database(directory)
        data, info = extract(connection, config["query"])
        counts = {t: connection.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ["customer", "supplier", "orders", "lineitem"]}
        connection.close()
        check_domain(data, config["delta_bound_dollars"])
        info.update(scale_factor=sf, load_seconds=load_seconds, base_row_counts=counts,
                    private_entities=data.incidence.shape[0],
                    max_entity_contribution=float(max(data.entity_totals, default=0)))
        optima = []
        for tau in taus:
            optimum, diagnostics = truncate_lp(data, float(tau))
            optima.append(optimum)
            lp_rows.append(dict(scale_factor=sf, tau_dollars=float(tau),
                                optimum_dollars=optimum, **diagnostics))
        if np.any(np.diff(optima) < -1e-4) or not np.isclose(optima[-1], data.true_answer):
            raise RuntimeError("LP monotonicity or large-threshold recovery failed")
        fixed, fixed_info = truncate_lp(data, config["fixed_tau_dollars"])
        info["lp_grid_seconds"] = sum(x["seconds"] for x in lp_rows if x["scale_factor"] == sf)
        info["fixed_lp_seconds"] = fixed_info["seconds"]
        info["large_tau_recovery_verified"] = True
        info["per_epsilon_sampling_seconds"] = {}
        for epsilon in config["epsilons"]:
            # Independent reproducible streams for every SF, epsilon and mechanism.
            streams = np.random.SeedSequence([config["seed"], int(round(sf * 1000000)),
                                              int(round(epsilon * 1000000))]).spawn(3)
            n = config["repetitions"]
            start = time.perf_counter()
            samples = {
                "R2T-LP": sample_r2t(optima, taus, epsilon, config["beta"],
                                       np.random.default_rng(streams[0]), n),
                "Laplace": data.true_answer + np.random.default_rng(streams[1]).laplace(
                    0, config["delta_bound_dollars"] / epsilon, n),
                "Fixed-LP": fixed + np.random.default_rng(streams[2]).laplace(
                    0, config["fixed_tau_dollars"] / epsilon, n),
            }
            info["per_epsilon_sampling_seconds"][str(epsilon)] = time.perf_counter() - start
            for mechanism, values in samples.items():
                error = np.abs(values - data.true_answer)
                summary.append(dict(scale_factor=sf, epsilon=epsilon, mechanism=mechanism,
                                    true_answer=data.true_answer, mean_absolute_error=float(error.mean()),
                                    median_absolute_error=float(np.median(error)),
                                    p10_absolute_error=float(np.quantile(error, .1)),
                                    p90_absolute_error=float(np.quantile(error, .9)),
                                    mean_signed_error=float((values - data.true_answer).mean()),
                                    zero_fraction=float(np.mean(values == 0)), repetitions=n))
                draws.extend(dict(scale_factor=sf, epsilon=epsilon, mechanism=mechanism,
                                  repetition=i, output_dollars=float(value),
                                  absolute_error_dollars=float(error[i]))
                             for i, value in enumerate(values))
        metadata.append(info)
        print(f"SF={sf}: {len(data.weights)} join rows; exact SUM=${data.true_answer:,.4f}; "
              f"LP grid {info['lp_grid_seconds']:.3f}s", flush=True)
        # Save completed scales before proceeding to the next one.
        write_csv(output / "lp_optima.csv", lp_rows)
        write_csv(output / "draws.csv", draws)
        write_csv(output / "summary.csv", summary)
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (output / "environment.json").write_text(json.dumps(
        dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
             scipy=scipy.__version__), indent=2))
    plot(output, summary, metadata)


def plot(output, summary, metadata):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scales = [x["scale_factor"] for x in metadata]
    fig, axes = plt.subplots(1, len(scales), figsize=(5 * len(scales), 4.6), squeeze=False)
    for sf, ax in zip(scales, axes[0]):
        for name in ["R2T-LP", "Laplace", "Fixed-LP"]:
            rows = [r for r in summary if r["scale_factor"] == sf and r["mechanism"] == name]
            x = [r["epsilon"] for r in rows]
            ax.plot(x, [r["mean_absolute_error"] for r in rows], "o-", label=name)
            ax.fill_between(x, [r["p10_absolute_error"] for r in rows],
                            [r["p90_absolute_error"] for r in rows], alpha=.12)
        ax.axhline(next(r["true_answer"] for r in summary if r["scale_factor"] == sf),
                   color="gray", linestyle=":", label="Error of output 0")
        ax.set(xscale="log", yscale="log", xlabel="Privacy budget epsilon",
               ylabel="Absolute error (USD)", title=f"Scalar TPC-H Q5, SF={sf:g}")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle("Mean absolute error; shading = 10th–90th percentiles of individual runs")
    fig.tight_layout()
    fig.savefig(output / "error_vs_epsilon.png", dpi=180)
    fig.savefig(output / "error_vs_epsilon.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, len(scales), figsize=(5 * len(scales), 4.6), squeeze=False)
    for sf, ax in zip(scales, axes[0]):
        for name in ["R2T-LP", "Laplace", "Fixed-LP"]:
            rows = [r for r in summary if r["scale_factor"] == sf and r["mechanism"] == name]
            ax.plot([r["epsilon"] for r in rows],
                    [r["median_absolute_error"] for r in rows], "o-", label=name)
        ax.set(xscale="log", yscale="log", xlabel="Privacy budget epsilon",
               ylabel="Median absolute error (USD)", title=f"Scalar Q5, SF={sf:g}")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle("Median errors complement means; inspect raw runs for rare large overshoots")
    fig.tight_layout()
    fig.savefig(output / "median_error_vs_epsilon.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(scales, [r["join_seconds"] for r in metadata], "o-", label="Join extraction")
    ax.plot(scales, [r["lp_grid_seconds"] for r in metadata], "s-", label="All R2T LPs")
    ax.set(xscale="log", yscale="log", xlabel="TPC-H scale factor", ylabel="Seconds",
           title="Local timings (single measurement; data loading excluded)")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output / "runtime.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.json")
    parser.add_argument("--scales", type=float, nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT / "results/q5")
    args = parser.parse_args()
    configuration = json.loads(args.config.read_text())
    if args.scales:
        configuration["scale_factors"] = args.scales
    run(configuration, configuration["scale_factors"], args.output)
