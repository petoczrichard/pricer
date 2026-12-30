"""Report retained risk protocol 1 samples without dropping outliers."""

import json
from pathlib import Path
import sys

import numpy as np


directory = Path(sys.argv[1])


def read(name):
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))


def spread(values):
    return f"{np.median(values):.4g} ({min(values):.4g}–{max(values):.4g})"


def table(header):
    print()
    print("|", header, "|")
    print("|" + " --- |" * (header.count("|") + 1))


def comparison():
    print("## Matched pricing")
    table("Metric | 0.1 median (range) | 0.2 median (range) | Paired change %, median (range) | Pairs over 5%")
    pairs = [
        (read(f"{i}-baseline"), read(f"{i}-candidate"))
        for i in range(1, 6)
    ]
    for before, after in pairs:
        assert before["source"] == "fb17d6f"
        assert after["source"] == pairs[0][1]["source"]
        for key in ("host", "cpu", "python", "numpy", "compiler", "fp", "openmp", "threads"):
            assert before[key] == after[key] == pairs[0][0][key]

    for metric, percentile, scale in (
        ("scalar", 99, 1),
        ("batch", 50, 1e6),
        ("mc", 50, 1e6),
    ):
        measurements = np.array([
            [np.percentile(run[metric + "_ns"], percentile) / scale for run in pair]
            for pair in pairs
        ])
        before, after = measurements.T
        changes = 100 * (after / before - 1)
        unit = "ns" if scale == 1 else "ms"
        print(
            f"| {metric} p{percentile} ({unit}) | {spread(before)} | {spread(after)} "
            f"| {spread(changes)} | {sum(changes > 5)}/5 |"
        )


def throughput(data):
    print("\n## Risk performance")
    for key in ("scalar_risk_ns", "scalar_iv_ns"):
        median, p99 = np.percentile(data[key], [50, 99])
        print(f"\n{key} median {median:g} ns, p99 {p99:g} ns.")
    print(f"\nPeak process working set {data['peak_bytes'] / 2**20:.1f} MiB.")
    table("Workload | Median ms (range) | Millions/s | Speedup vs 1 worker")
    samples = data["batch_ns"]
    for name, durations in samples.items():
        iv = name.startswith("iv_")
        ms = np.array(durations) / 1e6
        rate = (100 if iv else 1000) / np.median(ms)
        serial = name.rsplit("_", 1)[0] + "_1"
        speedup = "—" if iv else f"{np.median(samples[serial]) / np.median(durations):.2f}×"
        print(f"| {name} | {spread(ms)} | {rate:.3f} | {speedup} |")

    print("\n## Solver grid")
    table("Solver | Converged / 20 | Median evaluations, all | Flagged | Worst IV error, unflagged successes | Worst residual, successes")
    for name, rows in data["grid"].items():
        ok = [r for r in rows if r["iv"] is not None]
        flagged = sum(r["poorly_conditioned"] for r in rows)
        evaluations = np.median([r["evaluations"] for r in rows])
        error = max(abs(r["iv"] - 0.3) for r in ok if not r["poorly_conditioned"])
        residual = max(abs(r["residual"]) for r in ok)
        print(
            f"| {name} | {len(ok)} | {evaluations:g} | {flagged} "
            f"| {error:.3g} | {residual:.3g} |"
        )


def differences(data):
    print("\n## Absolute derivative errors")
    table("Relative step or method | Delta | Gamma")
    for step, errors in data["bump_errors"].items():
        label = f"1e-{step}" if step.isdigit() else step
        if isinstance(errors, str):
            print(f"| {label} | {errors} | — |")
        else:
            gamma = f"{errors['gamma']:.3g}" if "gamma" in errors else "—"
            print(f"| {label} | {errors['delta']:.3g} | {gamma} |")


def statistics(data):
    print("\n## Simulation, 30 independent seeds per row")
    print("\nSE is the mean reported standard error. SD is the sample standard deviation.")
    print("Coverage counts intervals containing the analytical value.")
    print("Cost is MSE × median seconds. Smaller is better.")
    for name, truth in data["reference"].items():
        print(f"\n### {name.title()} (reference {truth:.10g})")
        table("Method and paths | Bias | RMSE | SD | SE | Coverage / 30 | Median ms | Cost")
        for label, rows in data["simulation"].items():
            if name not in rows[0]:
                continue
            errors = np.array([row[name] - truth for row in rows])
            se = np.array([row[name + "_se"] for row in rows])
            mse = np.mean(errors**2)
            sd = np.std(errors, ddof=1)
            covered = np.sum(np.abs(errors) <= 1.959964 * se)
            seconds = np.median([row["ns"] for row in rows]) / 1e9
            print(
                f"| {label} | {errors.mean():.3g} | {np.sqrt(mse):.3g} | {sd:.3g} "
                f"| {se.mean():.3g} | {covered} | {seconds * 1000:.3g} | {mse * seconds:.3g} |"
            )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    comparison()
    if (directory / "study.json").exists():
        data = read("study")
        assert data["source"] == read("1-candidate")["source"]
        throughput(data)
        differences(data)
        statistics(data)
        supplement = directory / "off-midpoint.json"
        if supplement.exists():
            extra = read("off-midpoint")
            assert extra["source"] == data["source"]
            print("\n## Off-midpoint solver grid")
            table("Method | Median ms (range) | Converged / 20 | Unflagged successes | Worst IV error on those successes")
            for name, rows in extra["grid"].items():
                successful = [r for r in rows if r["iv"] is not None]
                reliable = [r for r in successful if not r["poorly_conditioned"]]
                error = max(abs(r["iv"] - 0.317) for r in reliable)
                ms = np.array(extra["batch_ns"][name]) / 1e6
                print(
                    f"| {name} | {spread(ms)} | {len(successful)} "
                    f"| {len(reliable)} | {error:.3g} |"
                )
