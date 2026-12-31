"""Summarize a complete seven-method benchmark against the Round 6 machine."""
import csv
import math
from pathlib import Path
import sys


def read(path):
    with path.open() as stream:
        data = list(csv.DictReader(stream, delimiter=" "))
    cases = {(int(row["N"]), float(row["R"])): row for row in data}
    expected = {(n, r) for n in (50, 100, 200, 500, 1000, 2000, 5000) for r in (0.4, 0.8)}
    if len(data) != 14 or cases.keys() != expected:
        raise ValueError(f"Incomplete benchmark in {path}")
    for row in data:
        if not 0 <= float(row["max_relative_error"]) <= 2.2e-16:
            raise ValueError("Momentum tolerance exceeded")
    return cases


def mean(values):
    return math.exp(sum(math.log(x) for x in values) / len(values))


def main(out):
    base = read(Path(__file__).parent / "results/round6/compare.txt")
    run = read(out / "compare.txt")
    if (out / "input-warning.txt").exists():
        print((out / "input-warning.txt").read_text().strip())
    else:
        print("Input hashes match the GTX 960 run.")
    print("Geometric mean throughput ratios over 14 cases. Higher is faster.")
    print("Engine        vs local FastJet    vs same engine on i3-10100F / GTX 960")
    for name in ("FastJet", "CPU", "GPU", "hybrid"):
        key = name + "_us"
        local = mean([float(r["FastJet_us"]) / float(r[key]) for r in run.values()])
        previous = mean([float(base[k][key]) / float(run[k][key]) for k in run])
        print(f"{name:10} {local:15.3f}x {previous:16.3f}x")
    print("Maximum relative momentum error:", max(float(r["max_relative_error"]) for r in run.values()))
    with (out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["particles", "radius", "engine", "local_us", "baseline_us", "throughput_ratio"])
        for (n, radius), row in run.items():
            for name in ("FastJet", "CPU", "GPU", "hybrid"):
                key = name + "_us"
                old = float(base[n, radius][key])
                current = float(row[key])
                writer.writerow([n, radius, name, current, old, old / current])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
