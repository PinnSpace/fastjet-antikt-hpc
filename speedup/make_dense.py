"""Generate a reproducible high-occupancy variant of verify.cc's single core."""
import argparse
import math
from pathlib import Path
import random
import struct


def generate(path, n, events, seed):
    rng = random.Random(seed + n)
    with path.open("wb") as output:
        output.write(struct.pack("ii", events, n))
        for event in range(events):
            # Include cores crossing the azimuthal seam and forward cores.
            phi0 = (0.0, 1.0, math.pi, 5.0)[event % 4]
            y0 = (0.0, -2.0, 1.0, 3.0)[(event // 4) % 4]
            for _ in range(n):
                pt = 0.2 + rng.expovariate(1.0)
                y = y0 + rng.uniform(-0.2, 0.2)
                phi = phi0 + rng.uniform(-0.2, 0.2)
                output.write(struct.pack("dddd", pt * math.cos(phi), pt * math.sin(phi),
                                         pt * math.sinh(y), pt * math.cosh(y)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("sizes", type=int, nargs="+")
    parser.add_argument("--events", type=int, default=16)
    parser.add_argument("--seed", type=int, default=80317)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        generate(args.directory / f"core{size}.bin", size, args.events, args.seed)
