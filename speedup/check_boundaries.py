"""Run the CPU-only bench_compare validator on dense events at size cutoffs."""
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile


def generate(path, n, rng):
    with path.open("wb") as stream:
        stream.write(struct.pack("ii", 24, n))
        for i in range(24):
            for _ in range(n):
                y = (i % 3 - 1) * 11.0 + rng.uniform(-0.12, 0.12)
                phi = (i % 2) * math.pi + rng.uniform(-0.12, 0.12)
                pt = 0.2 + rng.expovariate(1)
                stream.write(struct.pack("dddd", pt * math.cos(phi), pt * math.sin(phi),
                                         pt * math.sinh(y), pt * math.cosh(y)))


def main(binary):
    rng = random.Random(99001)
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for n in (63, 64, 65, 127, 128, 129, 299, 300, 301, 699, 700, 701, 1023, 1024, 1025, 1093, 1094, 1500, 1999, 2000, 2001):
            path = Path(tmp) / f"edge{n}.bin"
            generate(path, n, rng)
            paths.append(path)
        result = subprocess.run([binary, "1", *paths], check=True, text=True,
                                stdout=subprocess.PIPE)
        rows = result.stdout.splitlines()
        if len(rows) != 1 + 2 * len(paths) or not rows[0].endswith("max_relative_error"):
            raise RuntimeError("incomplete validation output")
        print("N R events max_relative_error")
        for row in rows[1:]:
            fields = row.split()
            print(*fields[:3], fields[-1])


if __name__ == "__main__":
    main(sys.argv[1])
