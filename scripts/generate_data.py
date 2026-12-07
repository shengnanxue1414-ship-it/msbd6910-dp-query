"""Build bundled dbgen without modifying its source, then create TPC-H .tbl files."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def generate(sf):
    if not 0 < sf <= 10:
        raise ValueError("Use 0 < scale factor <= 10 for this local prototype")
    source = Path(os.environ.get("TPCH_DBGEN_DIR", str(ROOT / "TPC-H V3.0.1" / "dbgen"))).expanduser()
    if not (source / "dists.dss").is_file():
        raise FileNotFoundError("Obtain TPC-H V3.0.1 tools and set TPCH_DBGEN_DIR to their dbgen directory; see README.md")
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    binary = build / "dbgen"
    if not binary.exists():
        files = ["build", "driver", "bm_utils", "rnd", "print", "load_stub", "bcd2",
                 "speed_seed", "text", "permute", "rng64"]
        subprocess.run(["cc", "-O2", "-DTPCH", "-DLINUX", "-DORACLE", "-D_POSIX_SOURCE",
                        "-D_FILE_OFFSET_BITS=64", "-Wno-implicit-function-declaration",
                        "-Wno-return-type", "-Wno-incompatible-pointer-types",
                        "-I", str(source), *[str(source / (f + ".c")) for f in files],
                        "-lm", "-o", str(binary)], check=True)
    output = ROOT / "data" / ("sf_" + format(sf, "g"))
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "generation_complete.txt"
    if marker.exists():
        return output
    if list(output.glob("*.tbl")):
        raise RuntimeError("Partial data exists; choose a new directory or inspect it first")
    shutil.copyfile(source / "dists.dss", output / "dists.dss")
    subprocess.run([str(binary), "-s", str(sf)], cwd=output, check=True)
    marker.write_text(f"TPC-H bundled dbgen; scale factor {sf}; default deterministic seeds\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, default=0.01)
    args = parser.parse_args()
    print(generate(args.scale))
