"""Run protocol 1 pricing comparisons from the repository root."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def fingerprint():
    files = [
        Path("CMakeLists.txt"),
        Path("pyproject.toml"),
        Path("stubs/CMakeLists.txt"),
    ]
    for directory in ("cpp", "bindings"):
        files.extend(
            path for path in Path(directory).rglob("*")
            if path.suffix in {".hpp", ".cpp", ".py"}
        )

    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def measure(directory, label):
    package = Path(directory).resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([
        str(package),
        str(Path(sys.prefix) / "Lib/site-packages"),
    ])
    # Bypass editable-install import hooks and check both actual module paths.
    bootstrap = """
import pathlib
import runpy
import sys
import pricer

root = pathlib.Path(sys.argv.pop(1))
for module in (pricer, pricer._native):
    assert pathlib.Path(module.__file__).resolve().is_relative_to(root)
assert hasattr(pricer, "Measure") == (sys.argv[1] != "fb17d6f")
runpy.run_path("benchmarks/european/run.py", run_name="__main__")
"""
    data = subprocess.check_output(
        args=[
            sys.executable,
            "-S",
            "-c",
            bootstrap,
            str(package),
            label,
        ],
        env=env,
        text=True,
    )
    return json.loads(data)


if __name__ == "__main__":
    builds = {
        "baseline": ("build/v01/python/Release", "fb17d6f"),
        "candidate": ("build/v02/python/Release", fingerprint()),
    }
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=False)

    for number in range(1, 6):
        order = list(builds)
        if number % 2 == 0:
            order.reverse()

        for name in order:
            sample = measure(*builds[name])
            filename = output / f"{number}-{name}.json"
            filename.write_text(json.dumps(sample), encoding="utf-8")
            print(filename, flush=True)
