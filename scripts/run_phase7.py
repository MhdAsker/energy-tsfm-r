"""Reproduce the local ECS-10 materialization, forecasts and aggregate publication artifacts."""

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import yaml
from phase7_inputs import CONFIG, ROOT, digest

ZIP_URL = (
    "https://raw.githubusercontent.com/MhdAsker/energy-tsfm-r/phase7-ecs10/"
    "research/phase7/ECS-10_energy_event_benchmark.zip"
)


def extract(archive, directory):
    root = directory.resolve()
    with zipfile.ZipFile(archive) as source:
        if source.testzip() is not None:
            raise ValueError("Invalid ECS-10 archive CRC")
        paths = []
        for item in source.infolist():
            path = PurePosixPath(item.filename)
            resolved = (root / Path(*path.parts)).resolve()
            unix_type = (item.external_attr >> 16) & 0xF000
            if (
                path.is_absolute()
                or not path.parts
                or path.parts[0] != "ecs10"
                or ".." in path.parts
                or any(":" in value or "\\" in value for value in path.parts)
                or unix_type == 0xA000
                or not resolved.is_relative_to(root)
            ):
                raise ValueError(f"Unexpected ECS-10 archive member: {item.filename}")
            paths.append(item)
        if len({item.filename for item in paths}) != len(paths):
            raise ValueError("Duplicate archive members")
        source.extractall(root, paths)


def run(script, *args):
    subprocess.run([sys.executable, "-u", str(script), *args], check=True)


def prepare(use_local):
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    archive = ROOT / "ECS-10_energy_event_benchmark.zip"
    if not archive.exists():
        if use_local:
            raise FileNotFoundError(archive)
        temporary = archive.with_suffix(".tmp")
        with (
            urllib.request.urlopen(ZIP_URL, timeout=60) as response,
            temporary.open("wb") as target,
        ):
            shutil.copyfileobj(response, target)
        if digest(temporary) != cfg["compound_zip_sha256"]:
            raise ValueError("Downloaded ZIP SHA-256 differs from the Phase 7 configuration")
        temporary.replace(archive)
    if digest(archive) != cfg["compound_zip_sha256"]:
        raise ValueError("Local ZIP SHA-256 differs from the Phase 7 configuration")
    extract(archive, ROOT)
    run(
        ROOT / "ecs10/code/materialize.py",
        "--repo",
        ".",
        "--out",
        str(ROOT / "materialized"),
        "--context-length",
        str(cfg["context_quarters"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-zip", action="store_true", help="Require existing ZIP file")
    parser.add_argument("--materialize-only", action="store_true")
    parser.add_argument("--reuse-materialized", action="store_true")
    args = parser.parse_args()
    if args.reuse_materialized and args.materialize_only:
        parser.error("--reuse-materialized and --materialize-only cannot be combined")
    if not args.reuse_materialized:
        prepare(args.local_zip)
    if not args.materialize_only:
        run("scripts/phase7_forecast.py", "core")
        run("scripts/phase7_numeric.py")
        run("scripts/phase7_forecast.py", "analogue")
        run("scripts/phase7_score.py")
        run("scripts/phase7_figures.py")
