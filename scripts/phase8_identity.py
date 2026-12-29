"""Freeze the implementation, registered parent and private local model identities."""

import json
from importlib.metadata import version
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

from energy_tsfm_r.prospective.ledger import canonical, file_hash, fingerprint, iso, now, utc

CONFIG = Path("configs/experiments/phase_8/prospective.yaml")
LOCK = Path("results/phase8/registration.json")
ROOT = Path("artifacts/phase8")
PARENT = Path("results/phase6/prospective-lock.json")
PROTOCOL = Path("docs/PROSPECTIVE_EVALUATION_PROTOCOL.md")
PARENT_CONFIG = Path("configs/experiments/phase_6/steering.yaml")
LEGACY_BASE = Path("artifacts/phase5a/phase5b-baseline.json")
IMPLEMENTATION = (
    "scripts/phase8_models.py",
    "scripts/phase8_identity.py",
    "scripts/run_phase8.py",
    "scripts/phase8_score.py",
    "scripts/phase6_native.py",
    "scripts/phase3_data.py",
    "src/energy_tsfm_r/prospective/ledger.py",
    "src/energy_tsfm_r/prospective/evidence.py",
    "src/energy_tsfm_r/prospective/sources.py",
    "src/energy_tsfm_r/data/features/adaptation.py",
    "src/energy_tsfm_r/data/features/forecasting.py",
    "src/intelligence/contextual_steering.py",
    "src/energy_tsfm_r/retrieval/numerical.py",
)


def settings():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def text_hash(path):
    return fingerprint(Path(path).read_text(encoding="utf-8").encode())


def make_identity(config):
    from phase8_models import DATA

    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    if (
        [config["issue_start"], config["issue_end"]]
        != [
            parent["issue_start_inclusive"],
            parent["issue_end_exclusive"],
        ]
        or [config["context_quarters"], config["path_quarters"]]
        != [
            parent["context_quarters"],
            parent["prediction_quarters"],
        ]
        or config["lead_minutes"] != 60
    ):
        raise ValueError("Phase 8 contradicts the frozen reference protocol")
    if file_hash(LEGACY_BASE) != parent["baseline_identity"]:
        raise ValueError("Frozen legacy baseline has changed")
    sources = json.loads(LEGACY_BASE.read_text(encoding="utf-8"))["source_hashes"]
    for path, digest in sources.items():
        if file_hash(path.replace("\\", "/")) != digest:
            raise ValueError(f"Frozen legacy file differs: {path}")
    rev = yaml.safe_load(PARENT_CONFIG.read_text(encoding="utf-8"))
    bindings = {
        "chronos": parent["chronos_checkpoint"],
        "encoder": {"repo": rev["encoder_repo"], "revision": parent["encoder_revision"]},
    }
    snapshots = {}
    for key, spec in bindings.items():
        folder = Path(
            snapshot_download(
                spec["repo"],
                revision=spec["revision"],
                local_files_only=True,
            )
        )
        snapshots[key] = {p.name: file_hash(p) for p in sorted(folder.glob("*.safetensors"))}
        if not snapshots[key]:
            raise ValueError(f"No local pinned weights to verify for {key}")
    return {
        "parent_commit": config["parent_commit"],
        "issue_start": config["issue_start"],
        "issue_end": config["issue_end"],
        "primary": config["text"]["primary"],
        "challenger_name": config["text"]["name"],
        "configuration_sha256": text_hash(CONFIG),
        "frozen_parent_protocols": {
            p.as_posix(): text_hash(p) for p in (PARENT, PROTOCOL, PARENT_CONFIG)
        },
        "frozen_models": bindings,
        "checkpoint_files": snapshots,
        "local_files": {p.as_posix(): file_hash(p) for p in DATA + [LEGACY_BASE]},
        "implementation": {p: text_hash(p) for p in IMPLEMENTATION},
        "versions": {
            p: version(p)
            for p in (
                "chronos-forecasting",
                "numpy",
                "pandas",
                "torch",
                "transformers",
                "xgboost",
            )
        },
    }


def verified(config, *, seal=False, dry=False):
    body = make_identity(config)
    if LOCK.exists():
        document = json.loads(LOCK.read_text(encoding="utf-8"))
        if (
            document["implementation_identity"] != fingerprint(body)
            or document["manifest"] != body
            or utc(document["sealed_at"]) >= utc(config["issue_start"])
        ):
            raise ValueError("Phase 8 runtime differs from its pre-issue registration")
        return document
    if not dry and not seal:
        raise ValueError("No frozen Phase 8 registration")
    minted = now()
    if seal and minted >= utc(config["issue_start"]):
        raise ValueError("Cannot register a challenger after its first prospective issue")
    document = {
        "sealed_at": iso(minted),
        "implementation_identity": fingerprint(body),
        "manifest": body,
    }
    if seal:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        with LOCK.open("x", encoding="utf-8", newline="\n") as out:
            out.write(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    return document


def show(document):
    print(canonical({k: document[k] for k in ("sealed_at", "implementation_identity")}), flush=True)
