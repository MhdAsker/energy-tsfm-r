"""Fit and evaluate a publication-aware Chronos-2 LoRA through Amazon's public API."""

import argparse
import gc
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from phase3_data import ROOT, Corpus, module_digest
from run_phase2 import json_file, save_frame

from energy_tsfm_r.data.features.adaptation import training_mask
from energy_tsfm_r.evaluation.phase2 import QCOLS, Q, scores
from energy_tsfm_r.models.chronos import Chronos


def windows(corpus, rows: pd.DataFrame, cutoff) -> np.ndarray:
    if not (rows.target_release < cutoff).all():
        raise ValueError("unmatured LoRA training label")
    history = corpus.market.history(rows.end_index.to_numpy(), spread=True)
    if not np.isfinite(history).any(axis=1).all():
        raise ValueError("empty historical spread")
    future = np.full((len(history), corpus.cfg["path_steps"]), np.nan, np.float32)
    future[np.arange(len(rows)), rows.effective_steps.to_numpy() - 1] = rows.actual - rows.auction
    inputs = np.concatenate((history, future), axis=1)
    return inputs[:, None, :]


def path_predictions(corpus, pipeline, rows) -> np.ndarray:
    ends, ix = np.unique(rows.end_index.to_numpy(), return_inverse=True)
    history = corpus.market.history(ends, spread=True)
    with torch.inference_mode():
        native, _ = pipeline.predict_quantiles(
            history[:, None, :],
            prediction_length=corpus.cfg["path_steps"],
            quantile_levels=list(Q),
            cross_learning=False,
            batch_size=24,
            context_length=history.shape[-1],
        )
    path = np.stack([q[0].float().cpu().numpy() for q in native])
    return path[ix, rows.effective_steps.to_numpy() - 1] + rows.auction.to_numpy()[:, None]


def fit(corpus, model, eligible, cutoff, rank, steps, label) -> dict:
    import peft  # The upstream API falls back to full fine-tuning if PEFT is absent.
    from transformers import TrainerCallback

    rank = int(rank)
    folder = ROOT / "lora" / label
    folder.mkdir(parents=True, exist_ok=True)
    metadata = folder / "training.json"
    base = model.pipeline.model
    before = module_digest(base)
    budget = corpus.cfg["lora"]
    chosen = eligible.iloc[
        np.linspace(0, len(eligible) - 1, min(len(eligible), budget["sampled_windows"]), dtype=int)
    ]
    inputs = windows(corpus, chosen, cutoff)
    if metadata.exists():
        state = json.loads(metadata.read_text())
        if state["cache"] != corpus.identity or state["rank"] != rank or state["steps"] != steps:
            raise ValueError("existing LoRA package belongs to another configuration")
        return state
    logs = []

    class Recorder(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                trace = {k: float(v) for k, v in logs.items() if isinstance(v, (int, float))}
                trace["step"] = state.global_step
                history.append(trace)

    history = logs
    if corpus.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    adapted = model.pipeline.fit(
        inputs,
        prediction_length=corpus.cfg["path_steps"],
        finetune_mode="lora",
        lora_config={
            "r": rank,
            "lora_alpha": 2 * rank,
            "lora_dropout": 0.05,
            "target_modules": ["self_attention.q", "self_attention.v"],
        },
        context_length=corpus.cfg["context"],
        min_past=corpus.cfg["context"],
        learning_rate=budget["learning_rate"],
        num_steps=steps,
        batch_size=budget["batch_size"],
        output_dir=folder,
        finetuned_ckpt_name="adapter",
        callbacks=[Recorder()],
        optim="adamw_torch",
        logging_steps=4,
        max_grad_norm=1.0,
        disable_tqdm=True,
        seed=corpus.cfg["seed"],
        save_strategy="no",
    )
    elapsed = perf_counter() - start
    original = base.state_dict()
    checked = 0
    for key, tensor in adapted.model.get_base_model().state_dict().items():
        if ".lora_" in key:
            continue
        if not torch.equal(tensor, original[key.replace(".base_layer.", ".")]):
            raise ValueError(f"LoRA altered frozen base parameter {key}")
        checked += 1
    trainable = {name: p for name, p in adapted.model.named_parameters() if p.requires_grad}
    if (
        not trainable
        or not all(".lora_" in name for name in trainable)
        or before != module_digest(base)
        or not any(
            p.detach().abs().max().item() > 0 for name, p in trainable.items() if ".lora_B." in name
        )
    ):
        raise ValueError("LoRA parameter audit failed")
    state = {
        "cache": corpus.identity,
        "checkpoint": model.spec,
        "base_sha256": before,
        "rank": rank,
        "steps": steps,
        "cutoff": cutoff.isoformat(),
        "input_windows": len(inputs),
        "trainable": sum(p.numel() for p in trainable.values()),
        "frozen": model.parameters,
        "verified_base_tensors": checked,
        "fit_seconds": elapsed,
        "adapter_bytes": sum(
            p.stat().st_size for p in (folder / "adapter").glob("*") if p.is_file()
        ),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if corpus.device == "cuda" else None,
        "peft_version": peft.__version__,
        "history": logs,
    }
    json_file(metadata, state)
    print(f"{label} trained {state['trainable']:,} weights in {elapsed:.1f} s", flush=True)
    return state


def load(corpus, label: str):
    from peft import PeftModel

    model = Chronos(corpus.phase2["models"]["chronos2"], corpus.device)
    network = PeftModel.from_pretrained(model.pipeline.model, ROOT / "lora" / label / "adapter")
    model.pipeline.model = network.eval().requires_grad_(False)
    return model


def selection(corpus):
    frame = corpus.rows("development")
    train = frame.loc[training_mask(frame, corpus.fit_cutoff, corpus.embargo)]
    validation = frame[
        (frame.issue >= corpus.fit_cutoff) & (frame.target_release < corpus.test_cutoff)
    ]
    validation = validation.iloc[np.linspace(0, len(validation) - 1, 192, dtype=int)]
    phase2 = corpus.phase2["models"]["chronos2"]
    model = Chronos(phase2, corpus.device)
    pilot = fit(
        corpus, model, train, corpus.fit_cutoff, 4, corpus.cfg["lora"]["smoke_steps"], "smoke"
    )
    print(f"official LoRA smoke passed with {pilot['trainable']} trainable parameters", flush=True)
    results = []
    for rank in corpus.cfg["lora"]["ranks"]:
        tag = f"validation-r{rank}"
        record = fit(
            corpus, model, train, corpus.fit_cutoff, rank, corpus.cfg["lora"]["steps"], tag
        )
        adapted = load(corpus, tag)
        q = path_predictions(corpus, adapted.pipeline, validation)
        error = validation.actual.to_numpy()[:, None] - q
        result = {
            "rank": rank,
            "validation_mae": float(abs(error[:, 3]).mean()),
            "validation_wis": float(2 * np.maximum(error * Q, error * (np.asarray(Q) - 1)).mean()),
            "training_seconds": record["fit_seconds"],
            "trainable": record["trainable"],
        }
        results.append(result)
        print(result, flush=True)
        del adapted
        gc.collect()
    best = min(results, key=lambda x: x["validation_mae"])
    final_training = frame.loc[training_mask(frame, corpus.test_cutoff, corpus.embargo)]
    fit(
        corpus,
        model,
        final_training,
        corpus.test_cutoff,
        best["rank"],
        corpus.cfg["lora"]["steps"],
        "final",
    )
    json_file(
        ROOT / "lora-selection.json", {"cache": corpus.identity, "selected": best, "runs": results}
    )


def evaluate(corpus):
    chosen = json.loads((ROOT / "lora-selection.json").read_text())
    if chosen["cache"] != corpus.identity:
        raise ValueError("stale LoRA selection")
    phase2 = pd.read_parquet("artifacts/phase2/all-forecasts.parquet")
    sample = phase2.query("experiment == 'E02' and lead_minutes == 60")
    frame = corpus.rows("evaluation").merge(
        sample[["issue", "delivery"]], on=["issue", "delivery"], validate="one_to_one"
    )
    base = Chronos(corpus.phase2["models"]["chronos2"], corpus.device)
    fitted = load(corpus, "final")
    out = []
    for name, model in [("A02_path", base), ("A08", fitted)]:
        start = perf_counter()
        q = path_predictions(corpus, model.pipeline, frame)
        elapsed = (perf_counter() - start) / len(frame)
        out.append(
            frame[["issue", "delivery", "lead_minutes", "actual", "auction"]].assign(
                experiment=name,
                point=q[:, 3],
                inference_seconds=elapsed,
                **dict(zip(QCOLS, q.T, strict=True)),
            )
        )
    save_frame(ROOT / "lora-forecasts.parquet", pd.concat(out, ignore_index=True))


def efficiency(corpus):
    choice = json.loads((ROOT / "lora-selection.json").read_text())
    if choice["cache"] != corpus.identity:
        raise ValueError("stale LoRA selection")
    rank = choice["selected"]["rank"]
    frame = corpus.rows("development")
    val = frame.loc[
        (frame.issue >= corpus.fit_cutoff) & (frame.target_release < corpus.test_cutoff)
    ].iloc[::7]
    original = Chronos(corpus.phase2["models"]["chronos2"], corpus.device)
    baseline = path_predictions(corpus, original.pipeline, val)
    scale = frame.loc[training_mask(frame, corpus.fit_cutoff, corpus.embargo), "actual"]
    scale = scale.diff(672).abs().mean()
    out = []
    for months in corpus.cfg["subsets_months"]:
        train = frame.loc[training_mask(frame, corpus.fit_cutoff, corpus.embargo, months=months)]
        label = f"validation-r{rank}" if months >= 24 or months == 0 else f"efficiency-{months}"
        record = fit(
            corpus, original, train, corpus.fit_cutoff, rank, corpus.cfg["lora"]["steps"], label
        )
        adapted = load(corpus, label)
        q = path_predictions(corpus, adapted.pipeline, val)
        for key, path in [("A08", q), ("A02_path", baseline)]:
            metrics = val[["actual", "auction"]].assign(
                point=path[:, 3], **dict(zip(QCOLS, path.T, strict=True))
            )
            out.append(
                {
                    "model": key,
                    "months": months,
                    "eligible_training_examples": len(train),
                    "candidate_windows": record["input_windows"] if key == "A08" else 0,
                    "minibatch_draws": (
                        record["steps"] * corpus.cfg["lora"]["batch_size"] if key == "A08" else 0
                    ),
                    "fit_seconds": record["fit_seconds"] if key == "A08" else 0,
                    **scores(metrics, scale),
                }
            )
        pd.DataFrame(out).to_csv(ROOT / "lora-sample-efficiency.csv", index=False)
        print(f"LoRA sample efficiency {months or 'full'} months n={len(train)}", flush=True)
        del adapted
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate", "efficiency"))
    args = parser.parse_args()
    {"select": selection, "evaluate": evaluate, "efficiency": efficiency}[args.stage](Corpus())
