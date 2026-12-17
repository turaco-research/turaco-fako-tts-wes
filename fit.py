import json
import math
import os
import subprocess
import sys
from pathlib import Path

import yaml

from corpus import digest, rows, write

TEACHER = "vendor/pocket_tts/config/english_2026-04_24l.yaml"
TRIALS = {
    "low": (1e-5, 1500),
    "high": (3e-5, 1500),
    "teacher": (1e-5, 1000),
    "distill": (1e-4, 3000),
    "smoke": (1e-5, 2),
}


def config(root, base, name):
    lr, steps = TRIALS[name]
    smoke = name == "smoke"
    run = root / name
    run.mkdir(exist_ok=True)
    spec = yaml.safe_load(Path("wes.yaml").read_text())
    spec["weights_path"] = str(base / "model.safetensors")
    spec["flow_lm"]["lookup_table"]["tokenizer_path"] = str(base / "tokenizer.json")
    student = run / "base.yaml"
    student.write_text(yaml.safe_dump(spec))
    freq = 1 if smoke else 250
    batch = 1 if smoke else 4
    cfg = dict(
        model_config=TEACHER if name == "teacher" else str(student),
        start_from_pretrained=name != "distill",
        reset_text_embedding=False,
        freeze_head=True,
        data=dict(
            train_jsonl=str(root / "train_aligned.jsonl"),
            valid_jsonl=str(root / "validation_aligned.jsonl"),
            max_duration_sec=10.1,
            max_voice_prompt_sec=3.0,
            loader_procs=1,
            num_bucket_batches=2,
            precompute=not smoke,
        ),
        flow=dict(type="lsd", kwargs={}),
        flow_batch_multiplier=1,
        text_dropout=0.0,
        voice_dropout=0.0,
        stats_ema_steps=0,
        optim=dict(
            type="adamw",
            lr=lr,
            warmup_steps=1 if smoke else steps // 10,
            schedule="cosine",
            weight_decay=0.01,
        ),
        run_dir=str(run),
        batch_size=batch,
        grad_accum_steps=1 if smoke else 4,
        max_steps=steps,
        seed=3407,
        compile=False,
        ema_decay=0.95 if smoke else 0.99,
        log_freq=1 if smoke else 10,
        valid_freq=freq,
        num_valid_batches=1
        if smoke
        else len(rows(root / "validation_aligned.jsonl")) // batch,
        ckpt_freq=freq,
        num_ckpt_keep=2,
        sample_freq=0,
        sample_sentences=[],
        sample_cfg_coef=1.0,
    )
    if name == "distill":
        cfg.update(
            distill_teacher_config=TEACHER,
            distill_teacher_weights=str(best(root / "teacher")),
            distill_cfg_coef=1.0,
        )
    return cfg


def best(run):
    entry = json.loads((run / "best.json").read_text())
    return run / entry["file"]


def fit(root, base, name):
    cfg = config(root, base, name)
    run = root / name
    path = run / "recipe.yaml"
    recipe = yaml.safe_dump(cfg)
    fingerprint = digest(
        recipe.encode()
        + b"".join(
            (root / f"{s}_aligned.jsonl").read_bytes() for s in ("train", "validation")
        )
    )
    if name != "smoke":
        manifest_hash = digest((root / "train_aligned.jsonl").read_bytes())
        key = root / "latents.identity"
        if key.exists() and key.read_text() != manifest_hash:
            raise ValueError("different latent inputs, use a fresh volume")
        key.write_text(manifest_hash)
    stamp = run / "identity"
    if stamp.exists() and stamp.read_text() != fingerprint:
        raise ValueError("changed experiment inputs")
    stamp.write_text(fingerprint)
    path.write_text(recipe)
    if (
        name == "smoke"
        and (run / "optim_00000002.pt").exists()
        and (run / "checkpoint_00000002.pt").exists()
        and best(run).exists()
    ):
        return json.loads((run / "best.json").read_text())
    for step in [1, 2] if name == "smoke" else [cfg["max_steps"]]:
        if (
            (run / f"optim_{step:08d}.pt").exists()
            and (run / f"checkpoint_{step:08d}.pt").exists()
            and (run / "best.json").exists()
        ):
            continue
        env = dict(
            os.environ,
            POCKET_TTS_ALLOW_CPU="1" if name == "smoke" else "0",
            OMP_NUM_THREADS="4",
        )
        subprocess.run(
            [sys.executable, "fit.py", "worker", str(path), str(step)],
            env=env,
            check=True,
        )
        if not (run / f"optim_{step:08d}.pt").exists():
            raise RuntimeError("interrupted; resume same run")
    if not best(run).is_file():
        raise RuntimeError("no best export")
    return json.loads((run / "best.json").read_text())


def worker(path, steps):
    import torch
    from training import train
    from training.checkpointing import export_pocket_safetensors

    # Limit the upstream codec calibration batch and CPU worker pool on Modal.
    from training.scripts import precompute_latents

    precompute = precompute_latents.precompute_manifest

    def bounded(manifest, mimi, device, batch_size, decode_workers, *args, **kwargs):
        return precompute(
            manifest, mimi, device, min(4, batch_size), 2, *args, **kwargs
        )

    precompute_latents.precompute_manifest = bounded
    setup, validate = train.setup, train.validate

    def capture(p):
        nonlocal state
        state = setup(p)
        state.args.max_steps = steps
        return state

    state = None

    def latest_complete(directory):
        # Preemption may leave the newest model without its optimizer sidecar.
        files = sorted(
            f
            for f in directory.glob("checkpoint_*.pt")
            if f.with_name(f.name.replace("checkpoint_", "optim_")).exists()
        )
        if not files and list(directory.glob("checkpoint_*.pt")):
            raise ValueError("incomplete checkpoint")
        return files[-1] if files else None

    train.latest_checkpoint = latest_complete

    @torch.no_grad()
    def score(model, mimi, args, device, rank, world, step):
        # Evaluate precisely the EMA weights used for deployment, with fixed noise.
        swapped = []
        try:
            for k, p in model.named_parameters():
                if k in state.ema.shadow:
                    swapped.append((p, p.data))
                    p.data = state.ema.shadow[k]
            with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
                torch.manual_seed(3407)
                metrics = validate(model, mimi, args, device, rank, world, step)
            loss = metrics["loss"]
            if not math.isfinite(loss):
                raise ValueError("nonfinite validation")
            dest = args.run_dir / "best.json"
            old = json.loads(dest.read_text()) if dest.exists() else None
            if old is None or loss < old["loss"]:
                file = f"ema-{step}.safetensors"
                export_pocket_safetensors(args.run_dir / file, model.flow_lm, mimi)
                write(dest, dict(loss=loss, step=step, file=file))
                if old and old["file"] != file:
                    (args.run_dir / old["file"]).unlink(missing_ok=True)
            return metrics
        finally:
            for p, raw in swapped:
                p.data = raw

    train.setup = capture
    train.validate = score
    train.main(path)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]))
    else:
        print(
            fit(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3])
        )
