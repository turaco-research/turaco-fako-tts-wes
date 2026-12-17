"""Generate the public Fako report from the selected run, with no private paths."""

import json
import yaml
from corpus import rows, write


def read(path):
    return json.loads(path.read_text())


def canvas(title, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}"><rect width="100%" height="100%" fill="#f3f7f5" rx="18"/><g font-family="Arial,sans-serif" fill="#152f2b"><text x="36" y="46" font-weight="bold" font-size="24">{title}</text>'
    ]


def curves(history, dest):
    svg = canvas("Fako   /   Objective by optimizer step", 380)
    for left, event, label, color in [
        (85, "train", "Training batches", "#266594"),
        (572, "valid", "Validation · EMA", "#007458"),
    ]:
        points = sorted((r["step"], r["loss"]) for r in history if r["type"] == event)
        low = min(y for _, y in points)
        high = max(y for _, y in points)
        scale = max(high - low, 1e-8)
        svg.append(
            f'<text x="{left}" y="91" font-size="18" font-weight="bold">{label}</text>'
        )
        for i in range(5):
            y = 121 + i * 48
            svg.append(
                f'<path d="M{left} {y}h365" stroke="#cfddda"/><text x="{left - 10}" y="{y + 5}" font-size="15" text-anchor="end">{high - i * scale / 4:.4f}</text>'
            )
        coords = []
        for step, loss in points:
            x = left + 365 * step / points[-1][0]
            y = 121 + 192 * (high - loss) / scale
            coords.append(f"{x:.2f},{y:.2f}")
            if event == "valid":
                svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
        svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(coords)}"/>'
        )
        for i in range(4):
            svg.append(
                f'<text x="{left + i * 365 / 3}" y="343" text-anchor="middle" font-size="15">{round(points[-1][0] * i / 3)}</text>'
            )
    dest.write_text("".join(svg) + "</g></svg>")


def bars(stats, dest):
    svg = canvas("Browser runtime   /   Lower is better within each pair", 398)
    for i, (label, k, unit) in enumerate(
        [
            ("First audio · median", "first_ms_p50", "ms"),
            ("Real-time factor · median", "rtf_p50", "×"),
            ("Peak process memory", "peak_rss_mib", "MiB"),
        ]
    ):
        y = 105 + i * 108
        svg.append(f'<text x="36" y="{y + 14}" font-size="18">{label}</text>')
        maximum = max(stats[m][k] for m in ["v1", "candidate"])
        for j, (m, name, color) in enumerate(
            [("v1", "Nano V1", "#266594"), ("candidate", "Fako", "#007458")]
        ):
            v = stats[m][k]
            w = 435 * v / max(maximum, 1e-9)
            base = y + j * 32
            svg.append(
                f'<text x="348" y="{base}" text-anchor="end" font-size="16">{name}</text><rect x="365" y="{base - 16}" width="{w}" height="19" fill="{color}" rx="4"/><text x="{380 + w}" y="{base}" font-size="16">{v:.3f} {unit}</text>'
            )
    dest.write_text("".join(svg) + "</g></svg>")


def render(root, repo, stats, listening, revision):
    selected = read(root / "selection.json")
    run = root / selected["name"]
    bundle = run / "bundle"
    cfg = yaml.safe_load((run / "recipe.yaml").read_text())
    manifest = read(bundle / "browser/manifest.json")
    train = read(root / "train_qc.json")["accepted"]
    valid = read(root / "validation_qc.json")["accepted"]
    test = read(root / "split.json")["test"]
    info = read(run / "hardware.json")
    count = read(run / "architecture.json")["parameters"]
    events = {}
    for e in rows(run / "progress.jsonl"):
        if e["type"] in ("train", "valid"):
            events[e["type"], e["step"]] = dict(
                step=e["step"],
                type=e["type"],
                **{
                    k: e["metrics"][k]
                    for k in ("loss", "flow_loss", "eos_loss")
                    if k in e["metrics"]
                },
            )
    history = sorted(events.values(), key=lambda e: e["step"])
    step = selected["best"]["step"]
    checkpoint = events["valid", step]
    if abs(checkpoint["loss"] - selected["best"]["loss"]) > 1e-6:
        raise ValueError("validation receipt mismatch")
    validation = [e for e in history if e["type"] == "valid"]
    write(bundle / "objectives.json", history)
    curves(history, bundle / "training_curves.svg")
    bars(stats, bundle / "benchmark.svg")
    table = "\n".join(
        f"| {r['step']} | {r.get('flow_loss', 0):.6f} | {r.get('eos_loss', 0):.6f} | {r['loss']:.6f} |"
        if "flow_loss" in r
        else f"| {r['step']} | — | — | {r['loss']:.6f} |"
        for r in validation
    )
    metrics = [
        ("Cold load (ms)", "load_ms"),
        ("First audio, median (ms)", "first_ms_p50"),
        ("First audio, p95 (ms)", "first_ms_p95"),
        ("Real-time factor, median", "rtf_p50"),
        ("Real-time factor, p95", "rtf_p95"),
        ("Peak process memory (MiB)", "peak_rss_mib"),
        ("Generated duration, median (s)", "seconds_p50"),
        ("English ASR character error rate", "english_ctc_cer"),
    ]
    hardware = stats["candidate"]["cpu"]
    if hardware == "unknown":
        hardware = "Modal CPU worker (4 requested cores, processor model unavailable)"
    comparison = "\n".join(
        f"| {label} | {stats['v1'][key]:.3f} | {stats['candidate'][key]:.3f} |"
        for label, key in metrics
    )
    fp = manifest["model.safetensors"]["bytes"]
    q = manifest["browser/model.q8.gguf"]["bytes"]
    total = sum(
        manifest[k]["bytes"]
        for k in [
            "browser/model.q8.gguf",
            "tokenizer.json",
            "voice.safetensors",
            "browser/config.json",
        ]
    )
    lineage = (
        "Fako was fine-tuned directly from [Turaco Nano V1](https://huggingface.co/turaco-research/turaco-nano-tts-wes), itself fine-tuned from"
        if selected["name"] != "distill"
        else "Fako was distilled from a fine-tuned 24-layer teacher based on"
    )
    (bundle / "README.md").write_text(f"""---
language:
- wes
license: cc-by-4.0
pipeline_tag: text-to-speech
tags:
- turaco
- cameroon-pidgin
- experimental
---
# Turaco Fako · Cameroon Pidgin English

**Fako** is a lightweight text-to-speech model that turns written **Cameroon Pidgin English (WES)** into 24 kHz speech.

Fako is part of the **Turaco family**, a Turaco Research initiative to build speech and language tools for African languages that are underrepresented in today’s technology. The aim is to let people hear and use their language in everyday applications, even on a laptop or in a browser without a dedicated GPU.

For this release we expanded the training pool beyond a single speaker while keeping the six-layer architecture compact. Fako has **{count / 1e6:.1f} million parameters**, including the speech codec. The download includes complete weights, a tokenizer and a default flavor.

## Measured results

| Measurement | Result |
| --- | ---: |
| Training GPU on Modal | {info["gpu"]} |
| Optimizer steps in selected trial | {cfg["max_steps"]:,} |
| Selected checkpoint | {step:,} |
| Accepted training / validation clips | {train["clips"]:,} / {valid["clips"]:,} |
| Training audio / speaker IDs | {train["hours"]:.2f} h / {train["speakers"]} |
| Held-out clips / distinct prompts | {test["clips"]} / {stats["prompts"]} |
| Selected validation objective | {checkpoint["loss"]:.6f} |
| Parameters including codec | {count:,} |
| FP32 weight bytes | {fp:,} |
| Browser weight bytes | {q:,} |

## Local speech benchmarks

Both models generated the same {stats["prompts"]} unseen sentences with matching seeds and temperature 0.7. Each ran in a separate Node {stats["candidate"]["node"]} process on **{hardware}** using Phonon 0.7.1 and WebAssembly SIMD. We warmed up each process once before timing generation.

| Measurement | Turaco Nano V1 | Fako |
| --- | ---: | ---: |
{comparison}

![First audio, generation speed and peak memory for both releases](benchmark.svg)

A real-time factor below 1 means speech was generated faster than playback. First audio measures time to the first PCM frame after loading. It excludes network transfer and playback buffering. Peak memory is the maximum resident size sampled after model load and at each PCM frame, including the runtime. Cold load is a single observation. [Evaluation results](evaluation.json)

English speech recognition can misread correct Pidgin. Character error is a diagnostic only. {listening} These measurements do not establish an improvement in pronunciation or conversational delivery.

## Data and training

We decoded all 9,417 recordings from [Common Voice Scripted Speech 27.0, Cameroon Pidgin](https://mozilladatacollective.com/datasets/cmu61lm5800kco107ohj0e507). Of 9,018 validated clips, 9,010 passed initial checks. Five failed duration limits and three were too quiet. The 10.26-hour pool covered 16 anonymous speaker IDs.

Before alignment the [split](split.json) contained 8,096 training, 467 validation and 447 test clips. We grouped repeated text and checked decoded audio hashes. Speaker IDs overlap, so the test measures new sentences within this population. Original spelling was retained. English CTC word alignment can introduce boundary errors. Counts after alignment appear above.

The selected run used AdamW with peak learning rate {cfg["optim"]["lr"]:.1e}, cosine decay, {cfg["optim"]["warmup_steps"]} warmup steps, batch size {cfg["batch_size"]} and {cfg["grad_accum_steps"]} accumulation steps. The EMA decay was {cfg["ema_decay"]}. [Recipe](training.yaml) · [Run record](training.json)

## Detailed validation objectives

| Optimizer step | Flow loss | End-of-speech loss | Total objective |
| ---: | ---: | ---: | ---: |
{table}

![Training batch losses and fixed-seed validation checkpoints](training_curves.svg)

The two panels have independent scales. Training points represent logged batches. Validation uses fixed-seed, teacher-forced predictions with moving-average weights. The export uses the lowest validation objective. [Curve data](objectives.json)

## Use Fako

Install the [inference dependencies](requirements.txt) with Python 3.12 and Git. The default flavor works without the training recordings.

```sh
pip install huggingface_hub
hf download {repo} infer.py requirements.txt --local-dir .
pip install -r requirements.txt
python infer.py "I di go for ma wok." --out fako.wav
```

## Browser deployment

With the default flavor, the browser package totals **{total / 1e6:.2f} MB** before the WASM engine. Load [Q8 weights](browser/model.q8.gguf), [browser configuration](browser/config.json), [tokenizer](tokenizer.json) and [default conditioning file](voice.safetensors) in the Phonon CPU worker. The Q8 file retains the decoder and omits the unused speaker encoder. [File sizes and SHA-256 checksums](browser/manifest.json)

These tests use the browser engine in Node. Physical mobile devices, unseen speakers, long passages and spontaneous dialogue require separate evaluation. Use voices with permission and identify synthetic speech.

## License, distribution and attribution

Developed by [Turaco Research](https://github.com/turaco-research). {lineage} [Kyutai Pocket TTS](https://huggingface.co/kyutai/pocket-tts) by Manu Orsini, Simon Rouard, Gabriel De Marmiesse, Václav Volhejn, Neil Zeghidour and Alexandre Défossez. We modified the weights using Cameroon Pidgin recordings and converted the browser edition to Q8. The FP32 package is self-contained and requires no separate adapter.

The original and modified weights are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [training and inference source](https://github.com/kyutai-labs/pocket-tts/tree/{revision}) uses the MIT license. [Phonon](https://github.com/gradium-ai/xn-ptts) is available under MIT or Apache 2.0. The source recordings are CC0 and are not redistributed here.
""")
    (bundle / "requirements.txt").write_text(
        f"pocket-tts @ git+https://github.com/kyutai-labs/pocket-tts.git@{revision}\nsoundfile\npyyaml\nhuggingface_hub\n"
    )
    return [
        "objectives.json",
        "training_curves.svg",
        "benchmark.svg",
        "requirements.txt",
    ]
