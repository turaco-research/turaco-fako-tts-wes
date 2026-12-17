"""Measure the actual browser assets in isolated Node processes."""

import csv
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from corpus import key, rows, write


def generate(bundle, dest, script):
    dest.mkdir(exist_ok=True, parents=True)
    q = bundle / "browser/model.q8.gguf"
    if not q.exists():
        q = next(bundle.glob("*.gguf"))
    config = bundle / "browser/config.json"
    if not config.exists():
        config = bundle / "config.json"
    subprocess.run(
        [
            "node",
            "bench.mjs",
            q,
            bundle / "tokenizer.json",
            config,
            bundle / "voice.safetensors",
            script,
            dest,
        ],
        check=True,
    )
    timing = json.loads((dest / "timing.json").read_text())
    values = timing.pop("results")
    for metric in ("first_ms", "rtf", "seconds"):
        for p in (50, 95):
            timing[f"{metric}_p{p}"] = float(
                np.percentile([v[metric] for v in values], p)
            )
    for i in range(len(values)):
        x = np.fromfile(dest / f"{i}.f32", dtype="<f4")
        if not len(x) or not np.isfinite(x).all() or abs(x).max() < 1e-5:
            raise ValueError("bad waveform")
        sf.write(dest / f"{i}.wav", x, 24000)
    return timing


def transcribe(ctc, folders, texts):
    import jiwer
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    torch.set_num_threads(4)
    processor = Wav2Vec2Processor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
    scores = {}
    for name, dest in folders.items():
        pred = []
        for i in range(len(texts)):
            x = sf.read(dest / f"{i}.wav")[0]
            inputs = processor(
                resample_poly(x, 2, 3), sampling_rate=16000, return_tensors="pt"
            )
            with torch.inference_mode():
                ids = model(**inputs).logits.argmax(-1)
            pred.append(processor.batch_decode(ids)[0])
        write(dest / "asr.json", pred)
        scores[name] = jiwer.cer(list(map(key, texts)), list(map(key, pred)))
    return scores


def evaluate(root, base, name, ctc, split):
    out = root / name / f"eval-{split}"
    out.mkdir(parents=True, exist_ok=True)
    texts = list(
        {
            key(r["transcript"]): r["transcript"] for r in rows(root / f"{split}.jsonl")
        }.values()
    )
    write(out / "prompts.json", texts)
    folders = {"v1": out / "v1", "candidate": out / "candidate"}
    report = {
        k: generate(bundle, folders[k], out / "prompts.json")
        for k, bundle in [("v1", base), ("candidate", root / name / "bundle")]
    }
    for k, v in transcribe(ctc, folders, texts).items():
        report[k]["english_ctc_cer"] = v
    report["prompts"] = len(texts)
    report["split"] = split
    write(out / "metrics.json", report)
    blind = out / "listening"
    blind.mkdir(exist_ok=True)
    mapping = {}
    rng = random.Random(9217)
    with (blind / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["file", "text", "pronunciation", "naturalness", "expressiveness"]
        )
        for i, t in enumerate(texts):
            order = list(folders)
            rng.shuffle(order)
            for letter, label in zip("AB", order):
                filename = f"{i:03d}-{letter}.wav"
                mapping[filename] = label
                shutil.copyfile(folders[label] / f"{i}.wav", blind / filename)
                writer.writerow([filename, t, "", "", ""])
    write(out / "key.json", mapping)
    return report


def ratings(out, files):
    mapping = json.loads((out / "key.json").read_text())
    axes = ["pronunciation", "naturalness", "expressiveness"]
    scores = {k: {a: [] for a in axes} for k in set(mapping.values())}
    seen = set()
    for path in files:
        if path.resolve() in seen:
            raise ValueError("repeated rater")
        seen.add(path.resolve())
        with path.open() as f:
            data = list(csv.DictReader(f))
        if sorted(r["file"] for r in data) != sorted(mapping):
            raise ValueError("incomplete scores")
        for r in data:
            for a in axes:
                v = int(r[a])
                if not 1 <= v <= 5:
                    raise ValueError("score outside 1-5")
                scores[mapping[r["file"]]][a].append(v)
    if len(seen) < 3:
        raise ValueError("need three raters")
    return {
        k: {a: float(np.mean(v)) for a, v in axes_dict.items()}
        for k, axes_dict in scores.items()
    }


if __name__ == "__main__":
    print(
        evaluate(
            Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], "validation"
        )
    )
