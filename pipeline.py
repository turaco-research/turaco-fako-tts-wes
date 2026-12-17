import json
import os
import re
import shutil
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from corpus import audit, digest, rows, write
from evaluate import evaluate, ratings
from export import export
from fit import fit
from prepare import prepare

V1 = "turaco-research/turaco-nano-tts-wes"
REV = "5b7d7e710f2c68a1cfbce92c1256f905ac340947"
CTC = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
UPSTREAM = "a4a6054db281f0f34f3d44d626a972a44560dc83"


def read(p):
    return json.loads(p.read_text())


def assets():
    base = Path(
        snapshot_download(
            V1,
            revision=REV,
            allow_patterns=[
                "model.safetensors",
                "voice.safetensors",
                "tokenizer.json",
                "browser/config.json",
                "browser/model.q8.gguf",
            ],
        )
    )
    ctc = snapshot_download(
        "facebook/wav2vec2-base-960h",
        revision=CTC,
        allow_patterns=["*.json", "model.safetensors"],
    )
    return base, ctc


def preflight(root, src, ctc, small):
    (root / ("passed.json" if small else "ready.json")).unlink(missing_ok=True)
    audit(src, root)
    if read(root / "audit.json") != read(Path("reports/audit.json")):
        raise ValueError("unexpected corpus or decoder; review audit")
    prepare(root, ctc, small)
    if read(root / "split.json") != read(Path("reports/split.json")):
        raise ValueError("unexpected split")
    if not small:
        write(root / "ready.json", {"ctc": CTC})


def smoke(root, src, base, ctc):
    preflight(root, src, ctc, True)
    result = fit(root, base, "smoke")
    events = rows(root / "smoke/progress.jsonl")
    if not any(r["type"] == "run_start" and r["step"] == 1 for r in events):
        raise ValueError("resume failed")
    export(root, "smoke", base, "local/smoke")
    stats = evaluate(root, base, "smoke", ctc, "validation")
    write(
        root / "passed.json", dict(validation=result, metrics=stats, upstream=UPSTREAM)
    )
    return stats


def winner(root, mode):
    names = ["low", "high"] if mode == "direct" else ["distill"]
    for name in names:
        if not (root / name / "complete.json").exists():
            raise ValueError("unfinished trial")
    return min(names, key=lambda n: read(root / n / "best.json")["loss"])


def target(repo):
    if (
        not re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
        or repo.lower() == V1
        or repo.lower().endswith("/turaco-nano-tts-wes")
    ):
        raise ValueError("provide a new HF_REPO_ID")
    return repo


def finalize(root, mode, base, ctc, repo):
    name = winner(root, mode)
    selection = dict(name=name, best=read(root / name / "best.json"), repo=target(repo))
    lock = root / "selection.json"
    if lock.exists() and read(lock) != selection:
        raise ValueError("test already assigned")
    if (
        lock.exists()
        and (root / name / "eval-test/metrics.json").exists()
        and (root / name / "eval-test/key.json").exists()
    ):
        return read(root / name / "eval-test/metrics.json")
    export(root, name, base, repo)
    write(lock, selection)
    return evaluate(root, base, name, ctc, "test")


def release(root, repo, score_dir, upload=False):
    selected = read(root / "selection.json")
    name = selected["name"]
    if target(repo) != selected["repo"] or name not in ("low", "high", "distill"):
        raise ValueError("invalid selection")
    run = root / name
    out = run / "eval-test"
    stats = read(out / "metrics.json")
    if stats["split"] != "test" or stats["prompts"] != 50:
        raise ValueError("test incomplete")
    files = list(score_dir.glob("*.csv"))
    stats["listeners"] = len(files)
    mos = stats["mos"] = ratings(out, files)
    for axis, value in mos["candidate"].items():
        if value <= mos["v1"][axis]:
            raise ValueError(f"no listening gain for {axis}")
    for metric in ("rtf_p50", "first_ms_p50", "peak_rss_mib"):
        if stats["candidate"][metric] > 1.10 * stats["v1"][metric]:
            raise ValueError(f"regression: {metric}")
    bundle = run / "bundle"
    for f, metadata in read(bundle / "browser/manifest.json").items():
        if digest((bundle / f).read_bytes()) != metadata["sha256"]:
            raise ValueError("bundle changed")
    write(bundle / "evaluation.json", stats)
    write(
        bundle / "training.json",
        dict(
            selection=selected,
            upstream=UPSTREAM,
            v1=REV,
            ctc=CTC,
            train=read(root / "train_qc.json")["accepted"],
            validation=read(root / "validation_qc.json")["accepted"],
        ),
    )
    shutil.copyfile(run / "recipe.yaml", bundle / "training.yaml")
    shutil.copyfile(root / "split.json", bundle / "split.json")
    (bundle / "README.md").write_text(f"""---
language: [wes]
pipeline_tag: text-to-speech
license: cc-by-4.0
base_model: {V1}
---
# Turaco Nano V2

Cameroonian Pidgin English speech synthesis by Turaco Research. Six-layer Pocket TTS,
24 kHz. Based on [Kyutai Pocket TTS](https://huggingface.co/kyutai/pocket-tts)
and [Turaco Nano V1](https://huggingface.co/{V1}). Adapted with Common Voice 27.0
wes validated audio. Training route `{name}`, selected at step {selected["best"]["step"]}.
See training.json for accepted clips and pinned sources.

Use Pocket TTS at revision {UPSTREAM} with the downloaded wes.yaml and voice.safetensors.
Phonon 0.7.1 loads browser/model.q8.gguf, tokenizer.json, browser/config.json and voice.safetensors.

## Evaluation
50 held-out prompts, shared speakers. {len(files)} listener sheets, 1–5 scale.
Candidate mean scores {mos["candidate"]}. V1 mean scores {mos["v1"]}.
Median first frame {stats["candidate"]["first_ms_p50"]:.1f} ms and real-time factor
{stats["candidate"]["rtf_p50"]:.3f} on {stats["candidate"]["cpu"]} in Node WASM.
See evaluation.json for paired metrics. English CTC character error is biased for Pidgin.
Short read speech limits conversational range. Unseen voices and mobile devices are unverified.
Use authorized voices, disclose synthetic speech and avoid impersonation.
""")
    if upload:
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(repo, private=True, exist_ok=True)
        allowed = [
            "README.md",
            "wes.yaml",
            "model.safetensors",
            "voice.safetensors",
            "tokenizer.json",
            "browser/config.json",
            "browser/model.q8.gguf",
            "browser/manifest.json",
            "evaluation.json",
            "training.json",
            "training.yaml",
            "split.json",
        ]
        result = api.upload_folder(
            repo_id=repo,
            folder_path=bundle,
            allow_patterns=allowed,
            commit_message="Validated Turaco Nano V2",
        )
        sizes = {
            f.rfilename: f.size
            for f in api.model_info(
                repo, revision=result.oid, files_metadata=True
            ).siblings
        }
        if any(sizes.get(f) != (bundle / f).stat().st_size for f in allowed):
            raise RuntimeError("remote verification failed")
        return result.commit_url
    return bundle


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    base, ctc = (
        assets()
        if not os.getenv("V1_DIR")
        else (Path(os.environ["V1_DIR"]).resolve(), os.environ["CTC_DIR"])
    )
    print(smoke(Path("work").resolve(), Path(os.environ["CV_DIR"]), base, ctc))
