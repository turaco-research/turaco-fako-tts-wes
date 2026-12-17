"""Modal workflow. GPU allocation is confined to the train action."""

import json
import os
import sys
from pathlib import Path

import modal
from dotenv import load_dotenv

if modal.is_local():
    load_dotenv()
app = modal.App("turaco-nano-v2")
volume = modal.Volume.from_name(
    os.getenv("VOLUME", "turaco-nano-v2"), create_if_missing=True
)
secret = modal.Secret.from_name(
    os.getenv("MODAL_SECRET", "turaco-hf"), required_keys=["HF_TOKEN"]
)
gpu = os.getenv("GPU", "L4")
rates = {
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
}
if gpu not in rates:
    raise ValueError("unsupported GPU")
hours = 3
store = Path("/data")
root = store / "full"
src = store / "wes"
image = (
    modal.Image.from_registry("node:22-bookworm-slim", add_python="3.12")
    .apt_install(
        "git",
        "curl",
        "ca-certificates",
        "build-essential",
        "pkg-config",
        "libssl-dev",
        "libsndfile1",
    )
    .workdir("/app")
    .add_local_file("package.json", "/app/package.json", copy=True)
    .add_local_file("package-lock.json", "/app/package-lock.json", copy=True)
    .add_local_file("build-quantizer.sh", "/app/build-quantizer.sh", copy=True)
    .run_commands(
        "npm ci --ignore-scripts --no-audit",
        "curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.94.0",
        "PATH=/root/.cargo/bin:$PATH sh build-quantizer.sh /opt/xn",
    )
    .pip_install_from_requirements("requirements.txt")
    .env(
        {
            "HF_HOME": "/data/hf",
            "PYTHONPATH": "/app:/app/vendor",
            "OMP_NUM_THREADS": "4",
            "QUANTIZER": "/opt/xn/target/release/examples/quantize",
        }
    )
    .add_local_dir("vendor", "/app/vendor", ignore=["**/__pycache__/**"])
    .add_local_dir("reports", "/app/reports")
)
for f in [
    "card.py",
    "infer.py",
    "token_audit.py",
    "corpus.py",
    "fit.py",
    "prepare.py",
    "evaluate.py",
    "export.py",
    "pipeline.py",
    "bench.mjs",
    "config.json",
    "wes.yaml",
    "holdout.json",
    "v1-train.json",
]:
    image = image.add_local_file(f, "/app/" + f)
resources = dict(
    image=image,
    volumes={"/data": volume},
    cpu=4,
    memory=16384,
    max_containers=1,
    timeout=10800,
)


def enter():
    os.chdir("/app")
    sys.path[:0] = ["/app", "/app/vendor"]
    volume.reload()
    # Keep one compressed corpus on the volume. Rehydrate at the same local path in each worker.
    if (store / "cv27.zip").exists():
        global src
        src = Path("/tmp/fako-cv27/wes")
        from zipfile import ZipFile
        from hashlib import sha256

        archive = store / "cv27.zip"
        if (
            sha256(archive.read_bytes()).hexdigest()
            != "39b48f2733dca068d4b7b59666f932fb6ef37d2fd54d7a07ef0957ffbfd32946"
        ):
            raise ValueError("unexpected corpus archive")
        if not (src / ".done").exists():
            with ZipFile(archive) as z:
                z.extractall(src)
            (src / ".done").touch()


@app.function(**resources)
def cpu(action: str, mode: str, repo: str):
    enter()
    import pipeline as p

    base, ctc = p.assets()
    try:
        if action == "smoke":
            old_src = store / "wes"
            return p.smoke(
                store / "small",
                old_src if (old_src / ".done").exists() else src,
                base,
                ctc,
            )
        if action == "prepare":
            if p.read(store / "small/passed.json")["upstream"] != p.UPSTREAM:
                raise ValueError("smoke required")
            from token_audit import check

            if (root / "selection.json").exists():
                raise ValueError("selection locked")
            p.preflight(root, src, ctc, False)
            if check(root, base) != p.read(Path("reports/tokenization.json")):
                (root / "ready.json").unlink(missing_ok=True)
                raise ValueError("unexpected tokenizer")
            return p.read(root / "train_qc.json")["accepted"]
        if action == "evaluate":
            return p.finalize(root, mode, base, ctc, repo)
        if action == "validate":
            if (root / "selection.json").exists():
                raise ValueError("selection locked")
            name = p.winner(root, mode)
            p.export(root, name, base, "local/validation")
            return p.evaluate(root, base, name, ctc, "validation")
        raise ValueError(action)
    finally:
        volume.commit()


def authorize(trial, approval, kind):
    if trial not in ("low", "high", "teacher", "distill"):
        raise ValueError("unknown trial")
    if approval != f"{trial}-{kind}-{hours}h":
        raise ValueError("explicit cost approval required")
    if trial == "teacher" and kind in ("L4", "A10"):
        raise ValueError("use a larger GPU for teacher")


@app.function(**resources, gpu=gpu, secrets=[secret])
def train(trial: str, approval: str, kind: str):
    enter()
    import pipeline as p

    authorize(trial, approval, kind)
    if (
        p.read(store / "small/passed.json")["upstream"] != p.UPSTREAM
        or p.read(root / "ready.json")["ctc"] != p.CTC
    ):
        raise ValueError("smoke and preparation required")
    if (root / "selection.json").exists():
        raise ValueError("experiment already finalized")
    if trial == "distill" and not (root / "teacher/complete.json").exists():
        raise ValueError("teacher incomplete")
    base, _ = p.assets()
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA missing")
        (root / trial).mkdir(exist_ok=True)
        p.write(
            root / trial / "hardware.json",
            dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__)),
        )
        result = p.fit(root, base, trial)
        p.write(root / trial / "complete.json", result)
        return result
    finally:
        volume.commit()


@app.function(**resources, secrets=[secret])
def publish(repo: str, automatic: bool = False):
    enter()
    import pipeline as p

    return p.release(root, repo, store / "ratings", True, automatic=automatic)


FAKO = "turaco-research/turaco-fako-tts-wes"


def guard_fako(repo, approval, card):
    if (repo, approval, card) != (FAKO, "fako-L4-direct", "L4"):
        raise ValueError("Fako requires its exact destination and two L4 direct trials")


@app.function(
    image=image,
    volumes={"/data": volume},
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=1800,
    max_containers=1,
)
def align_fako(repo: str, approval: str):
    guard_fako(repo, approval, "L4")
    enter()
    import pipeline as p
    from token_audit import check

    if p.read(store / "small/passed.json")["upstream"] != p.UPSTREAM:
        raise ValueError("smoke required")
    if (root / "selection.json").exists():
        raise ValueError("selection locked")
    os.environ["ALIGN_BATCH"] = "16"
    base, ctc = p.assets()
    try:
        p.preflight(root, src, ctc, False)
        if check(root, base) != p.read(Path("reports/tokenization.json")):
            (root / "ready.json").unlink(missing_ok=True)
            raise ValueError("unexpected tokenizer")
        return p.read(root / "train_qc.json")["accepted"]
    finally:
        volume.commit()


@app.function(image=image, timeout=50400, cpu=0.125, memory=512, max_containers=1)
def workflow(repo: str, approval: str, card: str):
    # This parent lives entirely on Modal even after the local client disconnects.
    guard_fako(repo, approval, card)
    print("Fako: checking the CPU smoke receipt and preparing CV27", flush=True)
    print(align_fako.remote(repo, approval), flush=True)
    for name in ("low", "high"):
        print("Fako: training", name, flush=True)
        print(train.remote(name, f"{name}-{card}-{hours}h", card), flush=True)
    print("Fako: exporting best EMA and testing both browser models", flush=True)
    print(cpu.remote("evaluate", "direct", repo), flush=True)
    print("Fako: uploading the standalone package and reloading from Hub", flush=True)
    return publish.remote(repo, True)


@app.local_entrypoint()
def main(
    action: str = "estimate",
    trial: str = "low",
    approve: str = "",
    mode: str = "direct",
):
    if mode not in ("direct", "teacher"):
        raise ValueError(mode)
    repo = os.getenv("HF_REPO_ID", "")
    if action == "fako":
        guard_fako(repo, approve, gpu)
        receipt = json.loads(b"".join(volume.read_file("/small/passed.json")))
        if (
            receipt["upstream"] != "a4a6054db281f0f34f3d44d626a972a44560dc83"
            or receipt["metrics"]["prompts"] != 4
        ):
            raise RuntimeError("Modal smoke test required")
        print(workflow.remote(repo, approve, gpu))
    elif action == "estimate":
        print(
            f"{gpu}: USD {rates[gpu] * 3600:.3f}/GPU-hour, USD {rates[gpu] * 3600 * hours:.2f} GPU for one {hours}h timeout; CPU, RAM, storage, retries extra"
        )
    elif action == "train":
        authorize(trial, approve, gpu)
        for f in ["small/passed.json", "full/ready.json"]:
            json.loads(b"".join(volume.read_file(f)))
        print(train.remote(trial, approve, gpu))
    elif action == "publish":
        if not repo or approve != repo:
            raise ValueError("confirm destination")
        print(publish.remote(repo))
    elif action in ("prepare", "smoke", "evaluate", "validate"):
        print(cpu.remote(action, mode, repo))
    else:
        raise ValueError(action)
