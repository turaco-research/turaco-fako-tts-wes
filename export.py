import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from corpus import digest, rows, write
from fit import best


def export(root, name, base, repo):
    import torch
    from pocket_tts import TTSModel, export_model_state

    torch.set_num_threads(4)
    dest = root / name / "bundle"
    browser = dest / "browser"
    browser.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best(root / name), dest / "model.safetensors")
    shutil.copyfile(base / "tokenizer.json", dest / "tokenizer.json")
    shutil.copyfile("config.json", browser / "config.json")
    spec = yaml.safe_load(Path("wes.yaml").read_text())
    for directory, path in [
        (f"hf://{repo}", dest / "wes.yaml"),
        (dest, root / name / "local.yaml"),
    ]:
        spec["weights_path"] = f"{directory}/model.safetensors"
        spec["flow_lm"]["lookup_table"]["tokenizer_path"] = (
            f"{directory}/tokenizer.json"
        )
        path.write_text(yaml.safe_dump(spec))
    model = TTSModel.load_model(config=root / name / "local.yaml", temp=0.3)
    write(
        root / name / "architecture.json",
        dict(parameters=sum(t.numel() for t in model.parameters())),
    )
    prompt = next(
        r
        for r in rows(root / "eligible.jsonl")
        if r["seen"] and r["path"].endswith("/common_voice_wes_41315037.mp3")
    )
    export_model_state(
        model.get_state_for_audio_prompt(prompt["path"]), dest / "voice.safetensors"
    )
    state = model.get_state_for_audio_prompt(str(dest / "voice.safetensors"))
    torch.manual_seed(3407)
    audio = (
        model.generate_audio(
            state, rows(root / "validation_aligned.jsonl")[0]["transcript"]
        )
        .flatten()
        .numpy()
    )
    if not len(audio) or not np.isfinite(audio).all() or abs(audio).max() < 1e-5:
        raise ValueError("invalid audio")
    q = browser / "model.q8.gguf"
    subprocess.run(
        [
            os.environ["QUANTIZER"],
            dest / "model.safetensors",
            q,
            "--quant",
            "q8_0",
            "--no-mimi-encoder",
        ],
        check=True,
    )
    if (
        q.stat().st_size != 177252320
        or (dest / "model.safetensors").stat().st_size != 438033312
    ):
        raise ValueError("architecture size changed")
    files = [
        "model.safetensors",
        "voice.safetensors",
        "tokenizer.json",
        "browser/config.json",
        "browser/model.q8.gguf",
        "wes.yaml",
    ]
    write(
        browser / "manifest.json",
        {
            f: dict(
                bytes=(dest / f).stat().st_size, sha256=digest((dest / f).read_bytes())
            )
            for f in files
        },
    )
    return dest


if __name__ == "__main__":
    export(
        Path(sys.argv[1]).resolve(),
        sys.argv[2],
        Path(sys.argv[3]).resolve(),
        os.getenv("HF_REPO_ID", "local/smoke"),
    )
