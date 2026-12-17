"""Build anonymous training-only voice states and synthetic comparison clips."""

import sys
import tempfile
from pathlib import Path

import soundfile as sf
import torch
import yaml
from pocket_tts import TTSModel, export_model_state

from corpus import digest, rows, write

LINE = "We no di hear you fine."


def build(root, manifest, dest):
    torch.set_num_threads(4)
    for folder in ("voices", "samples"):
        (dest / folder).mkdir(parents=True, exist_ok=True)
    spec = yaml.safe_load((root / "wes.yaml").read_text())
    spec["weights_path"] = str(root / "model.safetensors")
    spec["flow_lm"]["lookup_table"]["tokenizer_path"] = str(root / "tokenizer.json")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "wes.yaml"
        cfg.write_text(yaml.safe_dump(spec))
        model = TTSModel.load_model(config=cfg, temp=0.3)
    groups = {}
    for r in rows(manifest):
        if r["seen"] and r["group"] == "validated" and not r["reason"]:
            groups.setdefault(r["speaker"], []).append(r)
            if r["path"].endswith("/common_voice_wes_41315037.mp3"):
                first = r["speaker"]
    assert len(groups) == 16
    data = {}
    for i, k in enumerate([first] + sorted(set(groups) - {first}), 1):
        name = f"fako-{i:02d}"
        file = "voice.safetensors" if i == 1 else f"voices/{name}.safetensors"
        path = root / file if i == 1 else dest / file
        if i != 1:
            ref = min(
                groups[k],
                key=lambda r: (
                    r["clipping"] > 0,
                    not 0.02 < r["rms"] < 0.16,
                    abs(r["duration"] - 5),
                    r["pcm"],
                ),
            )
            export_model_state(model.get_state_for_audio_prompt(ref["path"]), path)
        state = model.get_state_for_audio_prompt(str(path))
        torch.manual_seed(3407)
        audio = model.generate_audio(state, LINE).detach().flatten()
        if (
            not audio.isfinite().all()
            or audio.abs().max() < 0.001
            or not 1 < len(audio) / 24000 < 12
        ):
            raise ValueError(name)
        sample = f"samples/{name}.wav"
        sf.write(dest / sample, audio.numpy(), 24000)
        data[name] = dict(
            file=file,
            bytes=path.stat().st_size,
            sha256=digest(path.read_bytes()),
            sample=sample,
        )
        print(name, len(audio) / 24000, path.stat().st_size, flush=True)
    assert len({r["sha256"] for r in data.values()}) == 16
    write(dest / "voices.json", dict(text=LINE, voices=data))


if __name__ == "__main__":
    build(*(Path(f).resolve() for f in sys.argv[1:]))
