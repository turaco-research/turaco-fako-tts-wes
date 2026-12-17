"""Generate speech using only the standalone Fako Hub package."""

from pathlib import Path
import tempfile
import hashlib
import json
import yaml
import soundfile as sf
from huggingface_hub import snapshot_download
from pocket_tts import TTSModel

REPO = "turaco-research/turaco-fako-tts-wes"


PRESETS = tuple(f"fako-{i:02d}" for i in range(1, 17))


def resolve_voice(value):
    name = str(value or "fako-01")
    if name in PRESETS:
        return (
            "voice.safetensors" if name == "fako-01" else f"voices/{name}.safetensors"
        )
    path = Path(name).expanduser()
    if not path.is_file():
        raise ValueError(
            f"{name}: choose fako-01 through fako-16 or a local audio/voice file"
        )
    return path.resolve()


def synthesize(text, output, revision="main", repo=REPO, voice_path=None):
    voice = resolve_voice(voice_path)
    if isinstance(voice, Path) and voice == Path(output).resolve():
        raise ValueError("Choose a different output path")
    root = Path(
        snapshot_download(
            repo,
            revision=revision,
            allow_patterns=[
                "wes.yaml",
                "model.safetensors",
                *([voice, "voices.json"] if isinstance(voice, str) else []),
                "tokenizer.json",
            ],
        )
    )
    if isinstance(voice, str):
        path = root / voice
        if (root / "voices.json").exists():
            expected = json.loads((root / "voices.json").read_text())["voices"][
                str(voice_path or "fako-01")
            ]
            if (
                expected["file"] != voice
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]
            ):
                raise ValueError("Voice checksum mismatch")
        voice = path
    spec = yaml.safe_load((root / "wes.yaml").read_text())
    spec["weights_path"] = str(root / "model.safetensors")
    spec["flow_lm"]["lookup_table"]["tokenizer_path"] = str(root / "tokenizer.json")
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "wes.yaml"
        config.write_text(yaml.safe_dump(spec))
        model = TTSModel.load_model(config=config, temp=0.3)
        voice = model.get_state_for_audio_prompt(voice)
        samples = model.generate_audio(voice, text).detach().cpu().flatten()
        if (
            not samples.numel()
            or not samples.isfinite().all()
            or samples.abs().max() < 1e-5
        ):
            raise RuntimeError("invalid Hub reload audio")
        sf.write(output, samples.numpy(), model.sample_rate)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?")
    parser.add_argument("--list-voices", action="store_true")
    parser.add_argument("--out", default="fako.wav")
    parser.add_argument(
        "--voice",
        help="fako-01 through fako-16, local reference audio or a Fako voice .safetensors file (default: packaged voice)",
    )
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    if args.list_voices:
        print("\n".join(PRESETS))
        raise SystemExit
    if not args.text:
        parser.error("Provide text or --list-voices")
    try:
        synthesize(args.text, args.out, args.revision, voice_path=args.voice)
    except ValueError as exc:
        parser.error(str(exc))
