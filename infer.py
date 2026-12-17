"""Generate speech using only the standalone Fako Hub package."""

from pathlib import Path
import tempfile
import yaml
import soundfile as sf
from huggingface_hub import snapshot_download
from pocket_tts import TTSModel

REPO = "turaco-research/turaco-fako-tts-wes"


def synthesize(text, output, revision="main", repo=REPO):
    root = Path(
        snapshot_download(
            repo,
            revision=revision,
            allow_patterns=[
                "wes.yaml",
                "model.safetensors",
                "voice.safetensors",
                "tokenizer.json",
            ],
        )
    )
    spec = yaml.safe_load((root / "wes.yaml").read_text())
    spec["weights_path"] = str(root / "model.safetensors")
    spec["flow_lm"]["lookup_table"]["tokenizer_path"] = str(root / "tokenizer.json")
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "wes.yaml"
        config.write_text(yaml.safe_dump(spec))
        model = TTSModel.load_model(config=config, temp=0.3)
        voice = model.get_state_for_audio_prompt(str(root / "voice.safetensors"))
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
    parser.add_argument("text")
    parser.add_argument("--out", default="fako.wav")
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    synthesize(args.text, args.out, args.revision)
