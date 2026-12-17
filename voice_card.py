"""Insert the release's actual voice catalog and inference commands."""

import json
from pathlib import Path


def update(folder, repo):
    catalog = json.loads((folder / "voices.json").read_text())
    card = folder / "README.md"
    text = card.read_text().replace(
        "a ready-to-use voice", "16 selectable voice presets"
    )
    intro = text.split("## Measured results")[0].split("## Voice library")[0]
    intro += (
        """## Voice library

Fako offers **16 synthetic voice presets**, one per anonymous speaker ID in the training split. Switch voices without retraining or downloading a different model. The same text can be played in multiple voices for dialogue, narration or comparison. The presets vary in pace and tone, and some may sound similar. They are numbered for selection, not ranked by quality.

Each preview says **“"""
        + catalog["text"]
        + """”**. All clips below are synthesized at 24 kHz. No source recordings or participant identifiers are included.

| Voice | Listen | Python option |
| --- | --- | --- |
"""
    )
    for name, v in catalog["voices"].items():
        url = f"https://huggingface.co/{repo}/resolve/main/{v['sample']}"
        label = name + (" (default)" if name == "fako-01" else "")
        intro += f'| {label} | <audio controls preload="none" src="{url}"></audio> [WAV]({url}) | `--voice {name}` |\n'
    intro += (
        "\n[Preset files and checksums](voices.json) · [Research code](https://github.com/"
        + repo
        + ")\n\n"
    )
    text = intro + "## Measured results" + text.split("## Measured results", 1)[1]
    usage = f"""## Use Fako

Use Python 3.12 and Git in a fresh directory. On macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub
hf download {repo} infer.py requirements.txt --local-dir .
python -m pip install -r requirements.txt
python infer.py "How you dey?" --voice fako-03 --out fako.wav
```

List presets, use the default, or supply a clean reference recording you have permission to use:

```sh
python infer.py --list-voices
python infer.py "I di go for ma wok." --out default.wav
python infer.py "I di go for ma wok." --voice my_voice.wav --out custom.wav
```

The Python client caches shared weights and fetches only the requested preset. Local reference audio stays on your device. The benchmark below or above concerns the original default voice only.

"""
    text = (
        text.split("## Use Fako")[0]
        + usage
        + "## Browser deployment"
        + text.split("## Browser deployment", 1)[1]
    )
    card.write_text(
        text.replace(
            "The benchmark below or above concerns", "The published benchmark covers"
        ).replace(
            "The browser package totals",
            "With the default voice, the browser package totals",
        )
    )


if __name__ == "__main__":
    update(Path("work/release"), "turaco-research/turaco-fako-tts-wes")
