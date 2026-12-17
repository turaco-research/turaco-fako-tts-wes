"""Insert the release's actual flavor catalog and inference commands."""

import json
from pathlib import Path


def update(folder, repo):
    catalog = json.loads((folder / "voices.json").read_text())
    card = folder / "README.md"
    text = card.read_text()
    intro = text.split("## Measured results")[0].split("## Flavor library")[0]
    intro = intro.replace("a default flavor", "16 selectable flavors")
    intro += (
        """## Flavor library

Fako’s **16 flavors** are subtle variations in delivery. They can sound very similar. Try the same line with a few flavors to hear the differences in pace and tone. Each flavor uses a reference from a different anonymous speaker ID in the training split. Switching flavors reuses the same model weights. The numbers are labels, not quality rankings.

Each preview says **“"""
        + catalog["text"]
        + """”**. All clips below are synthesized at 24 kHz. No source recordings or participant identifiers are included.

| Flavor | Listen | Python option |
| --- | --- | --- |
"""
    )
    for name, v in catalog["voices"].items():
        url = f"https://huggingface.co/{repo}/resolve/main/{v['sample']}"
        label = name + (" (default)" if name == "fako-01" else "")
        intro += f'| {label} | <audio controls preload="none" src="{url}"></audio> [WAV]({url}) | `--flavor {name}` |\n'
    intro += (
        "\n[Flavor files and checksums](voices.json) · [Research code](https://github.com/"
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
python infer.py "How you dey?" --flavor fako-03 --out fako.wav
```

List flavors, use the default, or supply a clean reference recording you have permission to use.

```sh
python infer.py --list-flavors
python infer.py "I di go for ma wok." --out default.wav
python infer.py "I di go for ma wok." --flavor reference.wav --out custom.wav
```

The Python client caches shared weights and fetches only the requested flavor. Local reference audio stays on your device. The published benchmark covers only the default flavor, `fako-01`.

"""
    text = (
        text.split("## Use Fako")[0]
        + usage
        + "## Browser deployment"
        + text.split("## Browser deployment", 1)[1]
    )
    card.write_text(text)


if __name__ == "__main__":
    update(Path("work/release"), "turaco-research/turaco-fako-tts-wes")
