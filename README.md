# Turaco Fako

**Cameroon Pidgin English speech synthesis · 16 flavors · 24 kHz**

[Model and audio samples](https://huggingface.co/turaco-research/turaco-fako-tts-wes) · [Evaluation data](https://huggingface.co/turaco-research/turaco-fako-tts-wes/blob/main/evaluation.json) · [Training guide](docs/training.md)

Fako is a compact text-to-speech model for Cameroon Pidgin English (WES). It is part of the Turaco family, a research initiative building language tools for underrepresented African languages. We wanted to give listeners more choice in how Pidgin sounds on their devices while keeping the download small enough for a browser.

Fako keeps the six-layer speech model and 24 kHz codec together in a single checkpoint. Each flavor uses a small conditioning file. Switching flavors reuses the same weights.

## Generate your first sentence

Use Python 3.12 and Git. From the root of this checkout on macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ./vendor soundfile pyyaml
python infer.py "How you dey?" --flavor fako-03 --out fako.wav
```

The first call downloads the model, tokenizer, configuration and selected flavor from Hugging Face. Subsequent calls reuse the cache. To run offline after downloading the files, set `HF_HUB_OFFLINE=1`. No GPU or training corpus is needed.

## Choose a flavor

```sh
python infer.py --list-flavors
python infer.py "I di go for ma wok." --out default.wav
python infer.py "I di go for ma wok." --flavor fako-16 --out alternate.wav
python infer.py "I di go for ma wok." --flavor reference.wav --out custom.wav
```

Fako’s 16 flavors are subtle variations in delivery. They can sound very similar, especially on short lines. Each uses a reference from a different anonymous speaker ID in the training split. The default is `fako-01`. The numbers carry no demographic meaning. Each link below plays the same synthesized line, “We no di hear you fine.”

| Flavor | Flavor | Flavor | Flavor |
| --- | --- | --- | --- |
| [fako-01](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-01.wav) | [fako-02](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-02.wav) | [fako-03](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-03.wav) | [fako-04](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-04.wav) |
| [fako-05](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-05.wav) | [fako-06](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-06.wav) | [fako-07](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-07.wav) | [fako-08](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-08.wav) |
| [fako-09](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-09.wav) | [fako-10](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-10.wav) | [fako-11](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-11.wav) | [fako-12](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-12.wav) |
| [fako-13](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-13.wav) | [fako-14](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-14.wav) | [fako-15](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-15.wav) | [fako-16](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/samples/fako-16.wav) |


Use a clean recording of one speaker for custom conditioning. Only use voices you have permission to reproduce. The reference stays on the device. Label generated speech as synthetic.

## What changed from Nano?

| Measurement | Nano V1 | Fako |
| --- | ---: | ---: |
| Training clips | 897 | 8,096 |
| Training speaker IDs | 1 | 16 |
| FP32 weight file | 438.03 MB | 438.03 MB |
| Browser weight file | 177.25 MB | 177.25 MB |
| Median first audio | 164.5 ms | 168.0 ms |
| Median real-time factor | 0.762 | 0.775 |
| Peak process memory | 539.4 MiB | 537.2 MiB |
| English ASR character error rate | 49.36% | 48.19% |

Both releases ran on 50 held-out prompts with matched seeds in Phonon 0.7.1, Node WebAssembly SIMD, on a four-core Modal CPU worker. A real-time factor below 1 means synthesis finished faster than playback. The measurements cover the default flavor only. Fako was slightly slower on this run. English ASR can misinterpret correct Pidgin. Native-speaker ratings for pronunciation, naturalness and expressiveness remain open.

![Default flavor runtime measurements](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/benchmark.svg)

## Data and training

We decoded 9,417 Common Voice 27.0 WES recordings and retained 9,010 validated clips after quality checks. We grouped repeated sentences across speakers, keeping each normalized prompt in one partition. Speakers overlap across splits. The evaluation measures unseen text within this speaker population.

| Split | Clips | Hours | Distinct prompts |
| --- | ---: | ---: | ---: |
| Train | 8,096 | 9.235 | 897 |
| Validation | 467 | 0.519 | 51 |
| Test | 447 | 0.504 | 50 |

Two independent 1,500-step trials used AdamW and a cosine learning-rate schedule. Peak learning rates of 1e-5 and 3e-5 reached validation objectives of 0.333854 and 0.321464 respectively. The second trial’s final moving-average checkpoint won. Validation loss measures the training objective, not listener preference.

![Training and validation objectives](https://huggingface.co/turaco-research/turaco-fako-tts-wes/resolve/main/training_curves.svg)

[Audit](reports/audit.json) · [Split counts](reports/split.json) · [Tokenizer coverage](reports/tokenization.json) · [Selected recipe](https://huggingface.co/turaco-research/turaco-fako-tts-wes/blob/main/training.yaml)

## Reproduction and deployment

| Task | Entry point |
| --- | --- |
| Audit and align audio | [corpus.py](corpus.py), [prepare.py](prepare.py) |
| Train, resume and select | [fit.py](fit.py), [cloud.py](cloud.py) |
| Export full and Q8 weights | [export.py](export.py) |
| Build flavors and samples | [voices.py](voices.py) |
| Benchmark and publish | [evaluate.py](evaluate.py), [pipeline.py](pipeline.py) |

See the [training guide](docs/training.md) for environment setup, automated tests, Modal deployment, recovery and release checks. For browser inference, load the Q8 model, browser config, tokenizer and one flavor’s conditioning file from the same Hub revision. [Flavor catalog](https://huggingface.co/turaco-research/turaco-fako-tts-wes/blob/main/voices.json) provides paths, byte counts and SHA-256 digests.

## License and attribution

Turaco Research fine-tuned [Turaco Nano V1](https://huggingface.co/turaco-research/turaco-nano-tts-wes), derived from [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts), on Cameroon Pidgin speech. The full weights and browser conversion are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [model card](https://huggingface.co/turaco-research/turaco-fako-tts-wes#license-distribution-and-attribution) for author credits. Code is [MIT](LICENSE), including the separately [licensed upstream source](vendor/LICENSE). The CC0 Common Voice source recordings are excluded.
