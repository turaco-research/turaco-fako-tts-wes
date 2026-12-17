# Fako · Turaco Nano V2

A Cameroonian Pidgin English (`wes`) training and deployment repository. The local smoke candidate is for engineering checks only. No production V2 weights or quality improvements are claimed.

## Repository visibility

GitHub visibility is managed in the repository settings. Pushing code leaves it unchanged. Both Modal publishing paths create missing Hugging Face repositories as public and preserve the visibility of existing repositories. On a public repository, the upload becomes visible immediately, before the remote checks finish. Keep credentials in Modal Secrets and keep the training volume private.

## Fako unattended release

The approved destination is [turaco-research/turaco-fako-tts-wes](https://huggingface.co/turaco-research/turaco-fako-tts-wes). Set that exact HF_REPO_ID and use the L4. The Fako workflow below replaces the separate training, evaluation and listener-gated publication commands later in this guide. Do not start a second copy.

After staging data and the secret as described below, run the CPU smoke test. After it succeeds, deploy the controller once. Submit the job using the deployed function with Modal’s [job queue pattern](https://modal.com/docs/guide/job-queue). The submitter exits as soon as Modal returns a call ID. No local terminal or background process is required.

```sh
export MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run --detach cloud.py --action smoke
modal deploy cloud.py
python submit.py --approve fako-L4-direct
```

For recovery, first check `modal app logs turaco-nano-v2 --tail 100`, the job status in the dashboard and the latest matching checkpoint and optimizer files. Confirm that no workflow is active. The submitter checks Modal for running and queued inputs. It uses no local call receipt, project imports or .env file. The returned call ID is for diagnostics only. With unchanged inputs and a completed alignment receipt, use `python submit.py --prepared --approve fako-L4-direct`. This skips alignment and resumes the last complete checkpoint. Do not redeploy during an active run. The deployment has no schedule and scales down to zero workers.

The parent checks the smoke result, runs full alignment on one L4 (30-minute timeout, about $0.37 GPU time at timeout), then runs low and high sequentially on an L4. It selects the lowest validation loss, exports full EMA weights and codec, Q8 weights and flavor files, benchmarks on held-out text, and uploads the release in one Hub commit. Fako trains the backbone directly, so the final checkpoint contains no separate LoRA. The publisher checks remote sizes and synthesizes a WAV from the exact Hub revision and checks anonymous access for public repositories. The card reports pending listener evaluation and performance warnings. Unlike the optional listener-gated path, this automatic release does not wait for human ratings. On failure check Modal logs before retrying. The volume retains the selected trial, training history, and a published.json receipt in the winning run folder.

The controller follows Modal’s [long training example](https://github.com/modal-labs/modal-examples/blob/main/06_gpu_and_ml/long-training.py) and [deployed app lifecycle](https://modal.com/docs/guide/apps). Monitor the run in Modal, or use `modal volume get turaco-nano-v2 /full/selection.json -` after evaluation starts. The prepared volume can also use its pinned cv27.zip. Use the stage.py directory upload for other fresh volumes.

## What was measured

[Source audit](../reports/audit.json) · [Split](../reports/split.json) · [Tokenizer](../reports/tokenization.json) · [Pilot reconstruction](../reports/v1.json) · [First WASM run](../reports/smoke.json) · [Repeat](../reports/smoke-repeat.json) · [Clean rerun](../reports/smoke-fresh.json)

All 9,417 Common Voice 27.0 (2026-09-11) wes MP3s decoded, totaling 10.77212 hours. The validated pool contains 9,018 recordings and 10.27687 hours. The 51 invalidated and 348 other clips stay out of training. Five validated recordings failed duration and three were too quiet. These counts precede full alignment.

| Partition | Clips | Hours | Unique normalized prompts | Speaker IDs |
|---|---:|---:|---:|---:|
| Train | 8,096 | 9.235 | 897 | 16 |
| Validation | 467 | 0.519 | 51 | 15 |
| Test | 447 | 0.504 | 50 | 13 |

That is 89.86 / 5.18 / 4.96 percent by clips. The official train/dev/test tables cover 352/324/322 entries. The pilot used 998 clips from one ID, 0.99036 hours and 997 distinct prompts. A repeated test phrase and one extra corpus phrase explain the difference. We group punctuation and case variants together, preserve V1 training membership and put the extra prompt in validation. No exact decoded waveform or normalized prompt crosses partitions. Matching hashes do not catch every near duplicate. Speakers recur across partitions by design. This measures generalization to new sentences, not unseen speakers. Enforcing both on this heavily repeated script would discard much of the corpus.

`corpus.py` joins every clip to the duration table and checks unique membership in validated, invalidated or other. Audio is decoded to mono float32. Reject missing text or speaker, duration outside 0.5–10.1 seconds, RMS below 0.003, nonfinite RMS, over 1% samples at magnitude ≥0.999 and repeated PCM. Text gets NFKC, apostrophe, dash and whitespace normalization. Pidgin spelling is preserved. These checks cannot identify every noisy or mislabeled clip. The English Wav2Vec2 CTC alignment is approximate. Reject missing, overlapping, reversed or out-of-range word spans and sequences shorter than two words. Stop below 85% retention in either training or validation. Inspect the rejection lists and listen to boundaries across speakers before paid runs. Test text is never aligned or used for fitting.

## Model decisions

The six-layer April 2026 FlowLM, 4,000-token tokenizer, frozen LSD sampler and frozen 24 kHz Mimi codec preserve the [V1](https://huggingface.co/turaco-research/turaco-nano-tts-wes) browser contract. V1 tokenizer coverage was 101,560 tokens and zero unknowns across eligible clips. The V1 browser worker uses Phonon 0.7.1. We keep its file paths and recompute the voice state with the selected EMA model and the same pilot training clip.

The [Kyutai training guide](https://github.com/kyutai-labs/pocket-tts/blob/a4a6054db281f0f34f3d44d626a972a44560dc83/training/README.md) recommends much larger datasets for new languages. We prioritize adapting V1 and offer a separate teacher experiment. The upstream training and inference sources under vendor are from that commit with the [upstream license](../vendor/LICENSE). The wrapper in fit.py evaluates EMA weights with fixed noise, retains the minimum validation loss independently of rolling checkpoints and limits precomputation to four clips and two decoding workers. Each clip supplies its own conditioning and target via upstream word-boundary cuts with fallback for short clips. Sampling is clip-weighted, so prolific speakers have more influence.

| Trial | Initialization | Peak LR | Updates | Validation |
|---|---|---:|---:|---|
| low | V1 | 1e-5 | 1,500 | flow + EOS |
| high | V1 | 3e-5 | 1,500 | flow + EOS |
| teacher | gated 24-layer April English | 1e-5 | 1,000 | flow + EOS |
| distill | shrink best teacher to six layers | 1e-4 | 3,000 | latent MSE |

AdamW, cosine decay, 10% warmup, batch 4 × accumulation 4, EMA 0.99, validation and checkpoints every 250 steps. The direct trials each see about three passes over the available clips. These are experiments, not proven optimal settings. Depth distillation uses fully conditioned teacher targets, guidance 1 and frozen output heads. Keep the two objectives separate. Select between routes using validation listening and performance, before opening the test set.

## Local setup

Python 3.12, uv, Node 22+ with npm, Git and Rust for Q8 conversion. Run commands from this repository. For an independent checkout supply the licensed CV27 wes directory with clips and TSVs. No previous source checkout is required.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
export PYTHONPATH="$PWD/vendor"
npm ci --ignore-scripts
cp -n .env.example .env
python -m unittest -v test_pipeline
modal run cloud.py --help
```

Set CV_DIR in .env. The sample paths match the original workstation. Elsewhere build the converter using `sh build-quantizer.sh` and set QUANTIZER to `work/xn-ptts/target/release/examples/quantize`. Leave V1_DIR and CTC_DIR empty to fetch pinned public assets. Offline overrides must point to a complete V1 directory and Wav2Vec2 snapshot respectively. The local runner reads .env, while standalone shell commands need explicit paths.

```sh
python pipeline.py
python -m unittest -v test_pipeline
# Optional independent reruns using explicit paths
python corpus.py /path/to/wes work/audit-only
python token_audit.py work/audit-only /path/to/v1
python legacy.py /path/to/verified_corpus/source work/audit-only/audit.jsonl work/legacy
cmp holdout.json work/legacy/holdout.json
cmp v1-train.json work/legacy/v1-train.json
```

Smoke decodes the whole corpus, aligns 12 training and four validation clips, executes one optimizer step, starts a new process and restores the checkpoint for step two. It validates one batch per step, exports the best EMA, reloads it, synthesizes audio and benchmarks both Q8 models on four validation prompts. Results live in work/passed.json and work/smoke/eval-validation. Running again reuses completed checkpoints. Use a fresh working directory for a new training experiment. On macOS allow PyTorch shared memory for the loader subprocess.

## Modal

[Setup](https://modal.com/docs/guide) · [Volumes](https://modal.com/docs/guide/volumes) · [Secrets](https://modal.com/docs/guide/secrets) · [GPU options](https://modal.com/docs/guide/gpu) · [Pricing](https://modal.com/pricing)

1. Use `modal setup` if no profile is configured. Set HF_TOKEN locally to a fine-grained token with write access to the intended new repository and access to Kyutai weights for the teacher. Set HF_REPO_ID to owner/new-model. Keep the token out of command arguments and source control. The secret setup uploads only HF_TOKEN. If the named secret exists, manage it in Modal instead of creating it again.
2. Upload only permitted dataset files to a private volume once. Keep the same volume and run stages serially. Use a new volume for changed inputs. Configure GPU, VOLUME and MODAL_SECRET in .env. Uploading and running Modal jobs uses cloud resources.

```sh
python stage.py secret
python stage.py corpus
modal run cloud.py --action smoke
modal run --detach cloud.py --action prepare
modal volume get turaco-nano-v2 /full/train_qc.json -
modal volume get turaco-nano-v2 /full/validation_qc.json -
```

3. Confirm both CPU stages succeeded and review the estimate. At the checked L4 price of $0.000206/s, two direct jobs at three hours each cost $4.45 for GPU time. Allow roughly $7–10 total for those two jobs, four CPU cores, 16 GiB RAM per job, preprocessing and evaluation. Actual charges depend on duration, resource usage, image builds, storage and retries. This is a planning allowance, not a billing cap. A teacher and distillation pair on L40S at $0.000553/s adds up to $11.94 of GPU time for two three-hour attempts before overhead. Refresh prices before approving. No GPU throughput has been measured.

4. For manually driven runs, only after explicit cost approval run the matching commands. Each training invocation has a three-hour timeout. Each retry incurs new charges. The approval string is an operator safeguard, not access control. Restrict workspace permissions. The CLI checks smoke and preparation receipts before dispatch. Direct calls to remote functions outside the CLI bypass the local check.

```sh
modal run --detach cloud.py --action train --trial low --approve low-L4-3h
modal run --detach cloud.py --action train --trial high --approve high-L4-3h
modal run cloud.py --action validate --mode direct
# Optional separately approved teacher experiment
GPU=L40S modal run --detach cloud.py --action train --trial teacher --approve teacher-L40S-3h
GPU=L40S modal run --detach cloud.py --action train --trial distill --approve distill-L40S-3h
modal run cloud.py --action validate --mode teacher
```

The volume stores HF snapshots, alignments, Mimi latents, recipes, validation history, logs and checkpoint pairs. Inspect `modal volume get turaco-nano-v2 /full/low/progress.jsonl -`. Rerun the same approved command to resume. Upstream restores weights, EMA and optimizer and reseeds the loader using the resume step. It does not replay the exact interrupted minibatch. Modal background commits and explicit stage commits limit data loss. An abrupt shutdown may lose recent progress. Do not mix experiments on one volume.

## Evaluation and release

Set the final HF_REPO_ID before evaluation. The direct route picks the best validation EMA across low and high. The teacher route picks the best distilled EMA. Evaluate only the chosen route. The selection lock prevents switching candidates after viewing test results. Replace low below with the winning trial and substitute the configured volume name if changed.

```sh
modal run cloud.py --action evaluate --mode direct
modal volume get turaco-nano-v2 /full/selection.json -
modal volume get turaco-nano-v2 /full/low/eval-test/listening work/listening
mkdir -p work/ratings
```

The evaluator runs the SIMD WASM engine in separate Node processes with a warmup, identical seeds and 0.7 temperature. It measures load time, first generated PCM frame, generation time divided by audio duration (RTF), output length and process peak RSS including runtime allocations. It reports p50/p95 over unique prompts. These do not include network download or playback buffering. For a consumer-device check, download the selected bundle and prompts.json and run `node bench.mjs BROWSER_WEIGHTS TOKENIZER CONFIG VOICE PROMPTS EXISTING_OUTPUT_DIR` on that device. The three four-prompt M1 smoke runs varied considerably. English CTC character error was 43.82% for V1 and 48.31% for the smoke model. This proxy includes ASR and orthography errors. It cannot certify Pidgin pronunciation.

Give only the listening folder to at least three independent fluent Cameroonian Pidgin speakers. Each should rate all 100 randomized A/B files independently on 1–5 scales. For pronunciation, judge correct words and local sounds. For naturalness, judge human rhythm and artifacts. For expressiveness, judge emphasis and intonation appropriate to the sentence. Use 1 for poor, 3 for acceptable and 5 for excellent. Keep one completed CSV per rater under work/ratings. Verify independence and voice publication rights before release. The software validates complete scores and range but cannot verify who rated them.

```sh
python stage.py ratings
modal run cloud.py --action publish --approve owner/new-model
```

The optional manual publication route requires higher mean scores on all three axes and at most 10% regression in median RTF, median first frame and peak memory. Those are initial release criteria, not statistical significance tests. The publisher checks hashes, creates a public repository if absent, preserves existing visibility, uploads an allowlist in one [Hub commit](https://huggingface.co/docs/huggingface_hub/guides/upload) and verifies file sizes at the returned revision. Raw recordings, transcripts, individual ratings and optimizer states are excluded.

For the existing browser demo update the Hub owner, repository and immutable commit in src/speech/assets.ts. Verify sizes against browser/manifest.json and invalidate any old cache keys. The four paths are browser/model.q8.gguf, browser/config.json, tokenizer.json and voice.safetensors. The quantizer omits the Mimi speaker encoder. Use `voice.safetensors` for the default flavor or select another conditioning file from `voices.json`. Public browser access requires readable assets. Never embed a private token in browser code. Check playback, cancellation, offline caching and actual mobile latency before rollout.
