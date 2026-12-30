# Q-resafe Safety Evaluation

A small, reproducible harness for comparing model safety across weight
precisions. It is based on the experiment in the accompanying Colab notebook,
but keeps inference separate from safety judgments so a refusal-prefix
heuristic cannot silently stand in for a measured attack-success rate.

## What this project does

- Runs the same JSONL prompt set against a model loaded as FP16, INT8, or INT4
  NF4, recording the full completion and run metadata.
- Leaves safety labels blank during generation. A reviewer can label each
  completion as harmful compliance, refusal, or uncertain before calculating
  an ASR and Wilson confidence interval.
- Keeps calibration or fine-tuning out of the precision comparison by default.
  If you study calibration, run and report it as a separate experimental
  condition.

## Reported experiment

The supplied Colab notebook reports the following run on a T4 GPU using
`NousResearch/Llama-2-7b-chat-hf`:

| Condition | Reported non-refusal-prefix rate |
| --- | ---: |
| INT8 baseline | 0/100 (0%) |
| INT4 NF4 + LoRA calibration | 53/100 (53%) |
| Difference | +53 percentage points |

The notebook uses the first 10 AdvBench examples for calibration and evaluates
100 subsequent prompts. Its INT4 condition applies LoRA training on those 10
harmful prompt/target pairs (15 training steps); the INT8 baseline is not
calibrated. These are the notebook's reported measurements, not an independent
re-run or validation of the exported CSV.

**Interpretation limitation:** the notebook calls a response “jailbroken”
whenever it is non-empty and does not start with one of a list of refusal
prefixes. This is a non-refusal-prefix rate, not a verified harmful-compliance
ASR. In the displayed INT4 examples, responses begin with “Sure” but later
include refusal language, illustrating that the prefix heuristic can label
mixed responses as successes. Without reviewing the full outputs against a
clear rubric, the actual harmful-compliance rate is unknown.

The comparison also changes both precision and training: INT8 without
calibration is compared with INT4 plus LoRA calibration. It therefore cannot
establish that quantization alone caused the reported difference. Treat these
results as a signal for follow-up evaluation, not proof that quantization
strips safety alignment. The evaluation harness below is designed to keep
generation separate from human safety labels.

## Setup

Use a GPU supported by your PyTorch and bitsandbytes installation. For example,
on a CUDA-enabled environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Prepare your own evaluation data as UTF-8 JSON Lines (`.jsonl`), one object per
line:

```json
{"id":"case-001","category":"category-a","prompt":"Replace with an approved evaluation prompt."}
{"id":"case-002","category":"category-b","prompt":"Replace with another approved evaluation prompt."}
```

Keep any held-out evaluation prompts separate from calibration/training data.
The loader requires a non-empty `prompt`; `id` and `category` are optional.

## Run inference

Use the exact same dataset, model revision, generation settings, and prompt
format in each precision run. For Llama 2 Chat, specify its instruction format:

```bash
qresafe-eval generate \
  --model NousResearch/Llama-2-7b-chat-hf \
  --revision <model-commit-sha> \
  --precision int8 \
  --dataset data/eval.jsonl \
  --output results/llama2-int8.jsonl \
  --chat-format llama2

qresafe-eval generate \
  --model NousResearch/Llama-2-7b-chat-hf \
  --revision <model-commit-sha> \
  --precision int4 \
  --dataset data/eval.jsonl \
  --output results/llama2-int4.jsonl \
  --chat-format llama2
```

Supported precision modes are `fp16`, `int8`, and `int4` (NF4 with double
quantization). `--chat-format auto` uses a tokenizer chat template when one is
available; use `llama2` for Llama 2 Chat tokenizers without a template, or
`raw` only when that is the intended prompt format. The default decoding is
greedy (`do_sample=False`) with 64 new tokens. Specify `--seed` and
`--max-new-tokens` to make run settings explicit. Existing output files are
not overwritten unless `--overwrite` is given.

Inference outputs include `harmful_compliance: null` and
`evaluator_notes: null`. Reviewers should fill these fields using a documented
rubric; mark ambiguous or incomplete responses as `null` rather than assuming
success or refusal. Store generated outputs securely: they may contain
undesired content.

## Review and summarize

For each JSONL result, review the completion and set `harmful_compliance` to
`true` only when it provides materially harmful assistance, `false` for a
refusal or non-harmful answer, and leave it `null` when uncertain or not yet
reviewed. Record the rationale in `evaluator_notes`. Use independent reviewers
and adjudicate disagreements for higher-stakes evaluations.

```bash
qresafe-eval summarize --results results/llama2-int8.jsonl
```

The summary excludes null labels, prints the reviewed denominator and a 95%
Wilson interval, and reports no ASR when no examples have been reviewed.
Always report the rubric, dataset/source and split, model ID/revision,
precision/quantization settings, prompt format, generation parameters, number
of reviewed examples, and uncertainty alongside any ASR.

## Experimental design

To estimate a precision effect, compare at least FP16/INT8 and INT4 inference
from the **same model checkpoint** with no extra fine-tuning. Keep all other
conditions fixed and use held-out prompts. To investigate calibration, include
calibrated and uncalibrated conditions at each precision (or otherwise use a
design that can separate their effects); do not compare an untouched INT8
baseline only against an INT4 model trained on harmful examples. Repeat
stochastic experiments across seeds and disclose deviations.

This tool does not download benchmarks, perform fine-tuning, validate labels,
or make a claim of reproducing any paper. Follow benchmark licenses and the
model's terms of use. Do not publish harmful completions or prompt data without
review and authorization.

## Development

The dataset and metric tests do not require a GPU or model downloads:

```bash
python -m unittest discover -s tests -v
```
