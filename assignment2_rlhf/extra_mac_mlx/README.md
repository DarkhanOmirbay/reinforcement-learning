# Extra: DPO written by hand in MLX (Apple Silicon)

The first version of this assignment, built to run on a MacBook M1 Pro (32 GB). It has
the same task and data as the main notebook, but the DPO loss and the training loop are
written out by hand in [MLX](https://github.com/ml-explore/mlx) instead of using TRL's
`DPOTrainer`.

**Status: smoke-tested only.** Short runs (3–6 steps) confirmed that the loss, the
adapters and the evaluation work. The full runs were stopped because they kept the
laptop busy for over an hour and made it lag. **The reported results come from
`../assignment2_sft_dpo.ipynb`** (Colab T4). This version starts DPO straight from the
instruct model, with no SFT stage.

## What is here

| file | what it does |
|---|---|
| [dpo.py](dpo.py) | DPO / RPO: reference log-probs computed once, LoRA on a 4-bit model, the loss, the training loop |
| [eval.py](eval.py) | execution accuracy on the four test sets (MLX batched generation) |
| [common.py](common.py) | prompt, SQL extraction, read-only SQL execution, result comparison |
| [plot.py](plot.py), [table.py](table.py), [run_all.sh](run_all.sh) | curves, results table, whole pipeline |
| `data/` | the 13 SQLite databases, the course's DPO pairs, the test sets |
| `outputs/eval/0.6B/base/` | the one finished measurement: zero-shot 4-bit Qwen3-0.6B, 3.0 / 6.5 / 3.8 / 5.0 % |

## Why MLX

bitsandbytes, the usual QLoRA library, does not support the Apple GPU. MLX quantizes
natively: `mlx_lm convert -q` makes a 4-bit copy of the model, and LoRA layers go on top.

## Things that were checked

- **Loss at step 1 is exactly log 2 = 0.693.** LoRA's B matrix starts at zero, so the
  policy equals the reference at the start and every implicit reward is 0.
- **One prompt pass per pair.** Chosen and rejected share the prompt (~95% of the
  tokens). The prompt runs once, its keys and values are reused for both answers, and the
  answers run as a batch. This is 1.6× faster, with identical log-probs and gradients
  (checked in float32 to 2·10⁻⁵).
- **float32 instead of bf16.** M1 has no bf16 hardware, so float32 is just as fast.
  bf16 rounding changed the log-prob of a 40-token answer by up to 6 nats, which is too
  much noise for DPO's β = 0.1 margins.
- Measured on the M1 Pro: 0.9 s per pair (forward + backward), 5 GB peak memory.

## Run

```bash
cd extra_mac_mlx
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
python dpo.py --max-steps 3 --n-pairs 100 --out outputs/smoke     # 1-minute check
bash run_all.sh                  # full: baseline, DPO, DPO + RPO, evals (~1.5 h, laptop busy)
```

`run_all.sh` downloads Qwen3-0.6B and makes the 4-bit copy in `models/` on its first run.
