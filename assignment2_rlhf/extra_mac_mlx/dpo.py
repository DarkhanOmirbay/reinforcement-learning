"""
HW2: Direct Preference Optimization (DPO) with QLoRA on Apple Silicon (MLX).
The loss is written out by hand, no trainer library, so every term is visible.

DPO as reinforcement learning. RLHF maximizes reward under a KL leash:
    max_pi  E_y~pi [ r(x, y) ]  -  beta * KL( pi(.|x) || pi_ref(.|x) )
The optimum has a closed form, pi*(y|x) = pi_ref(y|x) * exp(r(x, y) / beta) / Z(x), so
every policy defines an implicit reward
    r(x, y) = beta * log( pi(y|x) / pi_ref(y|x) ) + beta * log Z(x).
Put it into the Bradley-Terry preference model P(y_w > y_l) = sigmoid(r_w - r_l): Z(x)
cancels, and maximizing the likelihood of the preferences becomes
    loss = -log sigmoid( beta * [ (log pi(y_w) - log pi_ref(y_w))
                                - (log pi(y_l) - log pi_ref(y_l)) ] )
No reward model, no sampling during training: a classification loss on pairs.

Pairs (data/dpo_pairs.jsonl, 1650): chosen = the gold SQL, rejected = a wrong query
(executed, returns other rows or fails) sampled from a Qwen3-1.7B SFT model. For our
model the pairs are off-policy: someone else's mistakes.

QLoRA. The base weights are 4-bit (made by `mlx_lm convert -q`) and frozen; LoRA
adapters B*A on all 7 linear layers of every block are the only trained weights.
(bitsandbytes, the usual QLoRA library, has no Apple GPU support; MLX quantizes natively.)
The reference policy is the same 4-bit model without adapters. It never changes,
so its log-probs are computed once, before training, instead of at every step.
B starts at zero, so at step 1 policy == reference and the loss is exactly log 2 = 0.693.

RPO (--rpo-alpha): DPO only sees the gap chosen - rejected and can push *both* down
(rewards/chosen < 0: the model unlearns the gold answer too). RPO adds
alpha * NLL(chosen), per token, which anchors the chosen answer. With an instruct
model that never saw this task it also teaches the answer format (bare SQL + <|im_end|>).

Run from hw2/:
  python dpo.py --out outputs/dpo                          # plain DPO
  python dpo.py --rpo-alpha 1.0 --out outputs/dpo_rpo      # DPO + NLL(chosen)
  python dpo.py --max-steps 3 --n-pairs 100 --out outputs/smoke   # demo

How to read the log:
  loss                   the loss above (+ alpha * NLL with RPO); starts at 0.693
  rew_ch, rew_rj         beta * (log pi - log pi_ref) of chosen / rejected
  margin                 rew_ch - rew_rj; should grow
  acc                    fraction of pairs where chosen scores above rejected
  eval_* (held-out 5%)   never trained on; the honest numbers
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

from common import END, clean_sql, load_jsonl, prompt_text

LORA_KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def encode(tok, pairs, max_length):
    """Token ids (prompt, chosen, rejected); both answers end with <|im_end|>."""
    out = []
    for p in pairs:
        prompt = tok.encode(prompt_text(tok, p["db"], p["question"]), add_special_tokens=False)
        ch, rj = (tok.encode(clean_sql(p[k]) + END, add_special_tokens=False) for k in ("chosen", "rejected"))
        if len(prompt) + max(len(ch), len(rj)) <= max_length:
            out.append((prompt, ch, rj))
    return out


class PrefixCache:
    """KV cache of one attention layer that concatenates instead of writing into a
    preallocated buffer (as mlx_lm's KVCache does), so gradients flow through it."""

    def __init__(self):
        self.keys = self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        if self.keys is not None:
            keys = mx.concatenate([self.keys, keys], axis=2)
            values = mx.concatenate([self.values, values], axis=2)
        self.keys, self.values, self.offset = keys, values, keys.shape[2]
        return keys, values

    def make_mask(self, n, **kwargs):
        return "causal" if n > 1 else None      # MLX aligns "causal" to the end of the keys


def completion_logps(model, prompt, completions):
    """log pi(completion | prompt) summed over the completion tokens, one per completion,
    and the token counts.

    Chosen and rejected share the prompt (~95% of the tokens), so the prompt runs once,
    its keys/values are repeated for each completion, and only the completions run as a
    batch: 1.6x faster than a padded batch of full sequences, same numbers (checked in
    float32 to 2e-5, gradients included)."""
    n, T = len(completions), max(len(c) for c in completions)
    cache = [PrefixCache() for _ in model.layers]
    model.model(mx.array([prompt[:-1]]), cache=cache)
    for c in cache:
        c.keys, c.values = mx.repeat(c.keys, n, axis=0), mx.repeat(c.values, n, axis=0)
    # the hidden state at position i predicts token i+1: inputs are the last prompt
    # token + the completion minus its last token, targets are the completion
    inputs = mx.array([[prompt[-1]] + c[:-1] + [0] * (T - len(c)) for c in completions])
    targets = mx.array([c + [0] * (T - len(c)) for c in completions])
    h = model.model(inputs, cache=cache)
    logits = model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h)
    tok_logp = -nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="none")
    lens = mx.array([len(c) for c in completions])
    mask = mx.arange(T)[None, :] < lens[:, None]
    return (tok_logp * mask).sum(axis=1), lens


def dpo_loss(model, prompt, chosen, rejected, ref, beta, rpo_alpha):
    """ref = reference log-probs (chosen, rejected). Returns loss and the two implicit rewards."""
    logp, n = completion_logps(model, prompt, [chosen, rejected])
    rew_ch = beta * (logp[0] - ref[0])
    rew_rj = beta * (logp[1] - ref[1])
    loss = -nn.log_sigmoid(rew_ch - rew_rj)
    if rpo_alpha:
        loss = loss + rpo_alpha * (-logp[0] / n[0])
    return loss, rew_ch, rew_rj


def summarize(stats, prefix=""):
    loss, rc, rr = (sum(s[i] for s in stats) / len(stats) for i in range(3))
    acc = sum(s[1] > s[2] for s in stats) / len(stats)
    return {f"{prefix}loss": loss, f"{prefix}rewards/chosen": rc, f"{prefix}rewards/rejected": rr,
            f"{prefix}rewards/margins": rc - rr, f"{prefix}rewards/accuracies": acc}


def evaluate(model, data, refs, args):
    stats = []
    for (p, c, r), ref in zip(data, refs):
        out = dpo_loss(model, p, c, r, ref, args.beta, args.rpo_alpha)
        mx.eval(out)
        stats.append(tuple(x.item() for x in out))
    return summarize(stats, "eval_")


def save_adapter(model, out, lora_params):
    """The format `mlx_lm.load(model, adapter_path=out)` reads (used by eval.py)."""
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    (out / "adapter_config.json").write_text(json.dumps(
        {"fine_tune_type": "lora", "num_layers": len(model.layers), "lora_parameters": lora_params}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B-4bit", help="4-bit MLX model (see README)")
    ap.add_argument("--out", default="outputs/dpo")
    ap.add_argument("--beta", type=float, default=0.1, help="KL strength: how far pi may drift from pi_ref")
    ap.add_argument("--rpo-alpha", type=float, default=0.0, help="weight of NLL(chosen); 0 = plain DPO")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (demo)")
    ap.add_argument("--grad-accum", type=int, default=16, help="pairs per optimizer step")
    ap.add_argument("--r", type=int, default=16, help="LoRA rank")
    ap.add_argument("--alpha", type=int, default=32, help="LoRA scaling; update is scaled by alpha/r")
    ap.add_argument("--n-pairs", type=int, help="use only the first N pairs (quick runs)")
    ap.add_argument("--max-length", type=int, default=1536, help="tokens; prompts (schema) are up to ~1000")
    ap.add_argument("--eval-steps", type=int, default=25)
    ap.add_argument("--log-steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    mx.random.seed(args.seed)
    out = Path(args.out)

    model, tok = load(args.model)
    # Activations in float32, not bf16: M1 has no bf16 hardware, so float32 costs the same
    # here, and bf16 rounding moved the log-prob of a 40-token answer by up to 6 nats.
    model.set_dtype(mx.float32)
    assert len(tok.encode(END, add_special_tokens=False)) == 1, f"{END} is not a single token"

    # --- data: the first 5% of the pairs are held out ----------------------------
    pairs = load_jsonl("dpo_pairs")[: args.n_pairs]
    n_eval = max(20, len(pairs) // 20)
    dev, train = encode(tok, pairs[:n_eval], args.max_length), encode(tok, pairs[n_eval:], args.max_length)
    print(f"pairs: {len(train)} train, {len(dev)} eval (dropped {len(pairs) - len(train) - len(dev)} "
          f"over {args.max_length} tokens)")
    ex = pairs[n_eval]
    print(f"\nexample:\n  question: {ex['question']}\n  chosen  : {ex['chosen']}\n"
          f"  rejected: {ex['rejected']}\n  why     : {ex['rejected_why']}\n")

    # --- reference log-probs: the 4-bit model before adapters are attached --------
    t0 = time.time()
    refs = []
    for i, (p, c, r) in enumerate(dev + train):
        lp, _ = completion_logps(model, p, [c, r])
        mx.eval(lp)
        refs.append(lp)
        if (i + 1) % 200 == 0:
            print(f"  reference log-probs {i + 1}/{len(dev) + len(train)}", flush=True)
    ref_dev, ref_train = refs[:len(dev)], refs[len(dev):]
    ref_secs = time.time() - t0
    print(f"reference log-probs in {ref_secs:.0f}s")

    # --- QLoRA: freeze the 4-bit base, add trainable low-rank adapters -----------
    model.freeze()
    lora_params = {"rank": args.r, "scale": args.alpha / args.r, "dropout": 0.0, "keys": LORA_KEYS}
    linear_to_lora_layers(model, len(model.layers), lora_params)
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"trainable params: {n_train / 1e6:.1f}M (LoRA r={args.r} on {len(LORA_KEYS)} matrices "
          f"x {len(model.layers)} blocks)")

    total = args.max_steps if args.max_steps > 0 else math.ceil(args.epochs * len(train) / args.grad_accum)
    warmup = max(1, round(0.05 * total))
    lr = optim.join_schedules([optim.linear_schedule(0.0, args.lr, warmup),
                               optim.cosine_decay(args.lr, max(1, total - warmup))], [warmup])
    opt = optim.Adam(learning_rate=lr)
    loss_and_grad = nn.value_and_grad(model, dpo_loss)

    print(f"\n{total} steps x {args.grad_accum} pairs, beta {args.beta}, rpo_alpha {args.rpo_alpha}, lr {args.lr}")
    hist, order, window = [], [], []
    t_train = time.time()
    for step in range(1, total + 1):
        t_step = time.time()
        grads, stats = None, []
        for _ in range(args.grad_accum):
            if not order:                             # new epoch: reshuffle
                order = random.sample(range(len(train)), len(train))
            i = order.pop()
            (loss, rc, rr), g = loss_and_grad(model, *train[i], ref_train[i], args.beta, args.rpo_alpha)
            grads = g if grads is None else tree_map(mx.add, grads, g)
            mx.eval(grads, loss, rc, rr)
            stats.append((loss.item(), rc.item(), rr.item()))
        opt.update(model, tree_map(lambda g: g / args.grad_accum, grads))
        mx.eval(model.parameters(), opt.state)

        rec = {"step": step, "lr": lr(step - 1).item(), "seconds": time.time() - t_step, **summarize(stats)}
        hist.append(rec)
        window += stats
        if step % args.log_steps == 0 or step == 1 or step == total:
            m = summarize(window)
            eta = (time.time() - t_train) / step * (total - step) / 60
            print(f"step {step:>4}/{total}  loss {m['loss']:.3f}  rew_ch {m['rewards/chosen']:+.3f}  "
                  f"rew_rj {m['rewards/rejected']:+.3f}  margin {m['rewards/margins']:+.3f}  "
                  f"acc {m['rewards/accuracies']:.2f}  lr {rec['lr']:.1e}  {rec['seconds']:.1f}s/step  "
                  f"eta {eta:.0f}min", flush=True)
            window = []
        if step % args.eval_steps == 0 or step == total:
            e = evaluate(model, dev, ref_dev, args)
            hist.append({"step": step, **e})
            print(f"  eval: loss {e['eval_loss']:.3f}  margin {e['eval_rewards/margins']:+.3f}  "
                  f"acc {e['eval_rewards/accuracies']:.2f}  rew_ch {e['eval_rewards/chosen']:+.3f}", flush=True)
            save_adapter(model, out, lora_params)

    secs = time.time() - t_train
    peak = mx.get_peak_memory() / 2**30
    print(f"\ntrained in {secs / 60:.1f} min, peak memory {peak:.1f} GB")
    (out / "train_log.json").write_text(json.dumps(
        {"args": vars(args), "ref_seconds": ref_secs, "train_seconds": secs, "peak_gb": peak,
         "trainable_params": n_train, "log_history": hist}, indent=1))
    print(f"adapter and train_log.json saved to {out}")


if __name__ == "__main__":
    main()
