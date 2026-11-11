# Assignment 2: Deep RL for an LLM task

**DPO (RLHF without a reward model) for Kazakh text-to-SQL with Qwen3-0.6B and QLoRA**

*Algorithms and Methods of Reinforcement Learning · Darkhan Omirbay*

---

## In one minute

- **Task:** a user asks a question in Kazakh about a database; the model must write the SQL
  query that answers it. A query is correct if it returns the same rows as the gold query.
- **Model:** Qwen3-0.6B (instruct), trained with QLoRA: the base weights are frozen in 4-bit
  and only small LoRA adapters are trained (10.1M parameters, 1.7% of the model).
- **Pipeline:** zero-shot → **SFT** (supervised fine-tuning) → **DPO** (Direct Preference
  Optimization, the RL step) → accuracy measured after every stage.
- **Result:** execution accuracy on 761 test questions went **8.7% → 42.7% (SFT) → 46.0% (DPO)**.
  On a paired test, the DPO gain over SFT is significant (68 questions fixed vs 43 broken, p = 0.02).
- **Hardware:** one free Google Colab T4 GPU (15 GB). SFT took 37 min and DPO 38 min.

---

## 1. The assignment and how this answers it

> *"For any NLP or LLM task, implement DRL for a specific task that you can choose yourself."*

| requirement | here |
|---|---|
| NLP / LLM task | Kazakh question → SQL query (text-to-SQL) for a SQLite database |
| deep RL | **DPO**, which optimizes the same KL-regularized reward objective as RLHF with PPO, for a deep neural policy (a 0.6B-parameter transformer) |
| reward | comes from the environment: the SQL query is **executed**, and its result is compared with the gold result |

---

## 2. Task, data and metric

**Example (from the training set):**

```
question: Қожа Ахмет Ясауи кесенесінің салынған жылын анықтаңыз.
          ("Find the year the Khoja Ahmed Yasawi mausoleum was built.")
SQL:      SELECT year_built FROM landmarks WHERE name = 'Қожа Ахмет Ясауи кесенесі'
result:   [(1389,)]
```

The model sees a system message with the instructions and the full `CREATE TABLE` text of
the database, whose comments list the exact spellings of values. It then sees the question
and must answer with one SQL query and nothing else.

**Data:** the [`RakhatM/kazakh-text-to-sql`](https://huggingface.co/datasets/RakhatM/kazakh-text-to-sql)
dataset from Rakhat M.'s LLM fine-tuning course. It has 13 SQLite databases: `qazaqstan`
(regions, cities, rivers and lakes, landmarks) and 12 smaller ones (bank, hospital, cinema
and others). A strong LLM generated the questions and SQL. Every query was executed, the
broken ones were dropped, and the splits were made without leaks.

| split | size | what it tests |
|---|---:|---|
| train | 3,744 | SFT training (11 databases) |
| dev | 197 | SFT validation loss |
| DPO pairs | 1,650 | preference pairs (§4.5); 1,568 to train on, 82 held out |
| test: qazaqstan | 201 | new questions about a database seen in training |
| test: new DBs | 400 | `airline` and `school`, databases **never seen** in training |
| test: independent, qazaqstan | 80 | written by hand by a different author, without seeing the training data |
| test: independent, new DBs | 80 | the same, for `airline` and `school` |

**Metric: execution accuracy.** Generate greedily, run the predicted query and the gold query,
and count a hit if both return the same rows. Row order is ignored and floats are rounded to
2 decimals. Exact string match would be too strict, because many different queries are
equivalent. The databases are opened read-only, only a single `SELECT` is allowed, and
queries are stopped after 5 seconds.

---

## 3. The LLM as an RL agent

| RL concept | in this task |
|---|---|
| state $s_t$ | the prompt $x$ (schema + question) and the tokens written so far $y_{<t}$ |
| action $a_t$ | the next token, from a vocabulary of 151,936 |
| policy $\pi_\theta(a_t \mid s_t)$ | the LLM's softmax over the vocabulary |
| transition | deterministic: append the token |
| episode | one answer; it ends at the `<|im_end|>` token |
| reward | sparse and at the end: 1 if the executed query returns the gold rows, 0 otherwise |

The probability of a whole answer is the product over its tokens:
$\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})$.
DPO works with these sequence-level log-probabilities.

---

## 4. Method

### 4.1 Pipeline

```
Qwen3-0.6B ──► accuracy (zero-shot)
    │
    ├─ SFT with QLoRA (3,744 question→SQL pairs)  ──► merge adapter ──► SFT model ──► accuracy
    │
    └─ DPO + RPO with QLoRA (1,568 preference pairs, π_ref = SFT model) ──► merge ──► DPO model ──► accuracy
```

### 4.2 SFT (supervised fine-tuning)

This is ordinary next-token cross-entropy on the gold SQL. Only the answer tokens count
(`SQL<|im_end|>`); the prompt is masked out of the loss, so no capacity goes into predicting
the schema text. SFT teaches the format (bare SQL, then stop), the schemas, and the exact
spellings of values. DPO needs a good starting policy, because it can only re-rank answers
the model already gives reasonable probability to.

### 4.3 QLoRA and LoRA

- **LoRA** (Hu et al., 2021): the pretrained weight $W$ is frozen and a low-rank update is
  learned, $W' = W + \frac{\alpha}{r} BA$, with $B \in \mathbb{R}^{d\times r}$,
  $A \in \mathbb{R}^{r\times k}$ and $r = 16 \ll d$. $B$ starts at zero, so training starts
  exactly at the pretrained model. Adapters go on all 7 linear layers (q, k, v, o, gate, up,
  down) of all 28 blocks: 10.1M trainable parameters out of 606M (1.67%).
- **QLoRA** (Dettmers et al., 2023): the frozen $W$ is stored in **4-bit NF4**, a 4-bit data
  type whose 16 levels sit at the quantiles of a normal distribution, which fits how
  pretrained weights are distributed. **Double quantization** also compresses the scaling
  constants. Matrix multiplications run in fp16 (the T4 has no bf16). Only the LoRA
  adapters get gradients and optimizer state.
- After each stage the adapter is **merged** into the 16-bit weights to give an ordinary
  model. The SFT model is the starting point and the reference for DPO.

### 4.4 From RLHF to DPO

RLHF maximizes reward while staying close to a reference policy:

$$\max_{\pi_\theta}\; \mathbb{E}_{x,\; y\sim\pi_\theta(\cdot|x)}\big[r(x,y)\big] \;-\; \beta\,\mathrm{KL}\big(\pi_\theta(\cdot|x)\,\|\,\pi_\text{ref}(\cdot|x)\big)$$

The classic way to solve this is PPO with a learned reward model. DPO (Rafailov et al., 2023)
uses the fact that this objective has a closed-form optimum:

$$\pi^*(y|x) = \frac{1}{Z(x)}\,\pi_\text{ref}(y|x)\,\exp\!\big(r(x,y)/\beta\big)
\quad\Longleftrightarrow\quad
r(x,y) = \beta \log\frac{\pi^*(y|x)}{\pi_\text{ref}(y|x)} + \beta\log Z(x)$$

So every policy defines an **implicit reward** $\hat r_\theta(x,y) = \beta\log\frac{\pi_\theta(y|x)}{\pi_\text{ref}(y|x)}$.
Preferences follow the **Bradley–Terry** model, $P(y_w \succ y_l) = \sigma\big(r(x,y_w) - r(x,y_l)\big)$.
Substituting the implicit reward cancels the intractable $Z(x)$, and maximum likelihood on
the preference pairs gives

$$\mathcal{L}_\text{DPO} = -\,\mathbb{E}_{(x,y_w,y_l)}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_\text{ref}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_\text{ref}(y_l|x)}\Big)\Big]$$

Its gradient looks like a policy gradient with a built-in advantage:

$$\nabla_\theta\mathcal{L} = -\beta\,\mathbb{E}\Big[\underbrace{\sigma\big(\hat r_\theta(x,y_l) - \hat r_\theta(x,y_w)\big)}_{\text{weight: how wrong the current ranking is}}\big(\nabla_\theta\log\pi_\theta(y_w|x) - \nabla_\theta\log\pi_\theta(y_l|x)\big)\Big]$$

It raises the log-probability of the good answer and lowers that of the bad one, and it
pushes hardest on pairs the model currently ranks the wrong way. The method needs no reward
model, no value network and no sampling during training.

- **$\beta$ = 0.1** sets the strength of the KL leash. A larger β keeps the policy closer to
  the reference.
- **$\pi_\text{ref}$** = the SFT model. With LoRA it costs nothing: switching the adapter off
  gives back the SFT model, so no second copy of the weights is needed.
- **At step 0** the policy equals the reference, so both implicit rewards are 0 and
  $\mathcal{L}_\text{DPO} = \log 2 \approx 0.693$.

### 4.5 Where the preference pairs come from

The pairs are built from the reward, not from human labels:

1. An SFT model (the policy) samples k = 4 SQL answers for each training question at
   temperature 0.8.
2. Each answer is **executed**. Reward 1 = same rows as the gold query, 0 = different rows or an error.
3. Every question with at least one wrong sample gives a pair: **chosen** $y_w$ = the gold
   SQL, **rejected** $y_l$ = a wrong sample. A query that runs but returns different rows is
   preferred over one that fails, because it is the model's most convincing kind of mistake.

Example pair:

```
question: Әкімшілік орталығы болып табылатын қалалардың ішінен халқы 300 мыңнан асатындары қандай?
chosen  : SELECT name FROM cities WHERE is_admin_center = 1 AND population >= 300000
rejected: SELECT name FROM cities WHERE is_admin_center = 1 AND population >  300000
```

**In this run we used the course's ready-made pairs** (`USE_COURSE_PAIRS = True`): 1,650
pairs sampled from the course's **Qwen3-1.7B** SFT model. For our 0.6B model these pairs are
**off-policy**, because they are another model's mistakes. DPO is an offline method, so it
can learn from any pairs. On-policy pairs from our own SFT model would match our model's
mistakes better. The notebook can generate them (`USE_COURSE_PAIRS = False`), but this run
skipped that to save ~25 minutes on the T4.

### 4.6 RPO: DPO plus an anchor on the gold answer

DPO only sees the gap between chosen and rejected. It can widen that gap by pushing
**both** log-probabilities down, which makes the model unlearn the correct answers too.
RPO (Pang et al., 2024) adds the negative log-likelihood of the chosen answer, per token:

$$\mathcal{L} = \mathcal{L}_\text{DPO} + \alpha\cdot\text{NLL}(y_w), \qquad \alpha = 1$$

In the course, plain DPO lowered the gold answers' likelihood and greedy accuracy dropped,
while DPO + RPO improved. That is why α = 1 here.

### 4.7 Why DPO and not PPO or GRPO

| | PPO-RLHF | **DPO** | GRPO |
|---|---|---|---|
| models in memory | policy, reference, reward model, value net | policy + reference (free with LoRA) | policy + reference |
| sampling during training | yes (online) | **no** (offline pairs) | yes, a group of answers per question |
| reward model | trained separately | none (implicit) | none (execution reward directly) |
| stability and cost | sensitive to hyperparameters, expensive | a stable classification-like loss | stable, but needs many generations |

DPO fits one free T4 in about 40 minutes. GRPO is the natural next step, because the
execution reward can be used directly. In the course, GRPO on top of DPO moved the 1.7B
model from 72.1 to 75.6 on the qazaqstan set, with mixed changes on the other sets.

---

## 5. What was used

| | |
|---|---|
| base model | [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B): instruct version, 28 layers, vocabulary of 151,936, thinking mode off |
| why the instruct model | its chat tokens are trained, so it can end an answer with `<|im_end|>`. In the `-Base` model these embeddings are untrained, and LoRA does not train embeddings, so it would never learn to stop. |
| quantization | bitsandbytes NF4 4-bit, double quantization, fp16 compute |
| adapters | LoRA, r = 16, α = 32, dropout 0.05, all 7 linear layers × 28 blocks: 10.1M trainable (1.67%) |
| libraries | transformers 4.52.3, TRL 0.18.1 (`SFTTrainer`, `DPOTrainer`), PEFT 0.15.2, accelerate 1.7.0, datasets 3.6.0, bitsandbytes |
| hardware | Google Colab, Tesla T4 (15 GB), fp16 |
| notebook | [`assignment2_sft_dpo.ipynb`](assignment2_sft_dpo.ipynb), executed, with all outputs |

**Hyperparameters**

| | SFT | DPO + RPO |
|---|---|---|
| data | 3,744 examples, 1 epoch | 1,568 pairs, 1 epoch (82 held out) |
| optimizer steps | 234 | 98 |
| effective batch | 16 examples (2 per step × 8 accumulation) | 16 pairs (1 × 16) |
| learning rate | 2e-4, cosine, 3% warmup | 5e-5, cosine, 5% warmup |
| loss | cross-entropy on the SQL tokens | sigmoid DPO, β = 0.1, + 1.0 × NLL(chosen) |
| max length | 1,536 tokens (the schema takes 500–1,000) | 1,536 (prompt ≤ 1,280) |
| memory savers | 4-bit base, gradient checkpointing | the same |
| time on T4 | 37.1 min | 37.8 min |

**Evaluation:** greedy decoding, at most 256 new tokens, stopping at `<|im_end|>`. Evaluating
all 761 questions took 4–8 min on the T4.

---

## 6. Results

### 6.1 Execution accuracy, %

| model | qazaqstan (201) | new DBs (400) | independent, qazaqstan (80) | independent, new DBs (80) | **all (761)** |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B, zero-shot | 5.0 | 11.2 | 6.2 | 7.5 | **8.7** |
| + SFT | 50.7 | 40.5 | 46.2 | 30.0 | **42.7** |
| + DPO + RPO | **53.2** | **44.8** | **48.8** | **31.2** | **46.0** |
| *gain from DPO* | *+2.5* | *+4.3* | *+2.6* | *+1.2* | ***+3.3*** |

Share of predicted queries that run at all: 80.7% → 92.1% → 92.4%.

| outcome, all 761 questions | zero-shot | SFT | DPO |
|---|---:|---:|---:|
| correct | 66 | 325 | 350 |
| runs, but returns the wrong rows | 548 | 376 | 353 |
| fails to run | 147 | 60 | 58 |

- **SFT does the heavy lifting (×5).** Zero-shot, the model writes plausible SQL but invents
  table names and values, and often returns everything instead of filtering.
- **DPO improves the queries that already run.** Failures stay about the same (60 → 58),
  while wrong-result answers drop 376 → 353. That matches what the pairs teach: most
  rejected answers run but return different rows.
- **Unseen databases are harder.** On new DBs the model must read an unfamiliar schema, and
  the hand-written independent questions on new DBs are the hardest set (31%).

### 6.2 Is the DPO gain real?

On any single test set the gain is within the noise: the 95% interval is about ±6 points
for 201 questions, ±4.5 for 400 and ±10 for 80. The right test compares the **same
questions** before and after DPO:

| SFT → DPO, per question | count |
|---|---:|
| wrong → **right** (fixed) | 68 |
| right → **wrong** (broken) | 43 |
| right both times | 282 |
| wrong both times | 368 |

Under "DPO changes nothing", fixed and broken would be equally likely. An exact two-sided
sign test on 68 vs 43 gives **p = 0.022**, so the improvement is significant at the 5% level.

### 6.3 Training curves

![SFT curves](outputs/sft_curves.png)

**SFT:** training and dev loss fall together (dev: 0.32 at step 50 → 0.25 → 0.21 → 0.19 at
step 200), so there is no overfitting within one epoch.

![DPO curves](outputs/dpo_curves.png)

**DPO, on the 82 held-out pairs:**

| step | loss (DPO + NLL) | preference accuracy | margin | reward chosen | reward rejected |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.693 + NLL | 0.50 | 0 | 0 | 0 |
| 25 | 0.822 | 0.72 | 0.33 | −0.14 | −0.46 |
| 50 | 0.780 | 0.82 | 0.40 | −0.09 | −0.48 |
| 75 | 0.772 | 0.82 | 0.48 | −0.12 | −0.60 |

- The **margin** (implicit reward of chosen minus rejected) grows steadily, and the model
  ranks the gold answer above the mistake in **82%** of unseen pairs.
- Most of the gap comes from **pushing the mistakes down**. By step 75 the rejected answers
  lost 6.0 nats of log-probability in total (−0.60 / β), while the gold answers lost 1.2
  nats (−0.12 / β, about 0.05 nats per token). Without the RPO anchor the chosen reward
  would sink further.
- The training loss is noisy (0.76–0.93) because each step sees only 16 pairs and the loss
  includes the NLL term. The held-out loss falls steadily.

### 6.4 What DPO fixed: real test questions

| question (test, qazaqstan) | SFT answer | DPO answer |
|---|---|---|
| *Барлық облыстардың қосынды ауданы қанша шаршы километрді құрайды?* (total area of all oblasts, km²) | `SELECT SUM(area_km2) AS total_area_km2 FROM regions` — forgot the filter, so it also counts cities of republican status | `SELECT SUM(area_km2) FROM regions WHERE kind = 'облыс'` ✓ |
| *Қала ішінде орналасқан нысандар нешеу?* (how many landmarks are inside a city) | `SELECT COUNT(*) AS landmark_count FROM landmarks WHERE city_id IS NULL` — inverted | `SELECT COUNT(*) FROM landmarks WHERE city_id IS NOT NULL` ✓ |
| *Дерекқорда қандай теңіздер бар?* (which seas are in the database) | `SELECT kind FROM water_bodies WHERE kind = 'теңіз'` — wrong column | `SELECT name FROM water_bodies WHERE kind = 'теңіз'` ✓ |

These are the same kinds of mistakes the rejected answers contain: a missing condition,
`>` vs `>=`, `NULL` vs `NOT NULL`, a wrong column. DPO also broke 43 answers. For example,
for "which cities are administrative centres" it switched from the correct `cities` table
to `regions`.

### 6.5 Comparison with the course's 1.7B model

| model | qazaqstan | new DBs | independent, qazaqstan | independent, new DBs |
|---|---:|---:|---:|---:|
| course, Qwen3-1.7B-Base: SFT (2 epochs) | 66.7 | 64.8 | 63.7 | 51.2 |
| course, Qwen3-1.7B-Base: DPO + RPO | 72.1 | 68.0 | 73.8 | 51.2 |
| **ours, Qwen3-0.6B: SFT (1 epoch)** | 50.7 | 40.5 | 46.2 | 30.0 |
| **ours, Qwen3-0.6B: DPO + RPO** | 53.2 | 44.8 | 48.8 | 31.2 |

The 3× smaller model with half the SFT training starts 16–24 points lower. In both cases DPO
adds a few points on top of SFT.

---

## 7. Engineering notes: what went wrong and how it was fixed

1. **QLoRA on a MacBook M1.** bitsandbytes does not support the Apple GPU, so the first
   version used **MLX** with the DPO loss written by hand ([`extra_mac_mlx/`](extra_mac_mlx/)).
   Checks done there:
   - the loss is exactly log 2 at step 1;
   - running the shared prompt once per pair is 1.6× faster and gives identical gradients;
   - bf16 rounding moved answer log-probs by up to 6 nats, so training uses float32.

   The full runs kept the laptop busy for over an hour, so training moved to Colab.
2. **4-bit model on "cuda".** accelerate needs an explicit GPU index (`cuda:0`) for
   quantized models and crashed with plain `"cuda"`.
3. **Out of memory on the T4** during evaluation. With a 151,936-token vocabulary, the
   output scores (logits) of one 1,500-token sequence take ~1.4 GB, counting the fp32 copy
   made for the loss. A batch of 8 did not fit in 15 GB. The fix was batch 2 with 8× gradient
   accumulation, which keeps the effective batch at 16 and the results comparable.

---

## 8. Limitations and next steps

- **Off-policy pairs.** The pairs came from a 1.7B model. Sampling pairs from our own SFT
  model is supported but was not run. It would target this model's actual mistakes and
  would likely help more.
- **One run, one seed, one β.** There is no plain-DPO (α = 0) ablation and no β sweep.
- **Small model, short SFT.** 0.6B parameters and 1 epoch. After SFT, the course's 1.7B
  model trained for 2 epochs scored 16–24 points higher.
- **Reward noise.** The gold SQL is synthetic and could occasionally be wrong. Order-insensitive
  matching can also accept a query that is right "by accident".
- **Next:** GRPO, i.e. online RL with the execution reward used directly (8 samples per
  question, group-relative advantage), which the course used as its final stage.

---

## 9. Likely questions

**Where is the reinforcement learning?**
DPO optimizes the KL-regularized reward objective of RLHF (§4.4). It solves that problem
exactly, using the closed form of its optimal policy, instead of approximately with PPO. The
policy is a deep network, the actions are tokens, and the preference labels come from an
environment reward: SQL execution. It is offline, preference-based policy optimization.

**What are the state, action and reward?**
State = schema + question + tokens so far. Action = the next token. Reward = 1 at the end of
the episode if the executed query returns the gold rows, else 0 (§3).

**Why DPO and not PPO?**
PPO needs four models (policy, reference, reward model, value network), online sampling and
careful tuning. DPO needs the policy and the reference, and with LoRA the reference is free.
It fits one free T4 (§4.7).

**What does β do?**
β is the weight of the KL penalty. A large β keeps the policy close to the SFT model, and
the implicit reward is β times the log-ratio. A small β lets the policy drift further for
the same preference signal. We used 0.1, the standard value.

**What is the reference model, and how is it computed?**
It is the SFT model. Because DPO trains a LoRA adapter on top of the merged SFT weights,
running the same network with the adapter switched off gives $\pi_\text{ref}$ exactly. No
second copy of the weights is needed.

**Why SFT first?**
DPO only re-ranks answers the model can already produce. Zero-shot accuracy was 8.7%,
because the model didn't know the format, the schemas or the spellings. SFT brought it to
42.7%, and DPO then refined that.

**Why is rewards/chosen negative?**
The gold answers' log-probability went slightly down (−1.2 nats in total over an answer),
while the rejected answers' went down much more (−6.0). DPO only cares about the gap.
The RPO term ($\alpha$·NLL of chosen) keeps the chosen side from sinking further. In the
course, plain DPO without it lowered accuracy.

**What is the loss at the start, and why?**
log 2 ≈ 0.693 for the DPO part, because the policy equals the reference (LoRA's B = 0).
Both implicit rewards are then 0 and σ(0) = 0.5. The RPO run adds the NLL of the chosen
answer, about 0.25.

**Are your pairs on-policy?**
No. They are the course's pairs, sampled from a 1.7B SFT model. DPO works offline, so it
can use them, but they match our model's mistakes less well. The notebook can sample
on-policy pairs from our own SFT model (`USE_COURSE_PAIRS = False`).

**Is +3.3 points significant?**
Per test set, no: the gains are within the noise. Over all 761 questions, a paired sign
test (68 fixed vs 43 broken) gives p = 0.022, which is significant at 5%.

**Why execution accuracy and not exact match?**
Equivalent SQL can be written in many ways (aliases, `>=` vs `BETWEEN`, column order).
What matters is that the query returns the right data.

**What is QLoRA, and what does it save?**
The frozen base weights are stored in 4-bit NF4 (about 4× smaller than fp16), and only the
LoRA adapters (1.7% of the parameters) are trained, with their own optimizer state. On this
task the bigger memory cost was actually the vocabulary-sized logits, which caused the OOM
in §7.

**What is NF4?**
A 4-bit number format with 16 levels placed at the quantiles of a normal distribution.
Pretrained weights are roughly normally distributed, so each level is used about equally
often.

**Why is accuracy lower on new databases?**
The model never saw the `airline` and `school` schemas or their values in training, so it
has to generalize to a new schema from the prompt alone. The hand-written questions are
also phrased less like the training data.

**How do you know it is not overfitting?**
The SFT dev loss followed the training loss. DPO's held-out pairs improved (preference
accuracy 0.72 → 0.82). All test questions are separate from training, and two of the four
test sets use databases that never appear in training.

**Why the instruct model instead of the base model?**
In Qwen3-Base the chat tokens (`<|im_end|>` and others) have untrained embeddings, and
LoRA does not train embeddings, so a LoRA-tuned base model cannot learn to stop. The
course worked around this by ending answers with `<|endoftext|>`. The instruct model has
working chat tokens, so it can stop at `<|im_end|>`.

**What would you do next?**
Run GRPO with the execution reward used directly; build on-policy pairs; add a plain-DPO
ablation and a β sweep; train the 1.7B model.

---

## 10. Files and how to reproduce

```
assignment2_rlhf/
├── DEFENSE.md                    this document
├── README.md                     short overview
├── assignment2_sft_dpo.ipynb     the notebook, executed on Colab T4, with all outputs
├── outputs/
│   ├── results.json              accuracy per stage and test set
│   ├── sft_curves.png, dpo_curves.png
│   ├── eval/{base,sft,dpo}/*.jsonl   every prediction: question, gold, predicted SQL, verdict
│   ├── sft/                      SFT LoRA adapter (40 MB)
│   └── dpo/                      DPO LoRA adapter (40 MB, applies on top of the merged SFT model)
└── extra_mac_mlx/                first version: DPO written by hand in MLX for Apple Silicon (smoke-tested only)
```

**Reproduce:** open the notebook in Google Colab → *Runtime → Change runtime type → T4 GPU*
→ *Run all*. It installs the pinned libraries, downloads the model and the data, and takes
about 1.5 hours with `USE_COURSE_PAIRS = True` (as run here). Sampling our own pairs instead
adds about 25 minutes. Setting `QUICK = True` runs every step on a few examples in about 5 minutes.

---

## Credits

The data, the evaluation metric, the DPO pairs, and the SFT and DPO recipe and
hyperparameters come from Rakhat M.'s course *LLM fine-tuning: Kazakh questions → SQL*
([dataset](https://huggingface.co/datasets/RakhatM/kazakh-text-to-sql), Apache-2.0). That
course used Qwen3-1.7B-Base on an H100. This assignment adapts it to Qwen3-0.6B-instruct on a
free Colab T4: the end token, batch sizes and device setup. The rest is new here: the
notebook, the MLX implementation, the significance test and the error analysis.

**References**
- Rafailov et al., 2023. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.*
- Ouyang et al., 2022. *Training language models to follow instructions with human feedback* (RLHF with PPO).
- Pang et al., 2024. *Iterative Reasoning Preference Optimization* (DPO + NLL, "RPO" in TRL).
- Hu et al., 2021. *LoRA: Low-Rank Adaptation of Large Language Models.*
- Dettmers et al., 2023. *QLoRA: Efficient Finetuning of Quantized LLMs.*
- Shao et al., 2024. *DeepSeekMath* (GRPO).
