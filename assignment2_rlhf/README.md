# Assignment 2: DPO for Kazakh text-to-SQL

Deep RL for an LLM task. Qwen3-0.6B learns to turn questions in Kazakh into SQL queries,
first with supervised fine-tuning, then with **DPO** (Direct Preference Optimization, the
offline form of RLHF). Preferences come from executing the SQL. Training uses QLoRA on one
free Colab T4.

| model | qazaqstan (201) | new DBs (400) | independent, qazaqstan (80) | independent, new DBs (80) | all (761) |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B, zero-shot | 5.0 | 11.2 | 6.2 | 7.5 | 8.7 |
| + SFT | 50.7 | 40.5 | 46.2 | 30.0 | 42.7 |
| + DPO + RPO | 53.2 | 44.8 | 48.8 | 31.2 | **46.0** |

Execution accuracy, %. The DPO gain over SFT is significant on a paired test (p = 0.022).

**[DEFENSE.md](DEFENSE.md)** has the full write-up: the method and the math, what was used
and why, the results and training curves, examples, and answers to likely questions.

| | |
|---|---|
| [assignment2_sft_dpo.ipynb](assignment2_sft_dpo.ipynb) | the notebook, executed on Colab T4 with all outputs |
| [assignment2_inference.ipynb](assignment2_inference.ipynb) | run the saved SFT or DPO model on custom Kazakh questions; supports CUDA, MPS, and CPU |
| [outputs/](outputs/) | accuracy per stage, every prediction, the curves, the SFT and DPO LoRA adapters |
| [extra_mac_mlx/](extra_mac_mlx/) | first version with the DPO loss written by hand in MLX for Apple Silicon (smoke-tested only) |

**Run it:** open the notebook in Google Colab → *Runtime → Change runtime type → T4 GPU* →
*Run all* (~1.5 h). The notebook downloads the model and the data
([`RakhatM/kazakh-text-to-sql`](https://huggingface.co/datasets/RakhatM/kazakh-text-to-sql)) itself.
