# Final exam: how to run the live demo (both experiments)

Contents (this folder is `final_exam/`):
- `report/report.pdf`: the combined report (Experiment 1: grasp anywhere + force sensors; Experiment 2: pick and place).
- `app.py`: Streamlit demo with two tabs, **exp1** and **exp2**.
- `anygrasp/`, `tests/`, `train_final.ipynb`, `runs/`: Experiment 1 code, tests, notebook and trained agents.
- `beknur/code/VisuoGrasp_Part2/`, `beknur/outputs/`: Experiment 2 code and his trained policy.

## Run (macOS or Linux, Python 3.12+, ffmpeg installed)

```bash
cd final_exam
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/run_tests.py          # expected: 17/17 tests passed
streamlit run app.py               # opens http://localhost:8501
```

- **exp1 tab:** choose an agent, object, position, angle, then "Run grasp" (about 5-40 s).
- **exp2 tab:** "Pick & place anywhere" (choose the finger policy `trained: ...`, route, then run; about a minute) and
  "Arm explorer (IK)".
- On a headless Linux server set `MUJOCO_GL=egl` before starting.

## Other
- Experiment 1 notebook: `train_final.ipynb` (tests, check, the 3 training runs, results, videos). Training is long;
  the trained agents are already in `runs/`, so the demo does not need it.
- Rebuild the report: `cd report && tectonic report.tex` (figures are in `figures/`).
