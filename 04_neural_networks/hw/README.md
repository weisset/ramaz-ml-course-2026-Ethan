# HW04 — Neural Networks

**Prerequisites:** Lesson 4 (neural networks, dropout, batch norm, the PyTorch training loop)

You implement an MLP, a custom inverted-dropout module, and the full PyTorch
training loop, then run a two-configuration ablation study on FashionMNIST —
each configuration trained on three seeds — and analyze the results. The
contract lives in `spec.pdf` — read it end-to-end before opening any Python
file.

---

## Submission

Run this from your project folder (the one that contains `score.py`):

```bash
uv run python score.py --zip
```

It creates `hw04_submission.zip` with exactly the right files inside
(`network.py`, `training.py`, `analysis.py`, `writeup.md`, plus `ablation_table.txt`
and `ablation_curves.png` if you have run the ablation, so your writeup numbers can be checked).
Rename it to `lastname_firstname_hw04.zip` and upload it to the
[HW04 submission folder](https://drive.google.com/drive/folders/1ioIIUG_WY2Yr6Z0xvrxgkFV_KdeHj41X).

---

## Setup

Open this folder in your editor. Requires Python 3.11+ and `uv` — see
`00_python_bootcamp/hw/README.md` for the one-time setup if you have not done it yet.

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Run the tests to see where you stand:**
   ```bash
   uv run pytest                  # all tests
   uv run pytest -m layers        # one layer at a time
   uv run pytest -m training
   uv run pytest -m experiments
   ```

3. **Check your score:**
   ```bash
   uv run python score.py         # full report
   uv run python score.py layers  # one section only
   ```

The tests need no data download — they build tiny synthetic FashionMNIST data
and run fully offline. Before running `analysis.py` itself (step 4 below),
fetch the real dataset once:

```bash
uv run python download_fashion_mnist.py   # ~26 MB into ./data/, one time
# If the download fails, rerun it on another network, or ask the teacher for the two
# data files and put them in the `data/` folder next to `analysis.py`.
```

---

## Parts

Work in this order — it matches the test layers:

1. **`network.py`** (`Dropout`, `MLP`) → `uv run pytest -m layers`
2. **`training.py`** (`train_one_epoch`, `validate`, `train`) → `uv run pytest -m training`
3. **`analysis.py`** (`load_fashion_mnist`, `build_model`) → `uv run pytest -m experiments`
4. **Run the ablation:** `uv run python download_fashion_mnist.py` once, then
   `uv run python analysis.py` — teacher-provided code that trains both
   configurations (baseline / dropout_schedule) on three seeds each and saves
   `ablation_curves.png` and `ablation_table.txt`.
5. **Answer `writeup.md`** using the curves and the table.

### Scoring — 100 pts total (90 autograded + 10 writeup)

| Section | Pts | What it covers |
|---|---:|---|
| **Unit** | 30 | `Dropout` (training/eval modes, scaling) and `MLP` (architecture, forward shapes) |
| **Integration** | 30 | `train_one_epoch`, `validate`, full `train()` orchestration with early stopping |
| **Analysis** | 30 | `load_fashion_mnist` (correct splits, shapes) and `build_model` (both configs) |
| **Writeup** | 10 | The five questions in `writeup.md`, graded by the teacher |

`score.py` reports only the 90 autograded points; the teacher adds the 10 writeup points.

Within a section, each test class is **all-or-nothing** — every test in the
class must pass to earn the points for that class.

### Restrictions

- **No built-in dropout** anywhere in `network.py` — neither the module form
  (`torch.nn.Dropout`, `nn.Dropout`) nor the functional form
  (`torch.nn.functional.dropout`, `F.dropout`, `torch.dropout`). Implementing
  dropout yourself is the point of spec §2. The conftest detects all of these
  and fails the run.
- **No `sklearn.neural_network`.** Build the MLP from `torch.nn` primitives.
- `torch.autograd` / `loss.backward()` / `requires_grad` are allowed (and
  required) — see spec §9 for the full allowed list.

---

## Files

| File | What to do |
|------|------------|
| `network.py` | Implement the `Dropout` and `MLP` classes |
| `training.py` | Implement `train_one_epoch`, `validate`, `train` |
| `analysis.py` | Implement `load_fashion_mnist` and `build_model` (top half only; the `__main__` block below the separator is teacher-provided) |
| `writeup.md` | Answer the five analysis questions |

**Do not modify:** `spec.pdf`, `test_network.py`, `conftest.py`, `score.py`,
`pyproject.toml`, `uv.lock`, `fashion_data.py`, `download_fashion_mnist.py`,
or the `__main__` block in `analysis.py`.

---

## Tips

- The test suite itself is fast — unit and integration tests use tiny
  synthetic data, so `uv run pytest` is a quick check at any point.
- The ablation run (`uv run python analysis.py`) is by far the longest-running
  step of the assignment — it trains six models (two configurations x three
  seeds). Start it once your tests are green and let it run while you read the
  writeup questions.
- The test failure messages are written to tell you exactly what went wrong
  — read them, and check the matching section of `spec.pdf`.
- Run a single test class while debugging:
  ```bash
  uv run pytest -k TestDropoutScaling
  ```

---

## Saving your work

Your files are saved on your own machine as you edit. **Commit and push your work to GitHub so
it is backed up and you can pick it up on another machine.**

You can do this entirely from the VS Code sidebar — no terminal needed:

1. Click the **Source Control** icon in the left sidebar (it looks like a branching tree)
2. Click **+** next to each changed file to stage it
3. Type a short commit message (e.g. `"complete part 1"`)
4. Click **Commit**, then **Sync Changes**

Your work is now saved to your GitHub fork. Get into the habit of doing this whenever
you finish a work session.
