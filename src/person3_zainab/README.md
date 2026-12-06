# Person 3 (Zainab): small LLM judges fine-tuned with QLoRA

The judge reads a context, a question and an answer, and says whether the answer is supported
(" Yes") or hallucinated (" No"). Models: Qwen3-1.7B and Llama-3.2-1B-Instruct. Datasets: RAGBench
(finqa, techqa, emanual; labels from GPT-4) and TRIVIA+ (human labels).

Run every command from the **project root** on a GPU machine. All runs were done on Kaggle with a T4
(*Settings, Accelerator: GPU T4 x2* and *Internet on*). The code uses one GPU.

## 1. Setup

```bash
pip install -r requirements.txt
python data/person3_zainab/download.py      # RAGBench (finqa, techqa, emanual) and TRIVIA+
export HF_TOKEN=...                         # Llama-3.2 is gated: a Hugging Face token with access
```

## 2. Smoke test (about 10 minutes)

```bash
python -m src.person3_zainab.train --config configs/person3_zainab/debug_qwen3_0.6b.yaml
```

Qwen3-0.6B, 200 training rows, 100 test rows, 1 epoch. Results go to `results/person3_zainab/debug/`,
apart from the real results. If it ends by printing `TEST acc=... f1=...`, the pipeline works.

## 3. Main runs

| # | Command | Time on one T4 |
|---|---|---|
| 1 | `python -m src.person3_zainab.train --config configs/person3_zainab/qwen3_ragbench.yaml` | about 3 to 5 h |
| 2 | `python -m src.person3_zainab.train --config configs/person3_zainab/qwen3_triviaplus.yaml` | about 3 to 5 h |
| 3 | `python -m src.person3_zainab.train --config configs/person3_zainab/llama_ragbench.yaml` | about 2 to 4 h |
| 4 | `python -m src.person3_zainab.train --config configs/person3_zainab/llama_triviaplus.yaml` | about 2 to 4 h |

Each run writes:

* `results/person3_zainab/<run_name>.json`: all metrics, plus the test scores at threshold 0.5 (`test_at_0.5`)
* `results/person3_zainab/<run_name>_predictions.csv`: one row per test example, no text
* `outputs/<run_name>/`: the LoRA adapter, the config and `threshold.json` (needed for the transfer test)

On Kaggle, use *Save Version, Save & Run All* so a long run keeps going with the browser closed
(up to 12 h per session).

## 4. Extra experiments

**a) Transfer: train on RAGBench, test on TRIVIA+ with no retraining.** Needs `outputs/` from runs 1 and 3.

```bash
python -m src.person3_zainab.evaluate --run-dir outputs/p3_qwen3_ragbench \
    --data-config configs/person3_zainab/qwen3_triviaplus.yaml --name p3_qwen3_transfer_ragbench_to_triviaplus
python -m src.person3_zainab.evaluate --run-dir outputs/p3_llama_ragbench \
    --data-config configs/person3_zainab/llama_triviaplus.yaml --name p3_llama_transfer_ragbench_to_triviaplus
```

The threshold comes from `<run-dir>/threshold.json`. If that file is missing, the script stops with an
error instead of using 0.5, so a broken checkpoint cannot give silently different numbers.

**b) LLM-judge labels instead of human labels on TRIVIA+.** Trains on the LLM-judge labels, tests on the
human labels. Compare with run 2.

```bash
python -m src.person3_zainab.train --config configs/person3_zainab/qwen3_triviaplus_llmlabels.yaml
```

**c) Zero-shot baselines (no training, 5 to 15 minutes each).** Threshold 0.5, since there is no
validation step.

```bash
python -m src.person3_zainab.evaluate --zero-shot --data-config configs/person3_zainab/qwen3_ragbench.yaml --name p3_qwen3_zeroshot_ragbench
python -m src.person3_zainab.evaluate --zero-shot --data-config configs/person3_zainab/qwen3_triviaplus.yaml --name p3_qwen3_zeroshot_triviaplus
python -m src.person3_zainab.evaluate --zero-shot --data-config configs/person3_zainab/llama_ragbench.yaml --name p3_llama_zeroshot_ragbench
python -m src.person3_zainab.evaluate --zero-shot --data-config configs/person3_zainab/llama_triviaplus.yaml --name p3_llama_zeroshot_triviaplus
```

**d) LoRA rank 8 and 32.** `--lora-r` also sets alpha to 2 times the rank, and adds `_r8` or `_r32`
to the run name unless you pass `--run-name`.

```bash
python -m src.person3_zainab.train --config configs/person3_zainab/qwen3_triviaplus.yaml --lora-r 8
python -m src.person3_zainab.train --config configs/person3_zainab/qwen3_triviaplus.yaml --lora-r 32
```

**Run several in one session.** `run_queue.sh` runs Llama on RAGBench, the LLM-judge label run and both
rank runs one after another. A failed run does not stop the queue. At the end it prints how many runs
failed and exits with code 1 if any did.

```bash
bash src/person3_zainab/run_queue.sh          # all four
bash src/person3_zainab/run_queue.sh 4 5      # only some of them
```

## 5. Tables and figures

```bash
python -m src.person3_zainab.summarize
python -m src.person3_zainab.figures          # architecture diagram
```

`summarize` reads every `results/person3_zainab/*.json` and writes `summary.md` and
`person3_results.tex` (the LaTeX results table) to the same folder. It also writes four figures to
`report/figures/person3/`: F1 per run, confusion matrices, F1 per source and ROC curves.
`figures` writes `architecture.pdf` and `.png` to `report/figures/person3/`. Both create the folders if
they do not exist.

Checks that need no GPU: `python tests/test_person3.py`.

## What each file does

| File | Class | Purpose |
|---|---|---|
| `config.py` | `ExperimentConfig` | Reads and checks a YAML config, with a default for every setting |
| `data.py` | `RAGBenchLoader`, `TriviaPlusLoader` | Loads both datasets into one format: context, question, response, label (1 = hallucinated), source |
| `prompt.py` | `PromptEncoder` | Builds the judge prompt as token ids; when it is too long, only the context is cut |
| `model.py` | `JudgeModelFactory`, `Verbalizer` | 4-bit NF4 base model with LoRA adapters; class scores are the next-token scores for " Yes" and " No" |
| `trainer.py` | `WeightedLossTrainer` | Class-weighted cross-entropy per example (RAGBench is about 11% hallucinated) |
| `evaluation.py` | `Predictor`, `compute_report` | Batched inference; accuracy, precision, recall, F1, macro-F1, AUROC, confusion matrix, scores per source |
| `train.py` | `Experiment` | Full run: load, encode, train, keep the best epoch by validation macro-F1, pick the threshold on validation, test, save |
| `evaluate.py` | `JudgeEvaluation` | Tests a trained adapter on another dataset (transfer) or the untrained model (zero-shot) |
| `summarize.py` | `ResultsSummary` | Markdown and LaTeX tables and the figures |
| `figures.py` | `ArchitectureDiagram` | Architecture diagram for the report |
| `run_queue.sh` | | Runs the extra experiments one after another |

## Design choices

* **" Yes" / " No" read-out instead of a new classification layer.** In the smoke test, a new random
  layer on top of the LLM gave almost the same score to every example (all between 0.83 and 0.85).
  Reading the model's own scores for " Yes" and " No" fixed this, and it also allows a zero-shot baseline.
* **Best epoch picked by macro-F1.** The F1 of the hallucinated class alone rewards a model that calls
  everything hallucinated.
* **Threshold picked on validation.** The cut-off on P(hallucinated) is chosen on the validation split and
  used unchanged on the test split. The test split is never used for training or for any choice.
* **Class weights** for RAGBench, where only about 11% of examples are hallucinated. FinQA is capped at
  2,000 training rows because it is large and 92% supported.
