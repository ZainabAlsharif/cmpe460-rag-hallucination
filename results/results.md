# Results

Fill in each row as soon as a run finishes (test set). F1 = F1 of the _hallucinated_ class.
Use `src/common/metrics.py → binary_metrics()` so everyone computes the numbers the same way.

## Main table

| Person | Model                | Dataset     | Acc   | F1    | Config                                                 | Notes                                                                                                        |
| ------ | -------------------- | ----------- | ----- | ----- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| 1      | RoBERTa-base         | HaluEval-QA | 0.994 | 0.994 | `configs/person1_riahana/roberta_halueval.yaml`        | mean of 3 seeds; macro-F1 0.994, AUROC 0.998, 3994 test examples                                             |
| 1      | RoBERTa-base         | FaithDial   | 0.958 | 0.957 | `configs/person1_riahana/roberta_faithdial.yaml`       | mean of 3 seeds; macro-F1 0.958, AUROC 0.992, 5275 test examples                                             |
| 1      | DeBERTa-v3-base      | HaluEval-QA | 0.993 | 0.993 | `configs/person1_riahana/deberta_halueval.yaml`        | mean of 3 seeds; macro-F1 0.993, AUROC 0.998, 3994 test examples                                             |
| 1      | DeBERTa-v3-base      | FaithDial   | 0.964 | 0.963 | `configs/person1_riahana/deberta_faithdial.yaml`       | mean of 3 seeds; macro-F1 0.964, AUROC 0.994, 5275 test examples                                             |
| 2      | ModernBERT-base      | RAGTruth    | 0.809 | 0.738 | `configs/person2_abdulrahman/modernbert_ragtruth.yaml` | Example-level, threshold 0.256 (tuned on validation), 2700 test examples                                     |
| 2      | ModernBERT-base      | PsiloQA     | 0.972 | 0.986 | `configs/person2_abdulrahman/modernbert_psiloqa.yaml`  | Example-level, threshold 0.325 (tuned on validation), 1098 English test examples                             |
| 2      | Longformer-base-4096 | RAGTruth    | 0.721 | 0.657 | `configs/person2_abdulrahman/longformer_ragtruth.yaml` | Example-level, threshold 0.322 (tuned on validation), 2700 test examples                                     |
| 2      | Longformer-base-4096 | PsiloQA     | 0.968 | 0.984 | `configs/person2_abdulrahman/longformer_psiloqa.yaml`  | Example-level, threshold 0.231 (tuned on validation), 1098 English test examples                             |
| 3      | Qwen3-1.7B + LoRA    | RAGBench    | 0.874 | 0.535 | `configs/person3_zainab/qwen3_ragbench.yaml`           | macro-F1 0.731, AUROC 0.886, threshold 0.47 (tuned on validation), 2740 test examples (finqa/techqa/emanual) |
| 3      | Qwen3-1.7B + LoRA    | TRIVIA+     | 0.766 | 0.662 | `configs/person3_zainab/qwen3_triviaplus.yaml`         | macro-F1 0.742, AUROC 0.827, threshold 0.62 (tuned on validation), 645 test examples                         |
| 3      | Llama-3.2-1B + LoRA  | RAGBench    | 0.872 | 0.399 | `configs/person3_zainab/llama_ragbench.yaml`           | macro-F1 0.664, AUROC 0.782, threshold 0.50 (tuned on validation), 2740 test examples                        |
| 3      | Llama-3.2-1B + LoRA  | TRIVIA+     | 0.726 | 0.633 | `configs/person3_zainab/llama_triviaplus.yaml`         | macro-F1 0.707, AUROC 0.778, threshold 0.49 (tuned on validation), 645 test examples                         |

## Person 2 (Abdulrahman) — span-level scores

| Model                | Dataset  | Token F1 | Span F1 |
| -------------------- | -------- | -------- | ------- |
| ModernBERT-base      | RAGTruth | 0.529    | 0.104   |
| ModernBERT-base      | PsiloQA  | 0.777    | 0.183   |
| Longformer-base-4096 | RAGTruth | 0.367    | 0.059   |
| Longformer-base-4096 | PsiloQA  | 0.757    | 0.167   |

Span F1 refers to token-aligned span-level F1.

## Ablations

| Person | Experiment                                                                                         | Result                                                                                                                                                                                                                                                                                     |
| ------ | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1      | Answer-only input (no context)                                                                     | Accuracy HaluEval / FaithDial, mean of 3 seeds: RoBERTa 0.978 / 0.937, DeBERTa 0.977 / 0.935                                                                                                                                                                                               |
| 1      | Length-only baseline                                                                               | Accuracy HaluEval / FaithDial: 0.944 / 0.534 (word-overlap baseline: 0.984 / 0.561)                                                                                                                                                                                                        |
| 1      | Wrong context and cross-dataset tests                                                              | see `results/person1_riahana/summary.md` (mean ± std) and `analysis.md` (significance, error analysis)                                                                                                                                                                                     |
| 2      | Context truncated to 512 tokens during inference                                                   | Token F1 (full → 512): ModernBERT RAGTruth 0.529 → 0.338; Longformer RAGTruth 0.367 → 0.365; ModernBERT PsiloQA 0.77681 → 0.77674; Longformer PsiloQA 0.75704 → 0.75728                                                                                                                    |
| 2      | ModernBERT trained and evaluated on RAGTruth with context truncated to 512 tokens                  | Acc 0.793, response F1 0.726, token F1 0.484, span F1 0.106; retraining and calibration recovered 76.8% of the token F1 lost during inference-only context restriction                                                                                                                     |
| 3      | Train RAGBench (GPT-4 labels) → test TRIVIA+ (human labels), no further training                   | Qwen3: acc 0.643, F1 0.281, macro-F1 0.522, AUROC 0.650 (vs. 0.742 macro-F1 / 0.827 AUROC when trained on TRIVIA+ itself)                                                                                                                                                                  |
| 3      | Qwen3 on TRIVIA+: trained on LLM-judge labels vs. human labels (`qwen3_triviaplus_llmlabels.yaml`) | LLM-judge labels: acc 0.650, F1 0.625, macro-F1 0.648, AUROC 0.782 vs. human labels: acc 0.766, F1 0.662, macro-F1 0.742, AUROC 0.827 (both tested on human labels)                                                                                                                        |
| 3      | Zero-shot baselines (no fine-tuning): Qwen3 / Llama on RAGBench and TRIVIA+                        | Qwen3: TRIVIA+ acc 0.640, F1 0.025, macro-F1 0.402, AUROC 0.540; RAGBench acc 0.875, F1 0.006, macro-F1 0.470, AUROC 0.671 (almost always answers "supported"). Llama: TRIVIA+ acc 0.633, F1 0.138, macro-F1 0.452, AUROC 0.610; RAGBench acc 0.864, F1 0.074, macro-F1 0.500, AUROC 0.588 |
| 3      | LoRA rank 8 / 16 / 32 (Qwen3 on TRIVIA+, alpha = 2·rank)                                           | r=8: macro-F1 0.689, AUROC 0.823; r=16: macro-F1 0.742, AUROC 0.827; r=32: macro-F1 0.747, AUROC 0.827                                                                                                                                                                                     |
