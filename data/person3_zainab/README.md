# Person 3 (Zainab): data

Download both datasets from the project root:

```bash
python data/person3_zainab/download.py
```

The data is saved in this folder and is not part of the submission.

## 1. RAGBench (labels from GPT-4)

* Hugging Face: https://huggingface.co/datasets/rungalileo/ragbench (paper: https://arxiv.org/abs/2407.11005)
* Saved to `data/person3_zainab/ragbench/<subset>/`
* Subsets used: `finqa`, `techqa`, `emanual` (the `SUBSETS` list in `download.py`). `covidqa` is left out
  because TRIVIA+ also has COVID questions. `delucionqa` is left out because it is a re-labelled copy of
  another dataset.
* Fields used: `question`, `documents` (passages joined into one context), `response` and
  `adherence_score` (True = supported, label 0; False = hallucinated, label 1).
* Sizes, checked on Kaggle:

  | Subset | Train | Val | Test | Supported / hallucinated (train) |
  |---|---|---|---|---|
  | finqa | 12,502 | 1,766 | 2,294 | 11,487 / 1,015 |
  | techqa | 1,192 | 304 | 314 | 746 / 446 |
  | emanual | 1,054 | 132 | 132 | 901 / 153 |

* Only about 11% of rows are hallucinated. The configs cap finqa at 2,000 training rows
  (`max_finqa_samples`) and use class weights, and the results report F1 and macro-F1 next to accuracy.

## 2. TRIVIA+ (human labels)

* GitHub: https://github.com/amazon-science/hallucination-benchmark-trivialplus (paper: https://arxiv.org/abs/2605.11330, ACL 2026)
* Saved to `data/person3_zainab/triviaplus/triviaplus_dataset.parquet` (one file; the `split` column is train, valid or test)
* Licence: CC BY-NC-ND 4.0, so the data is never shared.
* Fields used: `article` (context), `question`, `answer` (the LLM response) and
  `response_level_label_binary` (0 = faithful, 1 = hallucinated; majority vote of human annotators).
* Splits: train 2,263, valid 316, test 645. Hallucinated: 34% of train, 39% of valid, 35% of test.
* Context length: median 1,840 characters, 90th percentile 30,598. The prompt is cut to 1,536 tokens
  (`max_length`), and only the context is shortened.
* `response_level_label_binary_ws_llm_aaj` holds labels from an LLM judge. They agree with the human labels
  on 75.3% of rows. The run `qwen3_triviaplus_llmlabels.yaml` trains on them and tests on the human labels.

## Models

* Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B (smoke test with https://huggingface.co/Qwen/Qwen3-0.6B)
* Llama-3.2-1B-Instruct: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct (gated: set `HF_TOKEN`)

Training on a T4: 4-bit QLoRA, gradient checkpointing, batch size 1, gradient accumulation 16, fp16.
