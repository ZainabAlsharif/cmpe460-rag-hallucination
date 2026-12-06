#!/usr/bin/env bash
# Person 3 - run the remaining experiments one after another in a single GPU session
# (Kaggle "Save & Run All" or Colab). Each run saves its own results file as soon as it
# finishes, so if the session stops early the finished runs are kept. The script exits
# with code 1 if any run failed.
#
#   bash src/person3_zainab/run_queue.sh            # all remaining runs
#   bash src/person3_zainab/run_queue.sh 4 5        # only some of them
#
# Llama needs the HF_TOKEN environment variable (gated model).
set -u
cd "$(dirname "$0")/../.."
C=configs/person3_zainab
STEPS=${*:-"4 5 6 7"}
FAILED=0

run() {  # run <label> <command...>; a failed run does not stop the queue
    local label=$1; shift
    echo "===== START $label $(date -u +%H:%M:%S)"
    "$@" 2>&1 | grep -av "it/s]\|s/it]"
    if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo "===== DONE  $label"; else echo "===== FAILED $label"; FAILED=$((FAILED + 1)); fi
}

for s in $STEPS; do
  case $s in
    4) run "Run 4: Llama-3.2-1B on RAGBench" \
         python -m src.person3_zainab.train --config $C/llama_ragbench.yaml ;;
    5) run "Run 5: Qwen3-1.7B on TRIVIA+ trained on LLM-judge labels" \
         python -m src.person3_zainab.train --config $C/qwen3_triviaplus_llmlabels.yaml ;;
    6) run "Optional: Qwen3-1.7B on TRIVIA+, LoRA rank 8" \
         python -m src.person3_zainab.train --config $C/qwen3_triviaplus.yaml --lora-r 8 ;;
    7) run "Optional: Qwen3-1.7B on TRIVIA+, LoRA rank 32" \
         python -m src.person3_zainab.train --config $C/qwen3_triviaplus.yaml --lora-r 32 ;;
    *) echo "unknown step $s"; FAILED=$((FAILED + 1)) ;;
  esac
done
echo "===== QUEUE FINISHED, $FAILED failed"
ls -la results/person3_zainab/ 2>/dev/null
[ "$FAILED" -eq 0 ]  # exit code 1 if any run failed
