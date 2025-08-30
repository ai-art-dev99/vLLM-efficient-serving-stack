#!/usr/bin/env bash
set -euo pipefail
# Simple helper to run lm-eval-harness against the router's OpenAI endpoint.
# Requires: pip install lm-eval==0.4.2 (or latest) and OPENAI_API_KEY (unused for vLLM) + OPENAI_BASE_URL
#
# Example:
#   export OPENAI_BASE_URL=http://localhost:8080/v1
#   export OPENAI_API_KEY=dummy
#   ./bench/run_lm_eval.sh llama-3.1-8b-instruct mmlu,hellaswag
#
MODEL=${1:-"llama-3.1-8b-instruct"}
TASKS=${2:-"hellaswag"}
lm-eval --model openai-chat-completions --model_args model=$MODEL --tasks $TASKS --batch_size 1 --output_path bench/lm_eval_results
