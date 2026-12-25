#!/bin/bash
# Reduce the cost with fewer text pairs and approximate search (WikiHow, ChatGPT)
set -eu
cd "$(dirname "$0")/.."

python src/run.py --src_domain wikihow --src_model chatgpt --trg wikihow_chatgpt --train_size 500 --index ivfpq
