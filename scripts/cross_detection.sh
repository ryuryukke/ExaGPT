#!/bin/bash
# Evaluate the same datastore (arXiv, GPT-4) on other domains and generators
set -eu
cd "$(dirname "$0")/.."

python src/run.py --src_domain arxiv --src_model gpt4 --trg arxiv_gpt4 reddit_gpt4 arxiv_chatgpt
