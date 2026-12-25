#!/bin/bash
# Detection on the same domain and generator as the datastore (arXiv, GPT-4)
set -eu
cd "$(dirname "$0")/.."

python src/run.py --src_domain arxiv --src_model gpt4 --trg arxiv_gpt4
