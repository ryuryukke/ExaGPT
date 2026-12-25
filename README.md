# ExaGPT

### This is the official repository for our [ACL 2026 Findings paper](https://arxiv.org/abs/2502.11336), "ExaGPT: Example-Based Machine-Generated Text Detection for Human Interpretability".

<p align="center">
<img width="513" height="416" alt="exagpt_image" src="assets/exagpt_image.png" />
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Made_with-python-blue.svg"/></a>
  <a href="https://ryuryukke.github.io/"><img src="https://img.shields.io/badge/NLP-NLP?label=Institute%20of%20Science%20Tokyo"/></a>
  <a href="https://mbzuai.ac.ae/"><img src="https://img.shields.io/badge/NLP-NLP?label=MBZUAI"/></a>
  <a href="https://arxiv.org/abs/2502.11336"><img src="https://img.shields.io/badge/arXiv-2502.11336-b31b1b.svg"/></a>
</p>

## TL;DR
We propose ExaGPT, an interpretable AI text detector that identifies a text by checking whether it shares more similar spans with human-written vs. machine-generated texts from a datastore and presents those spans as evidence for users to assess how reliably correct the decision is. ExaGPT achieves both high interpretability and significant performance, outperforming prior interpretable detectors by up to +37.0% accuracy at 1% FPR.

<details>
<summary><b>How ExaGPT Works</b></summary>
<p align="center">
<img width="773" height="400" alt="exagpt" src="assets/exagpt.png" />
</p>

- _Datastore_: Every n-gram span of the human-written and LLM-generated texts is embedded with an embedding model.
- _Span scoring_: For each target span, retrieve the top-k similar spans, and compute the length, reliability (mean similarity), and prediction (ratio of LLM-generated neighbors) scores.
- _Span selection_: The text is segmented by dynamic programming so that the spans are long and have highly similar neighbors.
- _Detection_: It averages the prediction scores of the selected spans. The retrieved spans are presented as the evidence for the decision.
</details>

## 📢 Updates
- July 2026: 🎉 Accepted to **ACL 2026 Findings**! See you in San Diego🇺🇸

## 💨 Quick Start
Build environment (Python 3.9):
```
$ git clone https://github.com/ryuryukke/ExaGPT.git
$ cd ExaGPT
$ conda env create -f environment.yml
$ conda activate faiss_gpu
```

Download the datasets and create `m4/{domain}_{generator}.jsonl`:
```
$ python src/prepare_data.py
```

Run detection with a datastore of arXiv abstracts by humans and GPT-4, on the test set of the same domain and generator:
```
$ python src/run.py --src_domain arxiv --src_model gpt4 --trg arxiv_gpt4
```
Evaluate the same datastore on other domains and generators:
```
$ python src/run.py --src_domain arxiv --src_model gpt4 --trg arxiv_gpt4 reddit_gpt4 arxiv_chatgpt
```
The full datastore (2,000 text pairs) is large: up to 36M spans and 162 GB of GPU memory in total. To reduce the cost, use fewer pairs and approximate search:
```
$ python src/run.py --src_domain wikihow --src_model chatgpt --trg wikihow_chatgpt --train_size 500 --index ivfpq
```

Use `all` as `--src_domain` or `--src_model` for a mixed datastore. See `python src/run.py --help` for all options.

## 📚 Datasets
We employ the English subset of the M4 benchmark, with up to 3,000 pairs of human-written and LLM-generated texts for each combination. Please use `src/prepare_data.py` to download the data from the original sources.

| Source | Generators | Domains |
|:-----------|:--------|:----------|
| [M4](https://github.com/mbzuai-nlp/M4) ([paper](https://aclanthology.org/2024.eacl-long.83/)) | ChatGPT, Dolly-v2 | Wikipedia, Reddit, WikiHow, arXiv |
| [M4GT-Bench](https://github.com/mbzuai-nlp/M4GT-Bench) ([paper](https://aclanthology.org/2024.acl-long.218/)) | GPT-4 | Wikipedia, Reddit, WikiHow, arXiv |

## 🏃‍♂️ Running on a custom dataset
Add `m4/{domain}_{generator}.jsonl` with the fields `human_text` and `machine_text` on each line, and register the names in `DOMAINS` and `MODELS` in `src/run.py`. The first 2,000 shuffled pairs are used for the datastore and the next 500 for the test.

In the paper, we selected the weight of the length score (`--alpha`, from 0 to 1) for each dataset in advance on its validation set. For custom datasets, it is 0.5 by default, and we recommend selecting it on your own validation set.

## ✍️ Citation
If you find our code or ideas useful in your research, please cite our work:
```
@inproceedings{koike-etal-2026-exagpt,
    title = "{E}xa{GPT}: Example-Based Machine-Generated Text Detection for Human Interpretability",
    author = "Koike, Ryuto and Kaneko, Masahiro and Niwa, Ayana and Nakov, Preslav and Okazaki, Naoaki",
    editor = "Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.380/",
    doi = "10.18653/v1/2026.findings-acl.380",
    pages = "7702--7715",
    ISBN = "979-8-89176-395-1"
}
```

## Acknowledgements
This work was supported by JSPS KAKENHI Grant Number 25H01137, JST K Program Japan Grant Number JPMJKP24C3, and JST SPRING, Japan Grant Number JPMJSP2106. These research results were obtained from the commissioned research (No.22501) by National Institute of Information and Communications Technology (NICT), Japan. We used ABCI 3.0 provided by AIST and AIST Solutions with support from "ABCI 3.0 Development Acceleration Use".
