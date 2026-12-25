import argparse
import gzip
import json
import os
import pickle
import random
import statistics
import time
from collections import defaultdict

import faiss
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# inference only: without this the autograd graph fills the GPU memory needed by faiss
torch.set_grad_enabled(False)

DOMAINS = ["wikipedia", "reddit", "wikihow", "arxiv"]
MODELS = ["chatgpt", "gpt4", "dolly"]
# selected in advance on each validation split
ALPHAS = {
    "wikipedia": {"chatgpt": 0.375, "gpt4": 0.125, "dolly": 0.0},
    "reddit": {"chatgpt": 0.25, "gpt4": 0.0, "dolly": 0.0},
    "wikihow": {"chatgpt": 0.0, "gpt4": 0.125, "dolly": 0.25},
    "arxiv": {"chatgpt": 0.125, "gpt4": 1.0, "dolly": 0.125},
}
DEFAULT_ALPHA = 0.5  # for mixed and custom datastores


# ---------------------------------------------------------------- data
def data_path(domain, model):
    return f"{root_path}/m4/{domain}_{model}.jsonl"


def load_dataset(path):
    with open(path, "r") as f:
        return [json.loads(x) for x in f.read().strip().split("\n")]


def load_split(path):
    """Shuffle with a fixed seed and return the (train, test) lines."""
    lines = load_dataset(path)
    random.seed(42)
    shuffled_lines = random.sample(lines, len(lines))
    return shuffled_lines[:2000], shuffled_lines[2000:2500]


def load_train_texts(domain, model):
    if domain == "all":
        human_train, llm_train = [], []
        for d in DOMAINS:
            train_lines, _ = load_split(data_path(d, model))
            human_train += [line["human_text"] for line in train_lines]
            llm_train += [line["machine_text"] for line in train_lines]
        human_train = random.sample(human_train, len(human_train))[:2000]
        llm_train = random.sample(llm_train, len(llm_train))[:2000]
    elif model == "all":
        llm_train = []
        for m in MODELS:
            train_lines, _ = load_split(data_path(domain, m))
            llm_train += [line["machine_text"] for line in train_lines]
        # human texts come from the last generator's file
        human_train = [line["human_text"] for line in train_lines]
        llm_train = random.sample(llm_train, len(llm_train))[:2000]
    else:
        train_lines, _ = load_split(data_path(domain, model))
        human_train = [line["human_text"] for line in train_lines]
        llm_train = [line["machine_text"] for line in train_lines]
    return human_train, llm_train


def load_test_texts(domain, model):
    _, test_lines = load_split(data_path(domain, model))
    human_test = [line["human_text"] for line in test_lines]
    llm_test = [line["machine_text"] for line in test_lines]
    return human_test, llm_test


# ---------------------------------------------------------------- span embeddings
def embed_texts(texts, args):
    """Yield (tokens, hidden states of the chosen layer) for each text, without special tokens."""
    batch_size = 20
    for i in tqdm(range(0, len(texts), batch_size), desc="BERT batch processing"):
        inputs = tokenizer(
            texts[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        outputs = embedding_model(**inputs, output_hidden_states=True)
        batch_hidden_states = outputs["hidden_states"][args.layer_index].cpu().numpy()
        for hidden_states, input_ids in zip(batch_hidden_states, inputs["input_ids"]):
            tokens = tokenizer.convert_ids_to_tokens(input_ids)
            start, end = (
                tokens.index(tokenizer.cls_token) + 1,
                tokens.index(tokenizer.sep_token),
            )
            yield tokens[start:end], hidden_states[start:end]


def iter_spans(tokens, hidden_states, ngram_range):
    """Yield (span range, n-gram, mean hidden state) for every span of the text."""
    for n in range(*ngram_range):
        for i in range(len(tokens) - n + 1):
            yield (
                (i, i + n),
                " ".join(tokens[i : i + n]),
                np.mean(hidden_states[i : i + n], axis=0),
            )


def build_datastore(human_train, llm_train, args):
    """Return a GPU index over all training spans and the (n-gram, range, text index, label) of each."""
    keys, values = [], []
    for texts, label in [(llm_train, "machine"), (human_train, "human")]:
        for text_index, (tokens, hidden_states) in enumerate(embed_texts(texts, args)):
            for span_range, ngram, key in iter_spans(
                tokens, hidden_states, args.ngram_range
            ):
                keys.append(key)
                values.append((ngram, span_range, text_index, label))

    keys = np.array(keys)
    faiss.normalize_L2(keys)
    print(f"Adding {len(keys)} spans into the faiss index...")
    dim = keys.shape[1]
    index = faiss.IndexFlatIP(dim)
    if args.index == "ivfpq":
        index = faiss.IndexIVFPQ(
            index, dim, args.nlist, args.pq_m, 8, faiss.METRIC_INNER_PRODUCT
        )
        index.nprobe = args.nprobe
    co = faiss.GpuMultipleClonerOptions()
    co.shard = True
    co.useFloat16 = (
        args.index == "ivfpq"
    )  # lookup tables for 64 sub-quantizers only fit on the GPU in fp16
    index = faiss.index_cpu_to_all_gpus(index, co)
    if args.index == "ivfpq":
        # faiss uses at most 256 training points per centroid
        index.train(keys[:: max(1, len(keys) // (256 * args.nlist))])
    index.add(keys)
    return index, values


# ---------------------------------------------------------------- scoring
def select_neighbors(distances, indices, values, k):
    """Take the top-k neighbors, skipping spans that overlap one already taken from the same text."""
    taken = defaultdict(list)
    ngrams, scores, labels = [], [], []
    for distance, index in zip(distances, indices):
        if index == -1:  # ivfpq can return fewer candidates than requested
            break
        ngram, (start, end), text_index, label = values[index]
        ranges = taken[(label, text_index)]
        if any(
            start <= prev_end and prev_start <= end for prev_start, prev_end in ranges
        ):
            continue
        ranges.append((start, end))
        ngrams.append(ngram)
        scores.append(distance)
        labels.append(label)
        if len(labels) == k:
            break
    return ngrams, scores, labels


def score_spans(texts, index, values, args):
    """For each text: {span range: [ngram, knn ngrams, prediction, reliability, length, knn distances, knn labels]}"""
    all_scores = []
    knn_time = 0
    embedded = list(embed_texts(texts, args))
    for tokens, hidden_states in tqdm(embedded, desc="scoring ngrams on test data..."):
        span_ranges, ngrams, queries = zip(
            *iter_spans(tokens, hidden_states, args.ngram_range)
        )
        queries = np.array(queries)
        faiss.normalize_L2(queries)
        # retrieve many candidates because overlapping ones are dropped afterwards
        tik = time.time()
        D, I = index.search(queries, 2048)
        knn_time += time.time() - tik

        scores = {}
        for span_range, ngram, distances, indices in zip(span_ranges, ngrams, D, I):
            knn_ngrams, knn_distances, knn_labels = select_neighbors(
                distances, indices, values, args.knn_instance_num
            )
            prediction = knn_labels.count("machine") / len(knn_labels)
            reliability = sum(knn_distances) / len(knn_distances)
            length = span_range[1] - span_range[0]
            scores[span_range] = [
                ngram,
                knn_ngrams,
                prediction,
                reliability,
                length,
                knn_distances,
                knn_labels,
            ]
        all_scores.append(scores)

    free_total = [torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())]
    gpu_memory = sum(total - free for free, total in free_total) / 1e9
    print(
        f"k-NN search: {knn_time / len(texts):.2f} sec/text, GPU memory: {gpu_memory:.1f} GB"
    )
    return all_scores


# ---------------------------------------------------------------- span selection
def get_info_standardization(human_scores, llm_scores):
    """Mean and standard deviation of the reliability and length scores, from 1000 sampled spans each."""
    reliabilities, lengths = [], []
    for scored_human, scored_llm in zip(human_scores, llm_scores):
        for value in [*scored_human.values(), *scored_llm.values()]:
            reliabilities.append(value[3])
            lengths.append(value[4])
    reliabilities = random.sample(reliabilities, len(reliabilities))[:1000]
    lengths = random.sample(lengths, len(lengths))[:1000]
    return {
        "avg_r": sum(reliabilities) / len(reliabilities),
        "sd_r": statistics.stdev(reliabilities),
        "avg_l": sum(lengths) / len(lengths),
        "sd_l": statistics.stdev(lengths),
    }


def select_spans_by_dp(scores, info, alpha, ngram_range):
    """Segment a text into spans that maximize the average of alpha * L + (1 - alpha) * R."""
    total_length = max(end for _, end in scores)
    span_max_length = ngram_range[1] - ngram_range[0]

    # dp[i] = (scores of the spans covering tokens [0, i) with a leading 0, start of the last span)
    dp = [([-float("inf")], None)] * total_length
    dp[0] = ([0], None)
    for i in range(1, total_length):
        for j in range(max(i - span_max_length, 0), i):
            r_score = (scores[(j, i)][3] - info["avg_r"]) / info["sd_r"]
            l_score = (scores[(j, i)][4] - info["avg_l"]) / info["sd_l"]
            cand = dp[j][0] + [(1 - alpha) * r_score + alpha * l_score]
            if sum(dp[i][0]) / max(len(dp[i][0]) - 1, 1) < sum(cand) / (len(cand) - 1):
                dp[i] = (cand, j)

    # trace back from the end
    spans, end = [], total_length - 1
    while end:
        start = dp[end][1]
        spans.append((start, end))
        end = start
    return spans[::-1]


def detect(texts, all_scores, info, alpha, label, args):
    """Select the spans of each text; the document score is the mean prediction score over them."""
    selected = [
        [
            scores[span]
            for span in select_spans_by_dp(scores, info, alpha, args.ngram_range)
        ]
        for scores in all_scores
    ]
    return {
        f"{label}_texts": texts,
        f"optimized_{label}_spans": [[s[0] for s in spans] for spans in selected],
        f"knn_spans_{label}": [[s[1] for s in spans] for spans in selected],
        f"{label}_reliable_scores": [[s[3] for s in spans] for spans in selected],
        f"{label}_scores": [
            sum(s[2] for s in spans) / len(spans) for spans in selected
        ],
        f"{label}_knn_distances": [[s[5] for s in spans] for spans in selected],
        f"{label}_knn_pred_label_dist": [[s[6] for s in spans] for spans in selected],
    }


# ---------------------------------------------------------------- evaluation
def evaluate(human_scores, llm_scores):
    scores = np.array(human_scores + llm_scores)
    labels = np.array([0] * len(human_scores) + [1] * len(llm_scores))
    fpr, tpr, thresholds = roc_curve(labels, scores)

    # as in the paper's numbers: the first operating point whose FPR exceeds 1%
    idx = np.argmax(fpr > 0.01)
    acc_fpr_1_percent = accuracy_score(labels, scores >= thresholds[idx])

    # threshold by Youden index
    preds = scores >= thresholds[np.argmax(tpr - fpr)]
    human_rec, machine_rec = (
        (~preds[labels == 0]).mean() * 100,
        preds[labels == 1].mean() * 100,
    )
    return {
        "AUROC": auc(fpr, tpr),
        "TPR": tpr[idx],
        "Acc@FPR=1%": acc_fpr_1_percent,
        "HumanRec": human_rec,
        "MachineRec": machine_rec,
        "AvgRec": (human_rec + machine_rec) / 2,
        "Acc": accuracy_score(labels, preds),
        "Precision": precision_score(labels, preds),
        "Recall": recall_score(labels, preds),
        "F1": f1_score(labels, preds),
    }


def dump(obj, path):
    with gzip.open(path, "wb") as f:
        pickle.dump(obj, f)


def load(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    targets = {f"{d}_{m}": (d, m) for d in DOMAINS for m in MODELS}
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src_domain",
        required=True,
        choices=DOMAINS + ["all"],
        help="domain of the datastore (all: mixed)",
    )
    parser.add_argument(
        "--src_model",
        required=True,
        choices=MODELS + ["all"],
        help="generator of the datastore (all: mixed)",
    )
    parser.add_argument(
        "--trg",
        required=True,
        nargs="+",
        choices=targets,
        help="one or more test sets",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        help="weight of the length score against the reliability score, from 0 to 1 "
        "(default: selected on the validation set, "
        f"{DEFAULT_ALPHA} for mixed and custom datastores)",
    )
    parser.add_argument(
        "--train_size",
        type=int,
        default=2000,
        help="number of text pairs in the datastore (default: %(default)s)",
    )
    parser.add_argument(
        "--test_size",
        type=int,
        default=500,
        help="number of text pairs to test (default: %(default)s)",
    )
    parser.add_argument(
        "--ngram_range",
        nargs=2,
        type=int,
        default=[1, 20],
        help="span lengths in tokens, the end is exclusive (default: 1 20)",
    )
    parser.add_argument(
        "--embedding_model",
        default="google-bert/bert-large-cased",
        help="BERT model to embed the spans (default: %(default)s)",
    )
    parser.add_argument(
        "--layer_index",
        type=int,
        default=2,
        help="hidden layer used for the embeddings (default: %(default)s)",
    )
    parser.add_argument(
        "--knn_instance_num",
        type=int,
        default=10,
        help="number of retrieved spans, k (default: %(default)s)",
    )
    parser.add_argument(
        "--index",
        choices=["flat", "ivfpq"],
        default="flat",
        help="flat: exact search, ivfpq: approximate search (default: %(default)s)",
    )
    parser.add_argument(
        "--nlist",
        type=int,
        default=4096,
        help="ivfpq: number of clusters (default: %(default)s)",
    )
    parser.add_argument(
        "--nprobe",
        type=int,
        default=64,
        help="ivfpq: number of clusters to search (default: %(default)s)",
    )
    parser.add_argument(
        "--pq_m",
        type=int,
        default=64,
        help="ivfpq: bytes per vector (default: %(default)s)",
    )
    parser.add_argument(
        "--result_dir",
        default=f"{root_path}/results",
        help="output directory (default: results/ in the repository)",
    )
    args = parser.parse_args()
    if args.src_domain == args.src_model == "all":
        parser.error("only one of --src_domain and --src_model can be 'all'")

    alpha = args.alpha
    if alpha is None:
        alpha = ALPHAS.get(args.src_domain, {}).get(args.src_model, DEFAULT_ALPHA)

    tokenizer = AutoTokenizer.from_pretrained(args.embedding_model)
    embedding_model = AutoModel.from_pretrained(args.embedding_model).eval().to(device)

    human_train, llm_train = load_train_texts(args.src_domain, args.src_model)
    human_train, llm_train = (
        human_train[: args.train_size],
        llm_train[: args.train_size],
    )
    os.makedirs(f"{args.result_dir}/span_scores", exist_ok=True)

    index, values = None, None
    for trg in args.trg:
        # get_info_standardization continues from the random state left by this call
        human_test, llm_test = load_test_texts(*targets[trg])
        human_test, llm_test = human_test[: args.test_size], llm_test[: args.test_size]

        setting = (
            f"{args.src_domain}_{args.src_model}_to_{trg}"
            f"_train_{args.train_size}_test_{args.test_size}_{args.embedding_model.split('/')[-1]}"
            f"_layer_{args.layer_index}_ngram_{args.ngram_range[0]}_{args.ngram_range[1]}_k_{args.knn_instance_num}"
        )
        if args.index == "ivfpq":
            setting += f"_ivfpq_{args.nlist}_{args.nprobe}_{args.pq_m}"
        print(f"Setting: {setting}, alpha: {alpha}")

        # span scores do not depend on alpha, so they are cached
        span_scores = []
        for texts, name in [(human_test, "human"), (llm_test, "llm")]:
            path = f"{args.result_dir}/span_scores/{setting}_{name}.pkl.gz"
            if os.path.exists(path):
                span_scores.append(load(path))
                continue
            if index is None:
                index, values = build_datastore(human_train, llm_train, args)
            span_scores.append(score_spans(texts, index, values, args))
            dump(span_scores[-1], path)
        human_span_scores, llm_span_scores = span_scores

        info = get_info_standardization(human_span_scores, llm_span_scores)
        human_results = detect(
            human_test, human_span_scores, info, alpha, "human", args
        )
        llm_results = detect(llm_test, llm_span_scores, info, alpha, "llm", args)
        metrics = evaluate(human_results["human_scores"], llm_results["llm_scores"])

        dump(
            {**human_results, **llm_results, "alpha": alpha, "metrics": metrics},
            f"{args.result_dir}/{setting}_alpha_{alpha}.pkl.gz",
        )
        print(f"{trg} " + ", ".join(f"{k}: {v}" for k, v in metrics.items()))
