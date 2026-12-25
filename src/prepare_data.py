"""Download M4 and M4GT-Bench, and write the 12 files m4/{domain}_{generator}.jsonl."""

import json
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor

root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = f"{root_path}/m4"

M4_URL = "https://raw.githubusercontent.com/mbzuai-nlp/M4/628bf0fcb2e8c6b7ffa71fd1af6be413aced8f7d/data"
# SubtaskB.jsonl of M4GT-Bench
M4GT_URL = "https://drive.usercontent.google.com/download?id=1zB18nuIqxccCAea0vtBdtFUeLTUODVP1&export=download&confirm=t"

# file name in m4/ -> file name in the M4 repository
M4_FILES = {
    "wikipedia_chatgpt": "wikipedia_chatgpt",
    "reddit_chatgpt": "reddit_chatGPT",
    "wikihow_chatgpt": "wikihow_chatGPT",
    "arxiv_chatgpt": "arxiv_chatGPT",
    "wikipedia_dolly": "wikipedia_dolly",
    "reddit_dolly": "reddit_dolly",
    "wikihow_dolly": "wikihow_dolly2",
    "arxiv_dolly": "arxiv_dolly",
}
# GPT-4 file -> (ChatGPT file with the same human texts, number of pairs)
GPT4_FILES = {
    "wikipedia_gpt4": ("wikipedia_chatgpt", 2995),
    "reddit_gpt4": ("reddit_chatgpt", 3000),
    "wikihow_gpt4": ("wikihow_chatgpt", 3000),
    "arxiv_gpt4": ("arxiv_chatgpt", 3000),
}


def data_path(name):
    return f"{data_dir}/{name}.jsonl"


def download_m4(name):
    path = data_path(name)
    if os.path.exists(path):
        return
    print(f"Downloading {name}...")
    with urllib.request.urlopen(f"{M4_URL}/{M4_FILES[name]}.jsonl") as response:
        with open(f"{path}.tmp", "wb") as f:
            shutil.copyfileobj(response, f)
    os.replace(f"{path}.tmp", path)


def load_gpt4_texts():
    """Return the GPT-4 texts of each domain, in the order of M4GT-Bench."""
    print("Downloading M4GT-Bench (about 350 MB)...")
    texts = {}
    with urllib.request.urlopen(M4GT_URL) as response:
        if "text/html" in response.headers.get("Content-Type", ""):
            raise RuntimeError("Google Drive refused the download. Please try again later.")
        for line in response:
            row = json.loads(line)
            if row["model"] == "gpt4":
                texts.setdefault(row["source"], []).append(row["text"])
    return texts


def write_gpt4(name, gpt4_texts):
    """Pair the GPT-4 texts with the human texts, which are in the same order in M4."""
    human_name, num_pairs = GPT4_FILES[name]
    with open(data_path(human_name), encoding="utf-8") as f:
        human_texts = [json.loads(line)["human_text"] for line in f]
    pairs = list(zip(human_texts, gpt4_texts))
    if len(pairs) != num_pairs:
        raise RuntimeError(f"{name}: expected {num_pairs} pairs, but got {len(pairs)}")
    path = data_path(name)
    with open(f"{path}.tmp", "w", encoding="utf-8") as f:
        for human_text, machine_text in pairs:
            row = {"human_text": human_text, "machine_text": machine_text}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(f"{path}.tmp", path)


if __name__ == "__main__":
    os.makedirs(data_dir, exist_ok=True)
    with ThreadPoolExecutor(4) as executor:
        list(executor.map(download_m4, M4_FILES))

    missing = [name for name in GPT4_FILES if not os.path.exists(data_path(name))]
    if missing:
        gpt4_texts = load_gpt4_texts()
        for name in missing:
            write_gpt4(name, gpt4_texts[name.split("_")[0]])
    print(f"The data is ready in {data_dir}")
