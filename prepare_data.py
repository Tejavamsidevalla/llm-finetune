"""Download the dataset and write train/valid/test files for mlx_lm.lora."""
import json, random, re
from pathlib import Path
from datasets import load_dataset
from common import DATASET, LABELS, messages

def norm(t):
    return re.sub(r"\W+", " ", re.sub(r"https?://\S+", "", t).lower()).strip()

ds = load_dataset(DATASET)
test = list(ds["validation"])
seen = {norm(r["text"]) for r in test}
# Drop training tweets that match a test tweet once links/punctuation are ignored.
train = [r for r in ds["train"] if norm(r["text"]) not in seen]
print("removed near-duplicates of test tweets:", len(ds["train"]) - len(train))
random.Random(0).shuffle(train)
random.Random(0).shuffle(test)
splits = {"valid": train[:400], "train": train[400:], "test": test}
Path("data").mkdir(exist_ok=True)
for name, rows in splits.items():
    with open(f"data/{name}.jsonl", "w") as f:
        for r in rows:
            m = messages(r["text"]) + [{"role": "assistant", "content": LABELS[r["label"]]}]
            f.write(json.dumps({"messages": m}) + "\n")
    print(name, len(rows))
