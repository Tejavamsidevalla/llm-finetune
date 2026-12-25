"""Score the model on the test set. Usage: evaluate.py NAME [--adapter DIR] [--limit N]"""
import argparse, json, re, time
from collections import Counter
from pathlib import Path
from mlx_lm import batch_generate, load
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from common import LABELS, MODEL

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--adapter")
p.add_argument("--limit", type=int, default=1200)  # test.jsonl is already shuffled
a = p.parse_args()

rows = [json.loads(l)["messages"] for l in open("data/test.jsonl")][: a.limit]
gold = [m[-1]["content"] for m in rows]
model, tok = load(MODEL, adapter_path=a.adapter)
prompts = [tok.apply_chat_template(m[:-1], add_generation_prompt=True) for m in rows]
t = time.time()
raw = []
for i in range(0, len(prompts), 256):
    raw += batch_generate(model, tok, prompts[i : i + 256], max_tokens=8).texts

def parse(s):
    hits = re.findall(r"bearish|bullish|neutral", s.lower())
    return hits[0] if hits else "invalid"

pred = [parse(s) for s in raw]
res = {
    "n": len(gold),
    "accuracy": accuracy_score(gold, pred),
    "macro_f1": f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0),
    "f1_per_class": dict(zip(LABELS, f1_score(gold, pred, labels=LABELS, average=None, zero_division=0))),
    "invalid": pred.count("invalid"),
    "predicted": Counter(pred),
    "confusion_rows_true": confusion_matrix(gold, pred, labels=LABELS + ["invalid"]).tolist(),
    "seconds": round(time.time() - t, 1),
}
print(json.dumps(res, indent=1))
print("sample raw replies:", raw[:5])
if a.name != "smoke":
    Path("results").mkdir(exist_ok=True)
    out = [{"text": m[1]["content"], "gold": g, "pred": q, "raw": s} for m, g, q, s in zip(rows, gold, pred, raw)]
    Path(f"results/{a.name}.json").write_text(json.dumps({"metrics": res, "rows": out}, indent=1))
