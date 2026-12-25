"""Can a better prompt match fine-tuning? Original model only, no adapter.
Prompts are chosen on valid.jsonl; only the winner is scored on the test tweets."""
import copy, json, random, re, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.models.cache import make_prompt_cache
from sklearn.metrics import accuracy_score, f1_score
from common import LABELS, MODEL, SYSTEM

RULES = SYSTEM + (
    "\nRules: downgrades, price target cuts, missed earnings, falling shares or layoffs are bearish. "
    "Upgrades, 'starts at Buy', raised targets, beaten earnings or rising shares are bullish. "
    "Plain announcements, questions, general news and politics are neutral. "
    "Most tweets are neutral, so use bearish or bullish only when the direction is clear."
)
read = lambda n: [json.loads(l)["messages"] for l in open(f"data/{n}.jsonl")]
train, valid, test = read("train"), read("valid"), read("test")[:1200]

def shots(per_class, seed):
    rng, out = random.Random(seed), []
    for l in LABELS:
        out += rng.sample([m for m in train if m[-1]["content"] == l], per_class)
    rng.shuffle(out)
    return [t for m in out for t in m[1:]]

VARIANTS = {
    "original prompt": (SYSTEM, []),
    "rules": (RULES, []),
    "6 examples": (SYSTEM, shots(2, 1)),
    "12 examples (set A)": (SYSTEM, shots(4, 1)),
    "12 examples (set B)": (SYSTEM, shots(4, 2)),
    "rules + 12 examples": (RULES, shots(4, 1)),
}
model, tok = load(MODEL)

def predict(variant, rows, cached=True):
    system, ex = VARIANTS[variant]
    ps = [tok.apply_chat_template([{"role": "system", "content": system}, *ex, m[1]],
                                  add_generation_prompt=True) for m in rows]
    k = 0  # length of the prefix shared by every prompt: compute it once and reuse it
    while cached and all(len(p) > k + 1 and p[k] == ps[0][k] for p in ps):
        k += 1
    raw = []
    if k:
        base = make_prompt_cache(model)
        model(mx.array([ps[0][:k]]), cache=base)
        mx.eval([c.state for c in base])
    for i in range(0, len(ps), 200):
        b = [p[k:] for p in ps[i:i + 200]]
        kw = {"prompt_caches": [copy.deepcopy(base) for _ in b]} if k else {}
        raw += batch_generate(model, tok, b, max_tokens=8, **kw).texts
    return [(re.findall("bearish|bullish|neutral", s.lower()) or ["invalid"])[0] for s in raw]

def score(rows, pred):
    g = [m[-1]["content"] for m in rows]
    return {"accuracy": round(accuracy_score(g, pred), 3),
            "macro_f1": round(f1_score(g, pred, labels=LABELS, average="macro", zero_division=0), 3),
            "caught": {l: f"{sum(a == b == l for a, b in zip(g, pred))}/{g.count(l)}" for l in LABELS},
            "invalid": pred.count("invalid")}

if __name__ == "__main__":
    v = "12 examples (set A)"
    same = sum(a == b for a, b in zip(predict(v, valid[:48]), predict(v, valid[:48], cached=False)))
    print(f"cache check: {same}/48 predictions identical", flush=True)
    res = {}
    for name in VARIANTS:
        t = time.time()
        res[name] = score(valid, predict(name, valid))
        print(f"valid | {name}: {res[name]} {time.time() - t:.0f}s", flush=True)
    best = max(res, key=lambda n: res[n]["macro_f1"])
    final = score(test, predict(best, test))
    print(f"TEST  | {best}: {final}")
    Path("results/prompt_test.json").write_text(json.dumps({"valid": res, "best": best, "test": final}, indent=1))
