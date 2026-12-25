"""Print before/after scores and example tweets the fine-tune fixed or broke."""
import json
from common import LABELS
b, a = (json.load(open(f"results/{n}.json")) for n in ("before", "after"))
gold = [r["gold"] for r in b["rows"]]
assert gold == [r["gold"] for r in a["rows"]], "different test sets"
print(f"always-neutral accuracy: {gold.count('neutral') / len(gold):.3f}")
for k in ("accuracy", "macro_f1", "invalid"):
    print(k, round(b["metrics"][k], 3), "->", round(a["metrics"][k], 3))
for l in LABELS:
    hit = [sum(r["gold"] == r["pred"] == l for r in x["rows"]) for x in (b, a)]
    print(f"{l}: caught {hit[0]} -> {hit[1]} of {gold.count(l)}")
pairs = list(zip(b["rows"], a["rows"]))
fixed = [p for p in pairs if p[0]["pred"] != p[0]["gold"] == p[1]["pred"]]
broke = [p for p in pairs if p[0]["pred"] == p[0]["gold"] != p[1]["pred"]]
for name, ps in (("FIXED", fixed), ("BROKE", broke)):
    print(f"\n{name}: {len(ps)}")
    for x, y in ps[:6]:
        print(f"  [{x['gold']}] {x['pred']} -> {y['pred']}: {x['text'][:110]!r}")
