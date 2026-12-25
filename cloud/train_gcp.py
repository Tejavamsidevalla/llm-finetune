"""Cloud version of the experiment, using PyTorch and PEFT instead of MLX.

Scores the original model, fine-tunes it with LoRA, scores it again, then saves the adapter
and metrics. Settings match train.sh, so the results can be compared with the first run.
"""
import argparse, json, random, re, time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ["bearish", "bullish", "neutral"]

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="folder with train.jsonl and test.jsonl")
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=600)
p.add_argument("--batch-size", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--rank", type=int, default=8)
p.add_argument("--limit", type=int, default=1200, help="test tweets to score")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--bf16", action="store_true", help="faster on CPUs with AMX, such as Google Cloud C3")
a = p.parse_args()

random.seed(a.seed)
torch.manual_seed(a.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
gpu = device == "cuda"
dtype = torch.float16 if gpu else torch.bfloat16 if a.bf16 else torch.float32
print("device:", torch.cuda.get_device_name() if gpu else device, flush=True)

read = lambda name: [json.loads(l)["messages"] for l in open(Path(a.data) / f"{name}.jsonl")]
train, test = read("train"), read("test")[: a.limit]  # test.jsonl is already shuffled

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
# T4 GPUs have no bfloat16, so the frozen weights are float16 and the adapter stays float32.
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device)


def prompt_text(m):
    return tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def score(name):
    model.eval()
    start, pred = time.time(), []
    for i in range(0, len(test), 64):
        batch = tok([prompt_text(m) for m in test[i : i + 64]], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model.generate(**batch, max_new_tokens=8, do_sample=False, temperature=None, top_p=None, top_k=None)
        for reply in tok.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True):
            pred.append((re.findall("bearish|bullish|neutral", reply.lower()) or ["invalid"])[0])
    gold = [m[-1]["content"] for m in test]
    res = {
        "accuracy": round(accuracy_score(gold, pred), 4),
        "macro_f1": round(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0), 4),
        "caught": {l: f"{sum(g == q == l for g, q in zip(gold, pred))}/{gold.count(l)}" for l in LABELS},
        "invalid": pred.count("invalid"),
        "seconds": round(time.time() - start, 1),
    }
    print(name, json.dumps(res), flush=True)
    return res


def collate(rows):
    """Pads on the right and hides the prompt from the loss, so only the answer is graded."""
    pairs = []
    for m in rows:
        prompt = tok(prompt_text(m), add_special_tokens=False)["input_ids"]
        full = tok(tok.apply_chat_template(m, tokenize=False), add_special_tokens=False)["input_ids"]
        assert full[: len(prompt)] == prompt
        pairs.append((full, len(prompt)))
    width = max(len(f) for f, _ in pairs)
    pad = lambda ids, value: ids + [value] * (width - len(ids))
    return {
        "input_ids": torch.tensor([pad(f, tok.pad_token_id) for f, _ in pairs], device=device),
        "attention_mask": torch.tensor([pad([1] * len(f), 0) for f, _ in pairs], device=device),
        "labels": torch.tensor([pad([-100] * n + f[n:], -100) for f, n in pairs], device=device),
    }


before = score("before")

# MLX multiplies the adapter by 20. PEFT multiplies by alpha / rank, so alpha is 20 x rank.
model = get_peft_model(model, LoraConfig(
    task_type="CAUSAL_LM", r=a.rank, lora_alpha=20 * a.rank, lora_dropout=0.0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
model.print_trainable_parameters()
params = [q for q in model.parameters() if q.requires_grad]
optimizer = torch.optim.Adam(params, lr=a.lr)
scaler = torch.amp.GradScaler("cuda", enabled=gpu)

model.train()
start, order, losses = time.time(), [], []
for step in range(1, a.steps + 1):
    if len(order) < a.batch_size:
        order = random.sample(range(len(train)), len(train))
    batch = collate([train[order.pop()] for _ in range(a.batch_size)])
    with torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32):
        loss = model(**batch).loss
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    losses.append(loss.item())
    if step % 50 == 0 or step == a.steps:
        recent = losses[-50:]
        print(f"step {step} loss {sum(recent) / len(recent):.3f} {time.time() - start:.0f}s", flush=True)
train_seconds = round(time.time() - start, 1)

after = score("after")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
model.save_pretrained(out / "adapter")
(out / "metrics.json").write_text(json.dumps(
    {"model": MODEL, "settings": vars(a), "device": device, "test_tweets": len(test),
     "train_seconds": train_seconds, "before": before, "after": after}, indent=1))
print("saved to", out, flush=True)
