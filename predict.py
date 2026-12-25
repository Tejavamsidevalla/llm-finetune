"""Label one headline. Usage: predict.py "Tesla shares jump after record deliveries" """
import sys
from mlx_lm import generate, load
from common import MODEL, messages

if len(sys.argv) != 2:
    sys.exit(__doc__)
model, tok = load(MODEL, adapter_path="adapters")
prompt = tok.apply_chat_template(messages(sys.argv[1]), add_generation_prompt=True)
print(generate(model, tok, prompt, max_tokens=8).strip())
