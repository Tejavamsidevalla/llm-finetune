"""Settings shared by every step, so before and after use the same prompt."""
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET = "zeroshot/twitter-financial-news-sentiment"
LABELS = ["bearish", "bullish", "neutral"]  # index = dataset label id
SYSTEM = (
    "You classify the sentiment of financial tweets for the stock or market mentioned. "
    "bearish = negative news, bullish = positive news, neutral = neither. "
    "Reply with exactly one word: bearish, bullish or neutral."
)


def messages(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
