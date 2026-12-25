# Fine-tuning a small LLM to read financial tweets

LoRA fine-tune of [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) that labels
a financial tweet or headline **bullish**, **bearish** or **neutral**. It trains in under 3 minutes on a free
Google Colab GPU, or about 13 minutes on an Apple M4 laptop.

**Run it in your browser:** [try the trained model](https://colab.research.google.com/github/Tejavamsidevalla/llm-finetune/blob/main/cloud/try_model_colab.ipynb) or
[repeat the whole experiment](https://colab.research.google.com/github/Tejavamsidevalla/llm-finetune/blob/main/cloud/finetune_colab.ipynb) (choose a T4 GPU).

The question: does fine-tuning beat simply writing a better prompt?

## Results

All three were scored on the same 1,200 test tweets.

| | Original prompt | Best of 6 prompts | Fine-tuned (MLX, Mac) | Fine-tuned (PyTorch, Colab T4) |
|---|---|---|---|---|
| Accuracy | 48.6% | 74.8% | 83.1% | **87.3%** |
| Macro F1 | 0.345 | 0.569 | 0.764 | **0.830** |
| Bearish caught | 1 of 175 | 56 of 175 | 114 of 175 | **131 of 175** |
| Bullish caught | 200 of 221 | 61 of 221 | 148 of 221 | 175 of 221 |
| Neutral caught | 382 of 804 | 780 of 804 | 735 of 804 | 742 of 804 |

- Always answering "neutral" scores 67% accuracy, so macro F1 is the fairer measure.
- On the Mac, fine-tuning gains 34.5 points of accuracy over the original prompt, but 8.3 over a good one.
  The second comparison is the honest one.
- The two fine-tuned runs use the same tweets and main settings, but different libraries and tweet order. With one run
  of each, the cause of the gap between them is unknown.
- The original prompt catches the most bullish tweets only because it calls 765 of 1,200 tweets bullish,
  and is right 26% of the time. The fine-tuned models are right 74% (Mac) and 82% (Colab) of the time.

## Method

- **Data:** [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
  (MIT licence). Its validation split is the test set here. 400 training tweets are held out for validation.
- **Leakage:** 81 training tweets that match a test tweet, ignoring links and punctuation, are removed.
- **Training:** LoRA rank 8 on all layers, 600 steps of 8 tweets, learning rate 1e-4. Loss is computed on the answer only.
- **Prompt baseline:** six prompts compared on the validation tweets. Only the winner was scored on the test tweets.

## Run it on a Mac

The Colab links above need no setup. This version needs a Mac with Apple silicon, because it uses [MLX](https://github.com/ml-explore/mlx).

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python predict.py "Tesla shares jump after record deliveries"

The trained adapter is included. To repeat the experiment:

    .venv/bin/python prepare_data.py
    .venv/bin/python evaluate.py before
    ./train.sh
    .venv/bin/python evaluate.py after --adapter adapters
    .venv/bin/python compare.py
    .venv/bin/python prompt_test.py

## Limits

- The better model still misses about a quarter of bearish and a fifth of bullish tweets.
- The dataset page does not say who labelled the tweets or how, so scores measure agreement with those labels.
- The tweets seem to date from around 2019 and 2020, so newer news may score lower.
- One training run per setup, with one seed. It labels tone and does not predict prices.
