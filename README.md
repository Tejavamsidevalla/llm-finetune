# Fine-tuning a small LLM to read financial tweets

LoRA fine-tune of [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) that labels
a financial tweet or headline **bullish**, **bearish** or **neutral**. It runs entirely in the cloud, with nothing to
install. Training takes under 3 minutes on a Google Colab GPU, or about 33 minutes on a 4-CPU Google Cloud machine.

**Run it in your browser:** [try the trained model](https://colab.research.google.com/github/Tejavamsidevalla/llm-finetune/blob/main/cloud/try_model_colab.ipynb) or
[repeat the whole experiment](https://colab.research.google.com/github/Tejavamsidevalla/llm-finetune/blob/main/cloud/finetune_colab.ipynb) (choose a T4 GPU).

The question: does fine-tuning beat simply writing a better prompt?

## Results

All of these were scored on the same 1,200 test tweets.

| | Original prompt | Best of 6 prompts | Fine-tuned (first run, MLX) | Fine-tuned (Colab, T4 GPU) | Fine-tuned (Google Cloud, CPU) |
|---|---|---|---|---|---|
| Accuracy | 48.6% | 74.8% | 83.1% | **87.3%** | 87.0% |
| Macro F1 | 0.345 | 0.569 | 0.764 | **0.830** | 0.819 |
| Bearish caught | 1 of 175 | 56 of 175 | 114 of 175 | **131 of 175** | 108 of 175 |
| Bullish caught | 200 of 221 | 61 of 221 | 148 of 221 | 175 of 221 | 186 of 221 |
| Neutral caught | 382 of 804 | 780 of 804 | 735 of 804 | 742 of 804 | 750 of 804 |

- Always answering "neutral" scores 67% accuracy, so macro F1 is the fairer measure.
- In the first run, fine-tuning gains 34.5 points of accuracy over the original prompt, but 8.3 over a good one.
  The second comparison is the honest one.
- The Colab and Google Cloud runs use the same tweets and code settings, but different number formats and hardware.
  They score almost the same overall. The Colab one catches more bearish tweets, the Google Cloud one more bullish tweets.
- The first run uses the same tweets and main settings, but a different library and tweet order. With one run of each
  setup, the cause of its lower score is unknown.
- The original prompt catches the most bullish tweets only because it calls 765 of 1,200 tweets bullish,
  and is right 26% of the time. The fine-tuned models are right 74% (first run) and 82% (Colab) of the time.
- The first run and the prompt comparison were done on a laptop, before the project moved to the cloud.

## Method

- **Data:** [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
  (MIT licence). Its validation split is the test set here. 400 training tweets are held out for validation.
- **Leakage:** 81 training tweets that match a test tweet, ignoring links and punctuation, are removed.
- **Training:** LoRA rank 8 on all layers, 600 steps of 8 tweets, learning rate 1e-4. Loss is computed on the answer only.
- **Prompt baseline:** six prompts compared on the validation tweets. Only the winner was scored on the test tweets.

## Run it in the cloud

| Notebook | What it does | Machine |
|---|---|---|
| [try_model_colab.ipynb](https://colab.research.google.com/github/Tejavamsidevalla/llm-finetune/blob/main/cloud/try_model_colab.ipynb) | Labels your own tweets with the trained model | Any, no GPU needed |
| [finetune_colab.ipynb](https://colab.research.google.com/github/Tejavamsidevalla/llm-finetune/blob/main/cloud/finetune_colab.ipynb) | Downloads the data, scores the original model, trains it and scores it again | T4 GPU |

Open a notebook and choose **Runtime → Run all**. For the second one, first choose **Runtime → Change runtime type → T4 GPU**.
To keep your changes, choose **File → Save a copy in Drive**.

**Google Cloud (Vertex AI):** `cloud/job.yaml` runs the whole experiment as one job: it downloads the data, scores the
original model, trains it, scores it again and saves the result to a storage bucket. The machine is deleted when the job
ends. The full run took 40 minutes on a `c3-standard-4` machine, with no GPU. The steps are at the top of the file. This is
a paid service.

## Files

- `cloud/`: the notebooks, the Vertex AI job, and the trained adapter and results from the Colab run (`colab_run1/`),
  and the results of the Google Cloud run (`vertex_run1/`)
- `results/`: scores from the first run and the prompt comparison
- `adapters/` and the Python scripts in the main folder: the first run, kept as a record of how its results were made

## Limits

- The better model still misses about a quarter of bearish and a fifth of bullish tweets.
- The dataset page does not say who labelled the tweets or how, so scores measure agreement with those labels.
- The tweets seem to date from around 2019 and 2020, so newer news may score lower.
- One training run per setup, with one seed. It labels tone and does not predict prices.
