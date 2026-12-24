# News topic web app

A small web app that uses the DistilBERT model from [bbc-news-classifier](https://github.com/Mubydeji/bbc-news-classifier) to sort an article into one of five topics.

**It is not online yet.** You can run it on your own computer.

In testing, a simple word count method scored a little higher than this model (98.8% against 97.9%). I used DistilBERT here to practise training a model and putting it in an app.

## How it works

The page sends your text to a FastAPI server. The server gets the model from Hugging Face when it starts and returns the topic, with a chance for each of the five.

## Run it

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu

export MODEL_REPO_ID="muby26/bbc-news-distilbert"
export MODEL_FILENAME="distilbert_news_classifier.pt"

uvicorn app.main:app --reload
```

Then open `http://localhost:8000`.

## Put it online with Render

1. On Render, choose New, then Web Service, and connect this repo.
2. Render finds the `Dockerfile`. Choose the Free plan.
3. Add `MODEL_REPO_ID` and `MODEL_FILENAME` with the values above.
4. Click Create Web Service.

## Limits

The model learned from BBC news only. It may get informal, technical or non-English text wrong.
