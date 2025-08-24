# SentimentText — Explainable Sentiment (PyTorch)
Fine‑tune DistilBERT on SST‑2 and explain predictions with Captum Integrated
Gradients.

## Quickstart
1) Create & activate a venv; install deps: see requirements.txt.
2) Train: `python train.py`
3) Infer: `python infer.py --text 'I absolutely loved this movie!' --k 8`

## Results
- Accuracy: 90.8% • F1: 90.8%
## Example output
Prediction: Positive | P(neg)=0.000 P(pos)=1.000
Top tokens:
        loved 0.806
   absolutely 0.422
        movie 0.302
         this 0.283
            i 0.100
            ! 0.000
