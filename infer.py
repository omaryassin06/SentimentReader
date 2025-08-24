# infer.py
import argparse, json
import torch
from explain import Explainer, CKPT

# Define a set of special tokens to ignore in the explanation
SPECIAL = {"[CLS]", "[SEP]", "[PAD]"}

def top_tokens(tokens, scores, k=8):
    """
    Get the top k tokens with the highest scores.

    Args:
        tokens (list[str]): The list of tokens.
        scores (list[float]): The list of scores corresponding to the tokens.
        k (int, optional): The number of top tokens to return. Defaults to 8.

    Returns:
        list[tuple[str, float]]: The top k tokens with their scores.
    """
    # Filter out special tokens and sort the tokens by their scores in descending order
    pairs = [(t, s) for t, s in zip(tokens, scores) if t not in SPECIAL]
    pairs.sort(key=lambda x: x[1], reverse=True)
    # Return the top k tokens
    return pairs[:k]

def main():
    """
    Main function for the inference script.
    """
    # Create an argument parser to parse the command line arguments
    parser = argparse.ArgumentParser(description="SentimentReader CLI — predict sentiment and show highlights")
    parser.add_argument("--text", type=str, help="Input sentence to analyze")
    parser.add_argument("--k", type=int, default=8, help="Top-k tokens to show")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of pretty text")
    # Parse the command line arguments
    args = parser.parse_args()
    
    # Initialize the explainer with the pre-trained model checkpoint
    ex = Explainer(CKPT)
    # Get the explanation for the input text
    tokens, scores, probs = ex.explain(args.text)
    # Get the predicted class label
    pred_id = int(torch.tensor(probs).argmax().item())
    label = "Positive" if pred_id == 1 else "Negative"
    # Get the top k tokens with the highest scores
    topk = top_tokens(tokens, scores, k=args.k)
    
    # If the --json flag is set, print the output in JSON format
    if args.json:
        # Create a dictionary to store the output
        out = {
            "text": args.text,
            "prediction": label,
            "probs": {"neg": round(probs[0], 4), "pos": round(probs[1], 4)},
            "highlights": [{"token": t, "score": round(float(s), 4)} for t, s in topk],
        }
        # Print the output in JSON format
        print(json.dumps(out, ensure_ascii=False))
    else:
        # Print the output in a human-readable format
        print(f"Prediction: {label} | P(neg)={probs[0]:.3f} P(pos)={probs[1]:.3f}")
        print("Top tokens:")
        for t, s in topk:
            print(f" {t:>12s} {s:.3f}")

if __name__ == "__main__":
    main()