# explain.py

import torch
from captum.attr import IntegratedGradients
from transformers import AutoTokenizer, AutoModelForSequenceClassification

CKPT = "./checkpoints/best"


class Explainer:
    def __init__(self, ckpt_dir: str = CKPT):
        """
        Loads tokenizer & model and selects an appropriate device (MPS on Apple
        Silicon if available, otherwise CPU).
        """
        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir)

        # Device: prefer Apple MPS if available
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.model.to(self.device)
        self.model.eval()

    def _forward_embeddings(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor):
        """
        Forward that accepts embeddings directly (continuous inputs), which
        is what Integrated Gradients requires for text models.
        """
        out = self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        return out.logits  # Captum will index this via `target`

    def explain(self, text: str, target: int | None = None, steps: int = 50):
        """
        Computes token-level attributions using Integrated Gradients.

        Args:
            text: input string to explain.
            target: optional target class index. If None, uses the model's predicted class.
            steps: IG path steps (higher = smoother but slower).

        Returns:
            tokens: list[str] BPE tokens (including specials like [CLS], [SEP]).
            scores: list[float] normalized |attribution| per token in [0, 1].
            probs:  list[float] softmax probabilities over classes.
        """
        # Tokenize and move tensors to device
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        enc = {k: v.to(self.device) for k, v in enc.items()}

        # 1) Get prediction & probs first (for default `target`)
        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0)  # (num_classes,)
            pred_class = int(torch.argmax(probs).item())

        if target is None:
            target = pred_class

        # 2) Build continuous inputs for IG: use the embedding vectors
        emb_layer = self.model.get_input_embeddings()              # nn.Embedding
        inputs_embeds = emb_layer(enc["input_ids"]).detach()       # (1, seq_len, hidden)
        inputs_embeds.requires_grad_(True)

        # 3) Run Integrated Gradients on embeddings
        ig = IntegratedGradients(lambda emb, mask: self._forward_embeddings(emb, mask))
        attributions, _ = ig.attribute(
            inputs=inputs_embeds,
            additional_forward_args=(enc["attention_mask"],),
            baselines=torch.zeros_like(inputs_embeds),
            target=target,
            n_steps=steps,
            return_convergence_delta=True,
        )

        # 4) Reduce embedding-dim attributions -> per-token score
        token_attr = attributions.sum(dim=-1).squeeze(0)  # (seq_len,)

        # 5) Normalize absolute scores into [0, 1] for easy visualization
        s = token_attr.abs()
        s_min = s.min()
        s_max = s.max()
        scores = ((s - s_min) / (s_max - s_min + 1e-6)).detach().cpu().tolist()

        # 6) Convert ids -> tokens and return CPU lists
        tokens = self.tokenizer.convert_ids_to_tokens(enc["input_ids"].squeeze(0).tolist())
        probs_list = probs.detach().cpu().tolist()

        return tokens, scores, probs_list
