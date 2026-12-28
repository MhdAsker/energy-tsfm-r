"""Local compatible translator. The language model chooses only a semantic label."""

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

LABELS = {"A": 1, "B": -1, "C": 0}
SYSTEM = (
    "Translate supplied weather evidence into a hypothesis about German intraday settlement "
    "price minus the already known day-ahead price for the stated delivery. A means upward "
    "spread pressure, B means downward spread pressure, C means abstain. A movement of wind "
    "is not a movement of price. Abstain if information is missing or conflicting. Use only "
    "the evidence supplied. Choose one letter and give no forecast level or magnitude."
)


class LocalTranslator:
    def __init__(self, cfg):
        self.repo, self.revision = cfg["local_translator_repo"], cfg["local_translator_revision"]
        path = snapshot_download(
            self.repo,
            revision=self.revision,
            local_files_only=True,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float32, local_files_only=True
        ).eval()
        self.ids = [self.tokenizer.encode(x, add_special_tokens=False) for x in LABELS]
        if any(len(x) != 1 for x in self.ids):
            raise RuntimeError("The fixed semantic labels must be single tokens")

    @torch.inference_mode()
    def choose(self, narratives, histories):
        prompts = []
        for text, values in zip(narratives, histories, strict=True):
            low, middle, high = np.nanquantile(values, [0.25, 0.5, 0.75])
            body = (
                f"Released context spread median {middle:.2f} EUR/MWh; quartiles "
                f"{low:.2f} and {high:.2f} EUR/MWh.\n"
                f"Verified forecast evidence: {text}\n"
                "For the specified delivery choose A, B, or C."
            )
            prompts.append(
                self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        tokens = self.tokenizer(
            prompts, padding=True, return_tensors="pt", add_special_tokens=False
        )
        logits = self.model(**tokens, logits_to_keep=1).logits[:, -1]
        scores = logits[:, [i[0] for i in self.ids]].softmax(dim=-1).cpu().numpy()
        labels = list(LABELS)
        return [
            {
                "prompt": prompt,
                "label": labels[int(row.argmax())],
                "sign": LABELS[labels[int(row.argmax())]],
                "abstain_choice_probability": float(row[-1]),
                "translator_model": f"{self.repo}@{self.revision}",
            }
            for prompt, row in zip(prompts, scores, strict=True)
        ]
