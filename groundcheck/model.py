"""CPU-only natural language inference. Policy is always the premise."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Scores:
    contradiction: float
    entailment: float
    neutral: float


class Inference(Protocol):
    def score(self, premise: str, hypothesis: str) -> Scores | None:
        """Return None if the pair cannot be evaluated in full."""
        ...


class MiniLM:
    repo = "cross-encoder/nli-MiniLM2-L6-H768"
    revision = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def asset(name):
            try:
                return hf_hub_download(
                    self.repo, name, revision=self.revision, local_files_only=True
                )
            except FileNotFoundError:
                return hf_hub_download(self.repo, name, revision=self.revision)

        self.tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.session = ort.InferenceSession(
            asset("onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )

    def score(self, premise, hypothesis):
        import numpy as np

        pair = self.tokenizer.encode(premise, hypothesis)
        if len(pair.ids) > 512:
            return None
        fields = {
            "input_ids": pair.ids,
            "attention_mask": pair.attention_mask,
            "token_type_ids": pair.type_ids,
        }
        inputs = {
            x.name: np.array([fields[x.name]], dtype=np.int64)
            for x in self.session.get_inputs()
        }
        logits = self.session.run(None, inputs)[0][0]
        weights = np.exp(logits - logits.max())
        # Label order comes from the pinned model's config.json.
        return Scores(*map(float, weights / weights.sum()))
