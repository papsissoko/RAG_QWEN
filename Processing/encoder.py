from sentence_transformers import SentenceTransformer
import torch
from functools import lru_cache

device = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache
def get_encoder():
    model = SentenceTransformer(
        "Qwen/Qwen3-Embedding-0.6B",
        model_kwargs={"device_map": "auto"},
        tokenizer_kwargs={"padding_side": "left"},
    )
    return model


def encode(chunk: str):
    model = get_encoder()
    return model.encode(chunk)
