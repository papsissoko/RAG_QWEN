import lancedb
from lancedb.rerankers import RRFReranker
from pathlib import Path

from Processing.encoder import encode
import warnings
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cpu":
    warnings.warn("No GPU found this process may take a long time")


def search(
    q_embed: str,
    uri: str = r"miniwikipedia",
    table_name: str = "docs",
    limit: int = 5,
):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DB_PATH = PROJECT_ROOT / "miniwikipedia"
    db = lancedb.connect(DB_PATH)
    print(Path(uri).resolve())
    table = db.open_table(table_name)

    vectors = (
        table.search(query_type="hybrid", vector_column_name="chunk_emb")
        .vector(encode(q_embed))
        .text(q_embed)
        .rerank(RRFReranker())
        .select(["id", "chunk"])
        .limit(limit)
        .to_list()
    )

    context = "\n\n".join(
        f"[Passage {i} | Document: {vector['id']}\n" f"content : {vector['chunk']}"
        for i, vector in enumerate(vectors, start=1)
    )

    return context


if __name__ == "__main__":
    context = search(
        "What are the default size limits for file uploadsand total request size for the new multipart upload support onthe OpenAI-compatible API endpoints?"
    )
    print(context)
