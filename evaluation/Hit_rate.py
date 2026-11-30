import re, unicodedata
import pandas as pd
from Retrieval.search import search


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def load_factual(path=r"dataset\qa.csv", max_words=6):
    df = pd.read_csv(path).dropna(subset=["question", "answer"])
    ans = df["answer"].astype(str).str.strip()
    mask = ~ans.str.lower().isin(["yes", "no"]) & (
        ans.str.split().str.len() <= max_words
    )
    return df[mask].reset_index(drop=True)


def as_text(context) -> str:
    if isinstance(context, (list, tuple)):
        return " ".join(getattr(c, "page_content", str(c)) for c in context)
    return getattr(context, "page_content", str(context))


def hit_exact(ref, text):
    return norm(ref) in norm(text)


def hit_tokens(ref, text):
    r = set(norm(ref).split())
    return bool(r) and r <= set(norm(text).split())


def main(queries=None):
    df = load_factual()
    queries = list(queries) if queries is not None else df["question"].tolist()
    texts = [as_text(search(q)) for q in queries]
    df["hit_exact"] = [hit_exact(r, t) for r, t in zip(df["answer"], texts)]
    df["hit_tokens"] = [hit_tokens(r, t) for r, t in zip(df["answer"], texts)]
    df.to_csv("retrieval_hits.csv", index=False)
    print(df.loc[~df["hit_exact"], ["question", "answer", "hit_tokens"]])
    n = len(df)
    return {
        "n": n,
        "hit_exact": float(df["hit_exact"].mean()) if n else None,
        "hit_tokens": float(df["hit_tokens"].mean()) if n else None,
    }


if __name__ == "__main__":
    print(main())
