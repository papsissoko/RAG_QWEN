import pandas as pd
import re

slices = [r"\s-{3}\s+", r"\n\n", r"\n", r"(?<=[.?!])\s+"]


def chunk_cut(path_to_full_dataset: str, columns: list[str], max_word: int = 500):
    ds = pd.read_csv(path_to_full_dataset)
    chunks = []
    for column in columns:
        for i in range(len(ds)):
            texte = ds[column].iloc[i]
            id = ds["id"].iloc[i]

            if not isinstance(texte, str) or not texte.strip():
                continue
            chunks.append([id, create_chunk(texte, max_word)])
    return chunks


def nb_mots(texte: str) -> int:
    return len(texte.split())


def create_chunk(texte: str, max_word: int = 500):
    if "\n" not in texte and "\\n" in texte:
        texte = texte.replace("\\r\\n", "\n").replace("\\n", "\n")
    texte = texte.strip()
    if nb_mots(texte) <= max_word:
        return [texte]
    morceaux = [texte]
    for current_slice in slices:
        suivant = []
        for morceau in morceaux:
            if nb_mots(morceau) > max_word:
                suivant.extend(slice(morceau, current_slice))
            else:
                suivant.append(morceau)
        morceaux = [m.strip() for m in suivant if m.strip()]
        if all(nb_mots(m) <= max_word for m in morceaux):
            return morceaux
    cleaned = []
    for morceau in morceaux:
        mots = morceau.split()
        if len(mots) <= max_word:
            cleaned.append(morceau)
        else:
            cleaned.extend(
                " ".join(mots[k : k + max_word]) for k in range(0, len(mots), max_word)
            )
    return cleaned


def slice(texte: str, current_slice: str):
    return re.split(current_slice, texte)
