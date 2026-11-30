import json
import os
import re
from functools import lru_cache

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from Conversational_query.conv_model import get_ref
from LLM.llm_model import get_qwen
from Retrieval.search import search

CACHE_PATH = "generated.json"
MAX_CHUNK_TOKENS = 2000
MAX_PRED_TOKENS = 500


@lru_cache(maxsize=1)
def get_judge():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-4.1-3b")
    model = AutoModelForCausalLM.from_pretrained(
        "ibm-granite/granite-4.1-3b", dtype=dtype
    )
    model.to(device)
    model.eval()
    return model, tokenizer


JUDGE_SYSTEM = """You are a precise evaluator of question answering systems.
You compare a GENERATED answer to a REFERENCE answer for the same QUESTION.

Field "correct":
- 2 if the generated answer gives the same key information as the reference. Paraphrases, different formats ("18 months" vs "about 18 months", "Hardin County" vs "Hardin County, Kentucky") and extra non-contradictory details are accepted.
- 1 if the key information is missing, wrong, or contradicts the reference.
- 0 if the generated answer says it cannot answer or that the information is not available.
- The reference is the ground truth, even if you believe it is wrong. Never use your own knowledge to decide who is right.
- Compare meaning, not wording. Ignore citation markers like [Passage 1].

Yes/no questions:
- The generated answer must take the same position as the reference.
- If the question is negated ("Did X not ...?"), "yes" means agreeing with the negated statement. Interpret the reference and the generated answer the same way.
- A generated answer that states the fact asserted by the reference without writing "yes" counts as the same answer.
- If the answer is nuanced, judge whether it supports the reference's answer to the question asked.

Field "grounded":
- 1 if every factual claim in the generated answer is supported by the CHUNKS, 0 if at least one claim is not supported. This is independent of "correct". Extra details count here, not in "correct".
- If the generated answer says it cannot answer, use 1.

Examples:
Q: When did the Gettysburg address argue that America was born? Ref: 1776. Gen: "...born in 1776." -> correct 2 (same as reference).
Q: Which county was Lincoln born in? Ref: Hardin County. Gen: "Hardin County, Kentucky." -> correct 2 (extra detail, no contradiction).
Q: Did Lincoln sign the National Banking Act of 1863? Ref: yes. Gen: "Yes, ... and also the acts of 1864 and 1865." -> correct 2.
Q: Did the community not reserve great attention to his theory? Ref: yes. Gen: "Yes, it did not give great attention." -> correct 2.
Q: Who assassinated Lincoln? Ref: John Wilkes Booth. Gen: "Lee Harvey Oswald." -> correct 1 (wrong).
Q: Who assassinated Lincoln? Ref: John Wilkes Booth. Gen: "The requested information is not available in the provided documents." -> correct 0 (no answer).

Reply with JSON only, no other text:
{"reason": "<one short sentence>", "correct": 2 or 1 or 0, "grounded": 1 or 0}"""

JUDGE_USER = """Question: {q}
Reference answer: {ref}
Generated answer: {pred}

CHUNKS:
{chunks}"""


def parse_verdict(text: str) -> dict:
    """Extrait {"reason", "correct" (0/1/2), "grounded" (0/1)} de la sortie du juge."""
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if data.get("correct") in (0, 1, 2):
                return {
                    "reason": data.get("reason", ""),
                    "correct": int(data["correct"]),
                    "grounded": data.get("grounded"),
                }
        except json.JSONDecodeError:
            pass
    m = re.search(r'"correct"\s*:\s*([012])', text)
    if m:
        return {"reason": "", "correct": int(m.group(1)), "grounded": None}
    return {"reason": f"UNPARSABLE: {text[:100]}", "correct": None, "grounded": None}


def truncate(text, tokenizer, max_token=2000):
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return tokenizer.decode(ids[:max_token]) if len(ids) > max_token else text


def generate_answers(questions, use_cache=True):
    """Reformulation + retrieval + generation. Sauvegarde le resultat dans CACHE_PATH."""
    if use_cache and os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)
        if len(cache["responses"]) == len(questions):
            print(f"Generation rechargee depuis {CACHE_PATH}")
            return cache["responses"], cache["chunks"]
        print("Cache ignore : taille differente du jeu de test")

    qwen = get_qwen()
    reform_model = get_ref()

    reform_model.model.to("cuda")
    q_reformulated = []
    for q in tqdm(questions, desc="Reformulation"):
        q_reformulated.append(reform_model.reformulate(q))
    reform_model.model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    responses, chunks_ = [], []
    qwen.model.to("cuda")
    for q in tqdm(q_reformulated, desc="Generation"):
        context = search(q)
        chunks_.append(context)
        responses.append(qwen.generate(context=context, question=q))
    qwen.model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"responses": responses, "chunks": chunks_, "reformulated": q_reformulated},
            f,
            ensure_ascii=False,
            default=str,
        )
    return responses, chunks_


def score(path_to_qa: str = r"smmall_test.csv", use_cache=True):
    csv = pd.read_csv(path_to_qa)
    questions, answers = csv["question"], csv["answer"]
    assert len(questions) == len(
        answers
    ), "questions et answers n'ont pas la même longueur"

    responses, chunks_ = generate_answers(list(questions), use_cache=use_cache)

    model, tokenizer = get_judge()
    model.to("cuda")
    verdicts = []
    for i in tqdm(range(len(answers)), desc="Judging"):
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": JUDGE_USER.format(
                    q=questions.iloc[i],
                    ref=answers.iloc[i],
                    pred=truncate(str(responses[i]), tokenizer, MAX_PRED_TOKENS),
                    chunks=truncate(str(chunks_[i]), tokenizer, MAX_CHUNK_TOKENS),
                ),
            },
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        tqdm.write(f"{i}: {inputs['input_ids'].shape[1]} tokens dans le prompt")

        try:
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
        except torch.OutOfMemoryError:
            tqdm.write(f"OOM sur la question {i}, ignoree")
            verdicts.append({"reason": "OOM", "correct": None, "grounded": None})
            del inputs
            torch.cuda.empty_cache()
            continue

        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        verdicts.append(parse_verdict(text))
        del out, inputs
        torch.cuda.empty_cache()

    df = pd.DataFrame(
        {
            "question": questions,
            "reference": answers,
            "generated": responses,
            "correct": [v["correct"] for v in verdicts],
            "grounded": [v.get("grounded") for v in verdicts],
            "reason": [v["reason"] for v in verdicts],
        }
    )
    valid = df["correct"].dropna()
    accuracy = (valid == 2).mean() if len(valid) else float("nan")
    return df, accuracy


if __name__ == "__main__":
    df, accuracy = score()
    print(df[["question", "correct", "grounded", "reason"]])
    n_ok = int(df["correct"].notna().sum())
    print(
        f"Accuracy (correct == 2): {accuracy:.2%} ({n_ok}/{len(df)} jugements exploitables)"
    )
    grounded = pd.to_numeric(df["grounded"], errors="coerce").dropna()
    if len(grounded):
        print(f"Grounded: {grounded.mean():.2%} ({len(grounded)} jugements)")
    df.to_csv("judge_results.csv", index=False)
