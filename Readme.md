# RAG Question Answering with LLM-as-Judge Evaluation

An end-to-end Retrieval-Augmented Generation (RAG) pipeline, built and evaluated on a single consumer GPU (8 GB VRAM): LLM-based question reformulation, dense retrieval over a LanceDB index, grounded generation with citations, and a two-layer evaluation (a deterministic retrieval metric plus an LLM-as-judge for the generated answers).

The focus of the project is **measurement**. The judge was audited against its own outputs, found to be inconsistent on several cases, and its prompt was rewritten as a result (see [Evaluation](#evaluation)).

> **Status:** experimental. Results come from a small evaluation set and have not been validated against human labels yet. Limitations are listed explicitly [below](#limitations).

## Architecture

```mermaid
flowchart LR
    Q[User question] --> R[Question reformulation<br/>LLM]
    R --> S[Retrieval<br/>embeddings + LanceDB]
    S --> G[Generation<br/>Qwen, cited passages]
    G --> A[Answer with citations]
    S -.-> H[Answer hit rate<br/>deterministic]
    A -.-> J[LLM-as-judge<br/>ibm-granite/granite-4.1-3b]
```

1. **Reformulation**: an LLM rewrites the question into a standalone query.
2. **Retrieval**: the query is embedded with a sentence-transformers model and matched against a LanceDB index. **TODO: embedding model, chunking strategy, chunk size and overlap, and the value of k.**
3. **Generation**: a Qwen model answers only from the retrieved passages and cites them (`[Passage 1]`). If the passages do not contain the answer, it says so.
4. **Evaluation**: retrieval is scored with a deterministic answer hit rate, generation with an LLM judge.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Deep learning | PyTorch (CUDA 12.8 wheels, required for RTX 50 series), Hugging Face Transformers, Accelerate |
| Retrieval | sentence-transformers, LanceDB, pyarrow |
| Data | pandas, Hugging Face Datasets |
| Models | `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen3-4B` (**TODO: state which one reformulates and which one generates**), judge: `ibm-granite/granite-4.1-3b` |
| Tooling | Poetry, pre-commit (black, flake8, interrogate, standard hooks) |

## Repository structure

```
.
├── LLM/                    # generator (Qwen) wrapper
├── Retrieval/              # search over the vector index
├── Conversational_query/   # question reformulation model
├── Processing/             # corpus processing and indexing (TODO: confirm)
├── evaluation/             # LLM-as-judge and retrieval hit-rate scripts
├── dataset/                # question/answer files (qa.csv, small test sets)
├── main.py                 # run the full pipeline on one question
├── pyproject.toml          # dependencies (Poetry)
└── .pre-commit-config.yaml
```

## Getting started

### Requirements

- An NVIDIA GPU with CUDA 12.8 support (developed on an RTX 5050 Laptop, 8 GB VRAM)
- Python 3.11 or newer (3.12 used for development)
- [Poetry](https://python-poetry.org/)

### Installation

```bash
git clone https://github.com/papsissoko/<repo-name>.git
cd <repo-name>
poetry install
poetry run pre-commit install
```

### Run the pipeline

Edit the question in `main.py`, then:

```bash
poetry run python main.py
```

The script prints a warning when the reformulated question differs from the original one.

### Run the evaluation

```bash
# Generation quality (LLM-as-judge), writes judge_results.csv
poetry run python evaluation/LLM_as_judge.py

# Retrieval quality (answer hit rate), writes retrieval_hits.csv
poetry run python evaluation/Hit_rate.py
```

**GPU memory note.** With 8 GB of VRAM, a 4B generator and a 3.8B judge in half precision do not fit together. Run the stages one after the other, free the GPU between them (`del model; gc.collect(); torch.cuda.empty_cache()`), or use 4-bit quantization.

## Evaluation

RAG quality is measured in two separate layers, so that a bad answer can be traced back to retrieval or to generation.

### 1. Retrieval: answer hit rate

Without annotated relevant chunks, standard Recall@k cannot be computed. As a proxy, the **answer hit rate** checks whether the reference answer appears in the retrieved text, after normalization (lowercasing, accent removal, punctuation and whitespace cleanup). A second, more permissive **token-level** variant checks that every word of the reference is present, which handles cases like "General McClellan" versus "George B. McClellan".

With N the number of questions, `ref_i` the reference answer of question i and `T_i` the concatenated text of its top-k retrieved chunks:

```
hit_exact  = (1 / N) * sum_i 1[ norm(ref_i) is a substring of norm(T_i) ]
hit_tokens = (1 / N) * sum_i 1[ every token of norm(ref_i) appears in norm(T_i) ]
```

This is not Recall@k: no relevant chunks are annotated, so the metric only checks that the answer text was available to the generator.

References that are yes/no (for example "Yes." or "No.") cannot be located in a passage, so they score poorly by construction. Results are therefore reported with and without them.

| Subset | N | hit_exact | hit_tokens |
|---|---|---|---|
| All questions | 437 | 66.1% | 70.5% |
| Excluding yes/no-style references | 374 | 72.5% | 80.8% |
| Excluding yes/no-style references, 3 words or fewer | 273 | 78.8% | 84.3% |
| Yes/no-style references only | 63 | 28.6% | 9.5% |


This is a proxy: it shows the answer was available to the generator, not that the best passage was ranked first, and it can produce false positives when a year or a name appears in an unrelated passage.

### 2. Generation: LLM-as-judge

A judge model compares each generated answer with the reference and returns JSON. The judge prompt is explicit about the grading rules:

- the reference is the ground truth, and the judge must not use its own knowledge;
- paraphrases, format differences and extra non-contradicting details are accepted;
- for yes/no questions the answer must take the same position, with a rule for negated questions;
- an abstention ("information not available") counts as incorrect;
- an additional `grounded` field checks that every claim is supported by the retrieved chunks.

| Metric | Value |
|---|---|
| Judged correct (`correct` = 2) | 125 / 150 = 83.3% (95% CI 76.6 to 88.4) |
| Judged grounded (`grounded` = 1) | 140 / 150 = 93.3% (95% CI 88.2 to 96.3) |
| Correct and grounded | 121 / 150 = 80.7% (95% CI 73.6 to 86.2) |
| Judge parsing failures (counted as failures) | 1 / 150 with no score at all, 5 / 150 with `correct` only |

Breakdown of the 150 questions:

| Case | Count | Share |
|---|---|---|
| Good RAG (correct and grounded) | 121 | 80.7% |
| Retrieval problem (incorrect but grounded) | 12 | 8.0% |
| Wrong generation (partially correct, grounded) | 7 | 4.7% |
| Response not justified (`grounded` missing) | 5 | 3.3% |
| At least one reference not supported | 4 | 2.7% |
| Judge parsing error (no score) | 1 | 0.7% |


## Limitations

- **Small evaluation set for generation**: 50 questions, so the confidence interval is about 25 points wide. Differences of a few points are not meaningful.
- **The judge is not validated against human labels.** Its decisions should be checked on a labeled sample (agreement rate) before any number is quoted as a final score.
- **Small judge model**: a 3.8B judge is fragile on negations and nuanced yes/no answers.
- **Retrieval metric is a proxy** (see above) and is only meaningful for questions whose answer is a span of text.
- **Some questions are not answerable in isolation** (for example "What is named after him?"), which is a property of the dataset and not of the system.
- **No ablation yet** on the reformulation step, so its benefit is not measured.
- The `grounded` field is requested from the judge but is not yet stored in the output CSV.



### Some images

![Apperçu](images\RAG1.png)
![Apperçu](images\RAG2.png)
![Apperçu](images\RAG3.png)


## Author

Pap Sissoko, data science engineering student at IMT Nord Europe.
[GitHub](https://github.com/papsissoko) · [LinkedIn](https://www.linkedin.com/in/pap-sissoko)

#   R A G _ Q W E N  
 