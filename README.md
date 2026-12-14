# Resume ranker audit

**Does an AI judge whether a person fits a job, or does it only recognize resumes?** A complete ranking pipeline in Rust, and the tests that show what its score really means.

[![476 of 477 test resumes were already in the training data](films/poster.jpg)](films/4a-fit-or-familiar.mp4)

## Results

On a public dataset of labeled resume and job pairs, a lookup table that **never reads the job ad** beats the best AI. After removing that shortcut, its score drops to zero.

| Ranker | Usual score (NDCG@10) | Fit only (correlation) |
|---|---|---|
| Random order | 0.57 | −0.02 |
| Keywords | 0.60 | 0.11 |
| Cross-encoder | 0.63 | 0.11 |
| Embeddings | 0.68 | 0.23 |
| Language model (4B) | 0.69 | **0.24** |
| **Lookup table, no job ad** | **0.74** | **0.00** |

Why: 476 of the 477 test resumes also appear in the training data with other jobs, and some are rated well everywhere. The AI models do see some real fit. It is just much weaker than the usual score suggests.

![Usual metric on the left, fit only on the right](paper/figs/rank.png)

Two more checks: one line stuffed with words from the ad raised every model's score, and the name at the top of a resume moved some scores by small amounts.

## How it works

```mermaid
flowchart LR
  J[Job ad] --> S[Keyword and embedding search]
  R[643 resumes] --> S
  S --> T[50 candidates]
  T --> X[Cross-encoder in Rust on the Mac GPU]
  T --> L[Local language model]
  X --> O[Ordered list]
  L --> O
  O --> C[Checks: no-ad baseline, fit-only score, name and keyword probes]
```

| File | Contents |
|---|---|
| [`crates/rerank`](crates/rerank/src/main.rs) | All rankers, the probes and the timed pipeline |
| [`crates/embed`](crates/embed/src) | Embedding model and cross-encoder in Rust |
| [`within.py`](experiments/within.py) | The fit-only score: subtract the average of each resume and each job |
| [`audit.py`](experiments/audit.py) | Finds resumes that are in both training and test data |

## Quick start

You need an Apple Silicon Mac, [Rust](https://rustup.rs) 1.88 or newer, and Python 3. `setup.sh` downloads the dataset and two small models (about 300 MB).

```bash
./setup.sh
```
```bash
cargo build --release
```
```bash
target/release/rerank rank
```

This scores every pair with every ranker except the language model. It overwrites files in `results/`; `git checkout results` brings the published ones back.

<details><summary><b>Add the language model, the probes and the pipeline</b></summary>

```bash
./serve.sh
```
This starts the language model with [vLLM](https://github.com/vllm-project/vllm) on port 8100. On a Mac it needs the [vllm-metal](https://github.com/vllm-project/vllm-metal) plugin. Keep it running and use a second terminal.

```bash
target/release/rerank rank --llm
```
```bash
envs/py/bin/python experiments/within.py
```
```bash
target/release/rerank probe
```
```bash
target/release/rerank pipeline
```

Scoring all pairs with the language model took about half an hour on the test laptop.
</details>

## Good to know

- **Do not use these scores to reject people.** Nothing here shows that they predict how well somebody does a job.
- Before you trust any ranker, compare it with a baseline that cannot see the job.
- One dataset, 46 usable job ads and noisy labels, so the intervals are wide.

## Learn more

- **Paper:** [paper/paper.pdf](paper/paper.pdf)
- **Short films** (2 to 3 minutes): [the idea](films/4a-fit-or-familiar.mp4), [build a ranker, then break it](films/4b-build-a-resume-ranker-then-break-it.mp4)
- **Lessons:** [12. Reranking, and a shortcut](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/12-reranking-and-a-shortcut.mp4) · [25. The ranker's lab](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/25-the-rankers-lab.mp4)

## The whole series

| Repository | What it is |
|---|---|
| [table-aware-chunker](https://github.com/AbhimanyuBhagwati/table-aware-chunker) | Cut documents without separating a number from its meaning |
| [insurance-clause-search](https://github.com/AbhimanyuBhagwati/insurance-clause-search) | Find the right clause from everyday words |
| [permission-aware-vector-search](https://github.com/AbhimanyuBhagwati/permission-aware-vector-search) | Search a million documents, return only what the user may read |
| [resume-ranker-audit](https://github.com/AbhimanyuBhagwati/resume-ranker-audit) | Does a ranker judge fit, or only recognize resumes? |
| [rag-release-gate](https://github.com/AbhimanyuBhagwati/rag-release-gate) | Stop chatbot updates that make answers worse |
| [rust-next-to-python](https://github.com/AbhimanyuBhagwati/rust-next-to-python) | The same programs in both languages, measured |
| [rag-in-rust-course](https://github.com/AbhimanyuBhagwati/rag-in-rust-course) | 46 videos and a handbook that explain all of it |

## About this project

Built by Abhimanyu Bhagwati with an AI coding agent (Claude Code). The paper is not peer reviewed. All timings are from one laptop, an Apple M3 Max with 36 GB; yours will differ.

Code: [MIT](LICENSE). The [dataset](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) contains text from resumes, and its author states no licence, so it is **not** included here. The setup script downloads it from its source. Only scores and index numbers are in `results/`.
