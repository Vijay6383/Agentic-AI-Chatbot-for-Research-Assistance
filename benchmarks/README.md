# Search benchmark

How well does the app's search find the right passage? Measured on two public test collections from
[BEIR](https://github.com/beir-cellar/beir), with the app's own search code (`ChunkIndex.add` and
`SearchService.search`), in all four modes.

## Run it

Postgres and Qdrant must be running, as for the app (`DATABASE_URL`, `QDRANT_URL`). From the
project folder:

```
uv sync --all-extras
uv run python -m benchmarks.run_search --dataset scifact    # or nfcorpus, or small
```

The run makes its own database (next to the configured one, so the database user must be allowed to
create one) and its own Qdrant collection, and removes both at the end, also after an error or
Ctrl+C. The app's data is not read or changed. A process that is killed outright leaves them
behind; their names contain `bench_`.

The data is downloaded once from Hugging Face ([SciFact](https://huggingface.co/datasets/BeIR/scifact),
[NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus) and their `-qrels`), at the revisions
written in `beir.py`, into `datasets/` next to the models folder. Every file is checked against its
checksum before it is read. Both datasets are licensed CC BY-SA 4.0 (their dataset cards); they are
not part of this repository.

## What is measured

- **SciFact:** 300 test questions (scientific claims), 5,183 abstracts.
- **NFCorpus:** 323 test questions (nutrition and health), 3,633 abstracts, with relevance grades 1
  and 2.
- **small:** 100 of the SciFact test questions with 1,000 abstracts, all relevant ones among them,
  drawn with a fixed seed. The checks on GitHub run it and fail when an nDCG@10 is more than 0.02
  below `baseline_small.json`. It has fewer wrong answers to choose from than SciFact, so its scores
  are higher and mean nothing on their own.

Each abstract is one document with one chunk (the app's splitter is not used), its title is the file
name, and each search asks for 20 results (the app asks for 6). So the searches, and the reranking
model too, read the title in front of the text. A text longer than the embedding model's 512 tokens
is cut there.

- **nDCG@10:** how high the relevant abstracts stand in the first 10 (1 is the best possible order).
  The grade is the gain, as in trec_eval, which BEIR uses.
- **Recall@20:** the share of the relevant abstracts that are among the 20. Reranking only reorders
  the 20 results of the hybrid search, so it cannot change this number.
- **MRR@10:** 1 / the place of the first relevant abstract.
- **Times:** one question at a time after a warm-up, measured around the whole search call
  (embedding the question, Qdrant, Postgres, reranking), on the computer named below, with the
  services on the same computer.

## Results

Measured on 22 December 2026 (UTC) at commit `29f7aa8`, on an Intel Xeon Gold 6254 at 3.1 GHz with
8 logical cores and 32 GB of memory, Windows Server 2022, on the CPU. Models:
`BAAI/bge-small-en-v1.5` for meaning (FastEmbed's quantized ONNX file), Qdrant 1.20.4's BM25 for
keywords, `Xenova/ms-marco-MiniLM-L-6-v2` for reranking. The full numbers are in `results/`.

### SciFact

| Search | nDCG@10 | Recall@20 | MRR@10 | Median time | 95th percentile |
|---|---|---|---|---|---|
| keyword only | 0.689 | 0.870 | 0.650 | 11 ms | 13 ms |
| meaning only | 0.707 | 0.873 | 0.675 | 25 ms | 33 ms |
| hybrid | 0.727 | 0.897 | 0.692 | 27 ms | 33 ms |
| hybrid + reranking | 0.702 | 0.897 | 0.668 | 668 ms | 929 ms |

### NFCorpus

| Search | nDCG@10 | Recall@20 | MRR@10 | Median time | 95th percentile |
|---|---|---|---|---|---|
| keyword only | 0.327 | 0.180 | 0.530 | 10 ms | 13 ms |
| meaning only | 0.343 | 0.202 | 0.526 | 25 ms | 36 ms |
| hybrid | 0.363 | 0.214 | 0.566 | 27 ms | 36 ms |
| hybrid + reranking | 0.364 | 0.214 | 0.587 | 662 ms | 831 ms |

Reranking only reorders the 20 results of the hybrid search, so both have the same Recall@20.
NFCorpus judges dozens of abstracts relevant for many questions, so 20 results can hold only a
small part of them.

### What helps, and what does not

- **Merging keyword and meaning search helps on both:** nDCG@10 is 0.02 above the better of the two
  alone (0.727 against 0.707 on SciFact, 0.363 against 0.343 on NFCorpus).
- **Reranking does not help on SciFact:** nDCG@10 falls from 0.727 to 0.702, below meaning search
  alone, and MRR@10 falls too. **On NFCorpus it changes nDCG@10 hardly at all** (0.363 to 0.364),
  though the first relevant abstract stands higher (MRR@10 from 0.566 to 0.587).
- It is also by far the slowest step: about 0.66 s instead of 0.03 s at the median.
- A likely reason, which we have not tested: the reranking model was trained on web search queries
  and passages (MS MARCO), and SciFact's questions are scientific claims to be checked.

The app still reranks by default. These are two collections of abstracts, not the documents people
upload, and no setting was tuned on either of them. The differences have not been tested for
statistical significance.

### Compared with published results

nDCG@10 on the same test questions, as a check that the search works as it should:

| | SciFact | NFCorpus |
|---|---|---|
| Keyword only, here | 0.689 | 0.327 |
| BM25, title and text in one field | 0.679 | 0.322 |
| BM25, title and text in two fields | 0.665 | 0.325 |
| Meaning only, here | 0.707 | 0.343 |
| bge-small-en-v1.5 | 0.713 | 0.343 |

Sources: BM25 from Kamalloo et al., [Resources for Brewing BEIR](https://arxiv.org/abs/2306.07471),
Table 3 ("flat" is one field, "multifield" two); bge-small from the MTEB results in the
[model card](https://huggingface.co/BAAI/bge-small-en-v1.5) of `BAAI/bge-small-en-v1.5`.

The largest gap is 0.024 (keyword search against two fields on SciFact); against one field, which
is what the app does, it is 0.010. Small gaps are expected: Qdrant's BM25 has its own stemmer, stop
words and settings, the app uses FastEmbed's quantized copy of the embedding model, and it puts the
title in front of the text.

## What this does not show

- English only, and only abstracts of scientific and medical papers.
- One chunk per document: it says nothing about splitting long documents, about tables, or about
  the other parts of reading a PDF.
- One user and a few thousand chunks, one search at a time: nothing about many users or large
  collections.
- Only the search, not the answers that a language model writes from it.
