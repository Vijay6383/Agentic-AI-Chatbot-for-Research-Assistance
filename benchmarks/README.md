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
uv run python -m benchmarks.tune_ranking                    # practice questions, about 25 minutes
uv run python -m benchmarks.exact_codes                     # exact codes, no downloads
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
- **Practice questions:** all 809 of SciFact's training and 324 of NFCorpus's development questions.
  Settings are chosen with them (`tune_ranking`), never with the test questions.
- **small:** 100 of the SciFact test questions with 1,000 abstracts, all relevant ones among them,
  drawn with a fixed seed. The checks on GitHub run it and fail when an nDCG@10 is more than 0.02
  below `baseline_small.json`. It has fewer wrong answers to choose from than SciFact, so its scores
  are higher and mean nothing on their own.

Each abstract is one document with one chunk (the app's splitter is not used), its title is the file
name, and each search asks for 20 results (the app asks for 6). So the searches, and the reranking
model too, read the title in front of the text.

Long abstracts are not read whole. The embedding model reads 512 tokens; when title and text are
longer (455 of SciFact's abstracts and 330 of NFCorpus's, about 9 %), the app shortens or drops the
title to keep the text, and cuts the end of a text that is too long by itself (345 and 250
abstracts). The reranking model reads at most 512 tokens of question and text together, so it sees
long abstracts cut too.

- **nDCG@10:** how high the relevant abstracts stand in the first 10 (1 is the best possible order).
  The grade is the gain, as in trec_eval, which BEIR uses.
- **Recall@20:** the share of the relevant abstracts that are among the 20. Reranking only reorders
  the 20 results of the hybrid search, so it cannot change this number.
- **MRR@10:** 1 / the place of the first relevant abstract.
- **Times:** one question at a time after a warm-up, measured around the whole search call
  (embedding the question, Qdrant, Postgres, reranking), on the computer named below, with the
  services on the same computer.

## Results

Test questions, measured on 23 December 2026 (UTC) at commit `4dbb152`, on an Intel Xeon Gold 6254
at 3.1 GHz with 8 logical cores and 32 GB of memory, Windows Server 2022, on the CPU. Models:
`BAAI/bge-small-en-v1.5` for meaning (FastEmbed's quantized ONNX file), Qdrant 1.20.4's BM25 for
keywords, `Xenova/ms-marco-MiniLM-L-6-v2` for reranking. The full numbers are in `results/`.

### SciFact

| Search | nDCG@10 | Recall@20 | MRR@10 | Median time | 95th percentile |
|---|---|---|---|---|---|
| keyword only | 0.689 | 0.870 | 0.650 | 11 ms | 13 ms |
| meaning only | 0.707 | 0.873 | 0.675 | 25 ms | 39 ms |
| hybrid | 0.727 | 0.897 | 0.692 | 28 ms | 37 ms |
| hybrid + reranking | 0.734 | 0.897 | 0.695 | 677 ms | 972 ms |

### NFCorpus

| Search | nDCG@10 | Recall@20 | MRR@10 | Median time | 95th percentile |
|---|---|---|---|---|---|
| keyword only | 0.327 | 0.180 | 0.530 | 10 ms | 12 ms |
| meaning only | 0.343 | 0.202 | 0.526 | 20 ms | 22 ms |
| hybrid | 0.363 | 0.214 | 0.566 | 23 ms | 29 ms |
| hybrid + reranking | 0.367 | 0.214 | 0.572 | 639 ms | 812 ms |

"Hybrid + reranking" is what the app does by default: the two searches and the reranking model each
have one vote on the order of the 20 (below). It only reorders the 20 results of the hybrid search,
so both have the same Recall@20. NFCorpus has 38 relevant abstracts per question on average (half of
the questions have 16 or fewer), so even a perfect search would reach only 0.77 here; ours finds
about 0.2.

### What helps, and what it costs

- **Merging keyword and meaning search helps on both:** nDCG@10 is 0.02 above the better of the two
  alone (0.727 against 0.707 on SciFact, 0.363 against 0.343 on NFCorpus). The differences between
  the modes on the test questions have not been tested for significance; SciFact's 0.020 may be
  chance.
- **The reranking model adds little on top:** 0.734 against 0.727 on SciFact and 0.367 against 0.363
  on NFCorpus. Differences this small may well be chance.
- It is also by far the slowest step: about 0.65 s instead of 0.03 s at the median.

### How the reranking model is used, and how that was chosen

At first the reranking model had the last word: it alone ordered the 20. On the test questions that
made SciFact worse (0.727 to 0.702 at commit `29f7aa8`; NFCorpus 0.363 to 0.364), probably because
it was trained on web search queries and SciFact's questions are claims (not tested). So the order
was chosen again, on practice questions only. Compared on all of them: the model alone, and votes,
in which a result scores `1/(k + place in meaning) + 1/(k + place in keyword) + n/(k + place given
by the model)`, with k 10 or 60 and the model counting n = once or twice. nDCG@10 on the practice
questions (`results/tuning.json`):

| Order of the 20 | SciFact | NFCorpus |
|---|---|---|
| hybrid | 0.7545 | 0.3395 |
| reranker alone | 0.7208 | 0.3394 |
| vote, k = 60, reranker counts once | 0.7515 | 0.3406 |
| vote, k = 60, reranker counts 2 times | 0.7485 | 0.3433 |
| **vote, k = 10, reranker counts once** | **0.7590** | **0.3475** |
| vote, k = 10, reranker counts 2 times | 0.7512 | 0.3458 |

Chosen: **k = 10, the model counting once.** First came two trials on samples of 300 practice
questions per collection (not in this repository). Both found a vote better than the model alone, k
= 10 better than k = 60 at the same weight except for one near-tie, and once already ahead of twice
at k = 10 on both collections; they disagreed on whether a vote beats hybrid on SciFact. One also
mixed the model's order with the merged list and tried weight 0.5, which at k = 10 scored slightly
above weight 1 on SciFact (0.7757 against 0.7728) and slightly below on NFCorpus (0.3458 against
0.3478) and was not taken further. Then the rule was fixed and all questions were run: k = 60 is
out, because in an earlier trial it let exact codes drop out of the first 6 the language model
reads; with k = 10 the model counts twice, unless once is better on either collection with p < 0.05
(paired randomization test). Once is better on SciFact (0.7590 against 0.7512, p = 0.001) and the
two do not differ on NFCorpus (p = 0.35).

On the practice questions the chosen order against the others:

| Chosen order against | SciFact | NFCorpus |
|---|---|---|
| the model alone | +0.038 (p < 0.001) | +0.008 (p = 0.025) |
| hybrid | +0.005 (p = 0.27) | +0.008 (p = 0.015) |

So it is clearly better than letting the model decide alone. On SciFact it cannot be told from
hybrid search without the model. The order was chosen on these questions, so they flatter it a
little; the choice used no test question, though the first test result is what prompted it. Three
practice questions are worded like test questions (SciFact 871 and 1291, NFCorpus PLAIN-3341);
without them the choice is the same.

### Exact codes

`exact_codes` makes 400 near-equal sections about spare parts. Each has a code in its title and
nowhere else (`Part XK-4400-A`, `Part XK-4401-B`, ...), so that neighbouring codes differ by one
digit and a letter. Every fourth section is asked for twice, in a sentence ("When is XK-4400-A
replaced?") and by the code alone. The table is one run (`results/exact_codes.json`): many of these
sections tie in keyword search, and which of the tied ones Qdrant returns among its 50 varies, so
counts move by a few between runs.

| Order of the 20 | Right section first (of 200) | Among the first 6 |
|---|---|---|
| hybrid | 143 | 184 |
| reranker alone | 200 | 200 |
| vote, k = 60, reranker counts once | 153 | 185 |
| vote, k = 60, reranker counts 2 times | 158 | 195 |
| **vote, k = 10, reranker counts once** | **185** | **200** |
| vote, k = 10, reranker counts 2 times | 192 | 200 |

- **The model is what tells the codes apart.** Hybrid search without it puts the right section first
  in about 140 of 200 questions and misses the first 6 in about 16. The model alone is first in all.
- **The price of the vote:** the chosen order is first in about 185, so in about 15 questions a
  look-alike comes before the right section. All 200 are still among the first 6, which the language
  model reads. Counting the model twice would put about 192 first; it scored lower on SciFact's
  practice questions.
- This confirms the reason for leaving out k = 60: with it, about 5 or 15 questions lose the right
  section from the first 6. At the same weight it also scores lower than k = 10 on both sets of
  practice questions. The counts led to the same conclusions in each of five runs.

So the model is kept for this, although it adds little on SciFact and NFCorpus, and for its score,
which the coming agent will use to recognize clear misses (not measured here). These sections are
made up and of one kind. All of this is about them and two collections of abstracts, not the
documents people upload.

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
words and settings, and the app uses FastEmbed's quantized copy of the embedding model. The published
run of that model also embeds title and text together, but when they are too long it keeps the title
and cuts the end of the text; the app cuts the title first.

## What this does not show

- English only, and only abstracts of scientific and medical papers.
- One chunk per document: it says nothing about splitting long documents, about tables, or about
  the other parts of reading a PDF.
- One user and a few thousand chunks, one search at a time: nothing about many users or large
  collections.
- Only the search, not the answers that a language model writes from it.
