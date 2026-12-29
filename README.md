# Business Domain Embedding for RAG

Fine-tune a Sentence Transformers encoder on business documents, measure retrieval across domains, and inspect individual successes and failures. Six Python commands work on local files. No database, server, external LLM, or answer generation is involved.

The default encoder is `intfloat/multilingual-e5-small`. The Vietnamese examples describe a fictional shop and fictional hotels. Both are **demonstration datasets** with 16 documents, 17 training queries, 6 validation queries and 8 test queries each. A single ranking change can move the average considerably. Use larger, independently reviewed test sets for decisions.

## Install

Use Python 3.11 or newer. Python 3.12 is a tested choice. Run these commands in the repository root on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

On Windows activate with `.venv\Scripts\activate`. For NVIDIA hardware install a CUDA-enabled PyTorch build compatible with your driver. Auto detection prefers CUDA, then Apple Silicon MPS, then CPU. Force a device with `--device cuda`, `--device mps` or `--device cpu`. Training uses FP16 with gradient scaling on CUDA by default, FP32 on MPS and CPU. CUDA BF16 requires hardware support. Evaluation and prediction use the encoder's normal inference precision. Search computes cosine scores on the selected device in document chunks and ranks results on CPU to preserve corpus order for ties.

The first use of a Hub ID needs internet access. Model downloads are cached in `models/hub/` relative to the working directory. To work offline, add `--offline` after the model has been loaded once, or specify a complete local Sentence Transformers directory with `--model`. Validation alone downloads tokenizer and configuration files, which are insufficient for inference. The tests build a tiny random BERT locally and need no pretrained weights.

## Quick start

The following run checks a dataset, records a validation baseline, inspects a query, trains for one epoch and runs retrieval with the best export.

```sh
python validate.py --data datasets/ecommerce/data.yaml
python evaluate.py --data datasets/ecommerce/data.yaml --split val
python visualize.py --data datasets/ecommerce/data.yaml --split val --query-id e18 --method umap --dimensions 3 --connect
python train.py --data datasets/ecommerce/data.yaml --epochs 1 --batch-size 8 --name demo
python evaluate.py --model runs/train/demo/weights/best --data datasets/ecommerce/data.yaml --split val
python visualize.py --model runs/train/demo/weights/best --data datasets/ecommerce/data.yaml --split val --query-id e18 --method pca
python predict.py --model runs/train/demo/weights/best --data datasets/ecommerce/data.yaml --query "Áo mặc chật có đổi được không?" --top-k 5
```

Use the actual printed run path if a name already exists. Each command supports `--help`. Choose hyperparameters on validation data and reserve the test split for the final comparison.

## Prepare your data

Copy the template, replace the examples with reviewed records and validate the result. Keep private corpora out of version control.

```sh
cp -R templates datasets/my_domain
python validate.py --data datasets/my_domain/data.yaml
```

The [bilingual preparation prompt](templates/dataset_generation_prompt.md) can be used manually with an approved assistant. Remove confidential information first. The toolkit does not generate or upload datasets.

### Download small Vietnamese datasets from Hugging Face

After installing the requirements, run these commands from the repository root with the virtual environment activated.

```sh
hf download Tamir39/vietnam-tax-qa knowledge_base/knowledge_base.csv qa/train_qa.jsonl qa/test_qa.jsonl --repo-type dataset --local-dir datasets/vietnam-tax-qa-raw
hf download MinhDS/ViHoRec data/hotels/train-00000-of-00001.csv --repo-type dataset --local-dir datasets/vihorec-raw
```

- [Vietnam Tax QA](https://huggingface.co/datasets/Tamir39/vietnam-tax-qa) has 600 source passages, 305 training questions and 54 test questions. Map each question's `passage_id` to `positives` and set aside part of the training data for validation. The downloaded files total about 430 KB.
- [ViHoRec](https://huggingface.co/datasets/MinhDS/ViHoRec) has 560 hotel records in the 28 KB CSV. Build corpus entries from the hotel names and locations, then write questions and label the matching hotel IDs. The dataset uses CC BY-NC 4.0.

Convert the downloaded files to the JSONL format below and create a `data.yaml` for each dataset before running `validate.py`.

### File format

Paths inside [data.yaml](templates/data.yaml) are relative to its directory. CLI and training config paths are relative to the current working directory.

```yaml
name: my_domain
description: Customer support
language: vi
task: qa_retrieval
corpus: corpus.jsonl
train: train.jsonl
val: val.jsonl
test: test.jsonl
```

Use UTF-8 JSONL with one object per line, no enclosing list, no blank lines. All four files must be nonempty. Use unique nonempty string IDs for documents and globally unique query IDs across the three splits. Optional fields include a string `category` and an object `metadata`.

**corpus.jsonl** contains one answer passage or complete entity per record.

```jsonl
{"id":"p1","text":"Được đổi cỡ trong 7 ngày.","category":"Đổi trả"}
{"id":"p2","text":"Được đổi cỡ tại mọi chi nhánh."}
{"id":"p3","text":"Giao hàng trong 2 ngày."}
```

**train.jsonl**, **val.jsonl** and **test.jsonl** share a schema. Include all known relevant IDs in the nonempty `positives` array. Omit `negatives` when no reliable hard negatives exist. Select similar passages that fail the actual requirement. An explicit refusal in a policy can be the correct answer to a yes/no question.

```jsonl
{"id":"q1","query":"Shop cho đổi size không?","positives":["p1","p2"],"negatives":["p3"]}
```

Keep paraphrase families in one split. Review attributes and exclusions against the full corpus. The loader rejects invalid YAML or JSONL, missing fields, wrong types, duplicate IDs, missing references, conflicting labels, and cross-split query matches after whitespace and case normalization. Duplicate texts, long documents and likely near-duplicates are warnings. Near-duplicate detection uses lexical candidates and a 0.90 sequence similarity threshold. It can miss paraphrases. Validation reports character and token length summaries, duplicate ratio across records, query counts, and histograms of positive and negative counts. Token checks include passage prefixes and special tokens. Source files are never rewritten.

## Train and resume

```sh
python train.py --config configs/colab-t4.yaml --data datasets/ecommerce/data.yaml datasets/hotel/data.yaml
python train.py --config configs/default.yaml --data datasets/ecommerce/data.yaml --epochs 10 --batch-size 16 --gradient-accumulation-steps 2 --name shop
python train.py --data datasets/hotel/data.yaml --loss triplet --epochs 3 --name rooms
python train.py --data datasets/ecommerce/data.yaml datasets/hotel/data.yaml --sampling-ratios 3 2 --loss cached_multiple_negatives_ranking --name combined
python train.py --config runs/train/shop/config.yaml --resume runs/train/shop/checkpoints/epoch1.pt --epochs 10 --name shop-resumed
```

Training validates each dataset before optimization. All model parameters are trainable. The pretrained modules, tokenizer and pooling stay in place. Each epoch cycles to the next positive per query. Ranking batches keep all known positive sets disjoint by normalized document text, merge duplicate training query judgments and pool distinct hard negatives after excluding every protected positive. Other anchors' positives are in-batch negatives. Cached ranking recomputes forward passes in microbatches of eight. A triplet uses one cycling hard negative and cosine distance with margin 0.2. Triplets without negatives and isolated ranking pairs borrow another training positive outside the query's known relevant set. If none exists, supply explicit negatives. Unknown relevance can still cause false negatives.

Multiple datasets get isolated document and query IDs. By default each query appears once per epoch. Ratios allocate the same total number of training draws by largest remainder, shuffling and cycling smaller groups as needed. Very small quotas may round to zero. Validation scores are averaged equally across datasets, each searched against its own full corpus. Checkpoint selection maximizes the requested validation metric. Test queries are checked for leakage and never scored during training.

Resume at an epoch boundary into a fresh run. Keep the original base model and data available and reuse the resolved configuration. Checkpoints contain model, optimizer, scheduler, gradient scaler, random states, history and the previous best weights when needed. `--epochs` gives the total target. Extending the original schedule recalculates the next learning rate and cannot retroactively change earlier updates. Training uses AdamW, linear warmup and linear decay. Accumulation increases examples per optimizer update without enlarging the negative pool within a forward pass.

### Configuration reference

Settings resolve in order from [defaults](configs/default.yaml), optional `--config` YAML, then CLI. Replace underscores with hyphens for CLI flags. Boolean overrides include `--no-normalize-embeddings` and `--no-offline`.

| YAML key | Default | Purpose |
| --- | --- | --- |
| model | intfloat/multilingual-e5-small | Hub ID or local directory |
| data | required | Dataset YAML path, or list for train and compare |
| epochs / batch_size | 5 / 16 | Epoch limit and maximum query batch size |
| learning_rate / weight_decay | 0.00002 / 0.01 | AdamW settings |
| warmup_ratio | 0.1 | Fraction of optimizer steps, rounded down |
| max_seq_length | 512 | Upper bound, capped by encoder limit |
| gradient_accumulation_steps | 1 | Microbatches per optimizer step |
| loss | multiple_negatives_ranking | Also cached_multiple_negatives_ranking or triplet |
| normalize_embeddings | true | Request normalization at encoding time. Cosine retrieval always uses unit vectors |
| query_prefix / passage_prefix | null / null | Use saved settings, E5 conventions or model prompts. Empty strings disable prefixes |
| precision / device | auto / auto | Training precision and compute device |
| seed | 42 | Python, NumPy, PyTorch and projection seed |
| patience | 3 | Stop after this many epochs without improvement. Zero disables stopping |
| selection_metric | ndcg@10 | Any supported retrieval metric in lowercase |
| save_every | 1 | Epoch interval for resumable checkpoints. The final epoch is always saved |
| sampling_ratios | null | Positive weights in dataset order |
| chunk_size | 4096 | Documents per similarity block |
| project / name | runs / exp | Output root and run name |
| offline | false | Resolve models and tokenizers locally |

E5 uses `query: ` and `passage: ` even for Vietnamese. An already present exact prefix is kept once. For a renamed local base model without saved prefix settings, supply `--query-prefix "query: " --passage-prefix "passage: "`. Override both for encoders with different conventions. Exports retain settings in `retrieval_config.json`.

## Evaluate

```sh
python evaluate.py --model runs/train/shop/weights/best --data datasets/ecommerce/data.yaml --split test --batch-size 32 --chunk-size 2048
```

Evaluation uses exact cosine search over all documents, with stable corpus-order ties. Encoding and similarity computation are batched separately. Only block scores and top candidates are retained. A second pass for misses determines the exact first relevant rank beyond the cutoff.

- Recall, precision, hit rate and binary nDCG are macro-averaged at K = 1, 3, 5, 10. Precision divides by K even for a smaller corpus.
- MRR@10 uses zero for misses. MAP@10 averages precision at relevant ranks with denominator `min(10, number of positives)`.
- After two warmups, single-query latency averages up to the first 100 queries with device synchronization. Throughput measures batched corpus encoding in documents per second. Both exclude model loading and search. Storage bytes count local model files excluding Markdown and cache metadata. Cached Hub snapshots can contain extra files.
- Inspect `metrics.json`, `results.csv`, `retrieval_metrics.png`, `per_query_results.jsonl` and `failed_queries.jsonl`. Failed queries have no relevant hit in the top ten.

## Visualize

```sh
python visualize.py --model intfloat/multilingual-e5-small --data datasets/hotel/data.yaml --split train --method tsne --dimensions 2 --sample-size 100 --color-by-category
python visualize.py --model runs/train/rooms/weights/best --data datasets/hotel/data.yaml --split val --query-id t18 --method umap --dimensions 3 --connect --top-k 8
```

Choose `pca`, `tsne` or `umap`. Small samples use adapted parameters or PCA with zero padding. Sampling limits queries and targets a document count, retaining labeled documents even when this exceeds the requested sample. In a selected query view, blue marks the query, green its positives, red its explicit negatives and gray other documents. Without a selected query, relevance is local to each pair. Hover shows text, ID and original cosine to the selected or nearest sampled query. Category coloring applies to overview plots.

Open `embedding_space.html`, `heatmap.html`, `distribution.html`, `margins.html` or `ranking.html` locally. Keep the bundled `plotly.min.js` alongside them. PNG and SVG versions are included. The heatmap caps display at 20 queries and 32 documents. The distributions use up to five random unlabeled negatives per query. Negative margins indicate that the strongest explicit negative outranked all known positives. Ranking uses the selected or first sampled query against the entire corpus. Reduced coordinates can distort distances and neighborhoods. All scores use original vectors.

## Retrieve

```sh
python predict.py --model runs/train/shop/weights/best --data datasets/ecommerce/data.yaml --interactive --cache
python predict.py --model runs/train/shop/weights/best --data datasets/ecommerce/data.yaml --input datasets/ecommerce/test.jsonl --top-k 3 --cache
```

Press Enter on an empty line to leave interactive mode. Batch input needs a string `query` per JSONL row and accepts an optional `id`. Results contain ranks, document IDs, text and cosine scores in the terminal and `predictions.jsonl`. The optional document cache in `runs/.cache` fingerprints model contents, ordered corpus IDs and texts, prefixes, sequence limit, normalization and encoding settings. A change creates a new cache entry. Old entries are retained.

## Reproduce a cross-domain experiment

Use a fresh output root. Each training command starts independently from the same original model. Keep the Hub snapshot fixed by caching it once and running offline. Decide on settings using validation alone before the final comparison.

```sh
python evaluate.py --model intfloat/multilingual-e5-small --data datasets/ecommerce/data.yaml --split val --project runs/study
python train.py --model intfloat/multilingual-e5-small --offline --data datasets/ecommerce/data.yaml --project runs/study --name ecommerce --seed 42
python train.py --model intfloat/multilingual-e5-small --offline --data datasets/hotel/data.yaml --project runs/study --name hotel --seed 42
python train.py --model intfloat/multilingual-e5-small --offline --data datasets/ecommerce/data.yaml datasets/hotel/data.yaml --sampling-ratios 1 1 --project runs/study --name joint --seed 42
python compare.py --offline --models intfloat/multilingual-e5-small runs/study/train/ecommerce/weights/best runs/study/train/hotel/weights/best runs/study/train/joint/weights/best --data datasets/ecommerce/data.yaml datasets/hotel/data.yaml --split test --project runs/study
```

Read `cross_domain_matrix.csv` for nDCG@10 and `results.csv` for all scores, model size, latency and throughput. Compare each specialist with the original on its own domain and on the other domain. Look for negative transfer in `changes.csv`, which includes gains, regressions and ties relative to model one. Check whether joint training reduces those regressions at an acceptable cost. The joint run sees more examples per epoch. Report optimizer steps and training time when interpreting differences.

Every model uses the same queries, document order, sampling seed and relevance labels per domain. The comparison exports CSV and JSON tables, heatmaps, grouped bars, paired rankings, similarity distributions and embedding panels. Equal-width checkpoints use one jointly fitted PCA per dataset. Only interpret movement for models sharing a coordinate system. Unrelated models of equal width may have incompatible bases. Different widths get independent views with no coordinate comparison. Never infer improvements from separation in a projection alone.

## Run layout and standalone use

```text
configs/       training defaults
datasets/      fictional ecommerce and hotel examples
templates/     reusable records and bilingual preparation prompt
src/           dataset, model, training, evaluation, search and plotting modules
tests/         offline unit and workflow tests
runs/
  train/exp/
    weights/best/       validation-selected Sentence Transformers export
    weights/last/       latest export
    checkpoints/        resumable epoch*.pt files
    plots/              loss, learning rate, recall, MRR, nDCG and history
    config.yaml         resolved settings, versions, fingerprints and device
    validation.json     dataset checks and statistics
    results.csv         epoch history
    metrics.json        best and last metrics
    train.log           epoch summaries
  evaluate/exp/
  visualize/exp/
  compare/exp/
  predict/exp/
```

Runs increment to `exp2`, `exp3` and so on. Copy the entire `best` directory to use the encoder without this repository. For an E5 export with default prefixes, only Sentence Transformers is needed.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("runs/train/demo/weights/best", local_files_only=True)
queries = model.encode(["query: Áo quá nhỏ thì sao?"], normalize_embeddings=True)
docs = model.encode(["passage: Khách được đổi cỡ trong 7 ngày."], normalize_embeddings=True)
print(queries @ docs.T)
```

## Troubleshooting and limits

- If memory is tight, reduce batch size or sequence length. Cached ranking reduces activation memory. Accumulation can help preserve the update size. Full fine-tuning still needs optimizer state and several times the model size in disk space per checkpoint.
- If an accelerator operation fails, retry with `--device cpu --precision fp32` for training. Fixed seeds help repeatability but hardware, library versions and floating-point kernels can change results.
- Transformers 4.57.6 can emit a Mistral regex warning for a locally exported multilingual E5 model. The example E5 tokenizer uses Metaspace. Verify token IDs against the source before changing tokenizer rules.
- UMAP can take longer on its first run while Numba compiles. Install a Vietnamese-capable font such as DejaVu Sans if glyphs are missing.
- Exact search holds the encoded corpus in RAM. Similarity chunking limits temporary scores. Validation heuristics and detailed per-query reports can be expensive on large collections.
- Use standard text encoders supported by Sentence Transformers. Custom remote code, multimodal models, distributed training, and approximate vector indexes are outside the scope of these scripts.
- Review local exports before sharing. Reports, logs and configuration files can include business text, queries and paths.

## License

The toolkit and included examples are available under the [MIT License](LICENSE). Pretrained weights remain subject to their respective licenses.
