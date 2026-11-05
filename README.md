# ILLA: Indian Legal Litigation Agent

**A hybrid QLoRA and LLM framework for Indian law.**
Paper: *Indian Legal Litigation Intelligence: A Hybrid QLoRA and LLM Framework for Indian Law*, published at the
**5th IEEE International Conference on Distributed Computing and Electrical Circuits and Electronics (ICDCECE 2026)**.

ILLA reads a case file (typed or scanned), works out which area of Indian law it belongs to, and answers questions
about it with a 7B model that has been fine-tuned separately for **12 legal domains**. Every statutory citation in an
answer is checked against the source text before it reaches the user.

![Accuracy on BhashaBench-Legal](docs/benchmark.png)

**Headline result:** a 4-bit **Qwen2.5-7B** with domain QLoRA adapters scores **68.6 %** on BhashaBench-Legal,
ahead of **LawMA-70B (60.0 %)**, a model about ten times larger, under identical evaluation conditions.

`Python` · `PyTorch` · `Transformers` · `PEFT / QLoRA` · `TRL` · `bitsandbytes` · `Legal-BERT` · `PEGASUS` ·
`FastAPI` · `Gradio` · `MongoDB` · `PostgreSQL` · `Redis` · `MinIO` · `Docker`

---

## Why one base model with twelve adapters

Indian legal work spans very different bodies of law: a murder trial under BNS 103, a cheque-bounce complaint, a
GST dispute and a custody petition share almost no vocabulary or precedent. The options were:

| Approach | Problem |
|---|---|
| Train a legal LLM from scratch | Weeks of compute and a large budget, with no guarantee of depth in each domain |
| Serve one very large model (e.g. a 70B legal model) | Heavy, slow and expensive per query; hard to specialise |
| **One mid-size base model + a small adapter per domain** | Each adapter trains in minutes, all twelve stay loaded, switching is near-instant |

ILLA takes the third route. **Qwen2.5-7B-Instruct** is loaded once in 4-bit NF4 (about 12 GB of VRAM). Twelve LoRA
adapters (rank 32, about 84 MB each, about 860 MB together) are kept in memory, and PEFT's `set_adapter` switches
between them in under a millisecond.

**The 12 domains:** civil (general) · constitutional · criminal, violent · criminal, property ·
kidnapping & trafficking · sexual offences · family & matrimonial · land & property · corporate & commercial ·
labour & employment · tax & fiscal · cyber & digital.

---

## Pipeline

```mermaid
flowchart LR
    A["Case file<br/>PDF, scan or image"] --> B["OCR / text extraction<br/>pypdf or GLM-OCR at 200 DPI"]
    B --> C["Two-stage summary<br/>Legal-BERT extractive + PEGASUS abstractive"]
    C --> D["PageIndex<br/>tree of contents for retrieval"]
    Q["User question"] --> R["Domain router<br/>12 domains, threshold 0.40"]
    D --> E
    R --> E["LoRA engine<br/>Qwen2.5-7B 4-bit + domain adapter(s)"]
    E --> F["Citation validator<br/>BNS / BNSS / BSA / IPC / CrPC / Articles"]
    F --> G["Answer<br/>unverifiable citations tagged UNVERIFIED"]
```

1. **Ingestion.** Typed PDFs go through `pypdf`. Scanned pages are rendered at 200 DPI with PyMuPDF and read by the
   GLM-OCR vision-language model (150 DPI loses the small print in citations; 300 DPI only adds time).
2. **Summarisation.** Court orders often run 40 to 80 pages. Legal-BERT scores every sentence by cosine similarity to
   the document centroid and keeps the most central ones (exact legal wording survives); PEGASUS then condenses
   them into a readable narrative. A hosted LLM is used as a fallback only when local models are unavailable.
3. **PageIndex.** The document is stored as a tree of sections in MongoDB, so the model can fetch the exact
   paragraph it needs by node ID instead of re-reading the whole file. It follows the tree-organised retrieval
   idea of RAPTOR (ICLR 2024).
4. **Domain routing.** The question is classified over the 12 domains. Every domain with probability ≥ 0.40 is
   activated, so a cyber-fraud case can use both `cyber_digital` and `corporate_commercial`; `civil_general` is
   the fallback. Results are cached in Redis by query hash.
5. **LoRA engine.** A singleton that holds the quantised base model and all adapters and generates the domain
   analysis (temperature 0.3 for research answers).
6. **Citation validator.** Regex extraction of BNS, BNSS, BSA, IPC and CrPC sections and Constitutional Articles;
   each one is matched against the retrieved source text, and anything not found is tagged `[UNVERIFIED]`. It errs
   on the side of tagging: telling a lawyer a real section is unverified is cheaper than letting a made-up one
   through.

---

## Training

**Data.** Judgments scraped from Indian Kanoon and the text of the new criminal codes (BNS, BNSS, BSA), turned into
instruction-style Q&A pairs and split by domain: **16,785 samples** in total for the paper, from 465
(sexual offences) to 3,771 (corporate & commercial). The final configuration adds about **4,966 multiple-choice
questions** from 38 past law exams (CLAT UG / PG, DJS / DHJS).

**QLoRA setup** (`training/configs/base.yaml`): rank 32, alpha 64, dropout 0.05 on `q/k/v/o_proj`; 4-bit NF4 with
double quantisation and bf16 compute; paged AdamW 8-bit, cosine schedule, lr 2e-4, 3 epochs, effective batch 16,
gradient checkpointing; trained with TRL's `SFTTrainer`.

![Accuracy by training configuration](docs/configs.png)

| Config | What changed | BhashaBench-Legal |
|---|---|---|
| A | Base model, no adapter | 65.0 % |
| B | Adapters trained on domain Q&A | 67.0 % |
| C | + Constitution Q&A | 67.9 % |
| **D** | **+ CLAT MCQ, lr 1e-4, 2 epochs** | **68.6 %** |

Two lessons from getting there:

- **Format mismatch is invisible.** Adapters trained only on open-ended answers forgot how to reply with a single
  letter, so on a multiple-choice benchmark they did *worse* than the base model. Mixing MCQ samples into training
  (Config D) fixed it.
- **Check that the domain split is real.** A first keyword classifier put 84 % of the exam questions into
  `civil_general` (phrases like "Article 368" or "judicial review" never matched *constitutional*). The
  contaminated run scored below the base model; widening the domain lexicons and re-splitting gave the 68.6 %.

## Evaluation

BhashaBench-Legal (BharatGen, on Hugging Face) is a four-option multiple-choice
benchmark of Indian legal knowledge. The adapter for each question's labelled domain is activated directly, answers
are generated in batches of 16 with `max_new_tokens=4`, and the first `A`–`D` letter is taken as the answer. All
models in the comparison were run in 4-bit NF4 with the same prompt template on one NVIDIA A40 (peak memory about
32 of 48 GB).

The 68.6 % comes **only from the locally fine-tuned model**: no hosted-LLM call, router, citation validator or
multi-adapter composition is involved in the benchmark loop.

---

## Repository layout

```
api/                 FastAPI service: create a case, upload documents, ask questions
core/
  ingestion/         PDF loading, GLM-OCR, Legal-BERT + PEGASUS summariser, document classifier
  indexing/          PageIndex builder and queries, statute database precompute
  routing/           domain router and adapter selection (threshold 0.40)
  reasoning/         LoRA engine, case research, context merging
  validation/        citation validator
db/                  MongoDB, PostgreSQL, Redis and MinIO clients
training/
  configs/           base.yaml + one YAML per domain (keywords, BNS / IPC sections, system prompt)
  data_prep/         Indian Kanoon and BNS scrapers, domain splitter, Q&A formatter
  train_adapter.py   local QLoRA training;  colab_train.py  same on Colab
data/                raw judgments, per-domain train / eval JSONL, benchmark sample
tests/               unit tests (pytest) and the benchmark runner
ui/app.py            Gradio chat front end
docker/              API image and docker-compose (API, Mongo, Redis, Postgres, MinIO, Gradio)
```

## Running it

```bash
git clone https://github.com/codedchaitanya/Legal-AI-agent.git
cd Legal-AI-agent
cp .env.example .env            # add your API keys and passwords

# local environment (uv, Python 3.12)
make venv && make install-dev
make test                       # unit tests

# full stack: API on :8000, Gradio UI, MongoDB, Redis, PostgreSQL, MinIO
docker compose -f docker/docker-compose.yml up --build
```

Train one domain adapter (a CUDA GPU is needed; on Colab use `training/colab_train.py --domain <name>`):

```bash
python training/train_adapter.py --config training/configs/criminal_violent.yaml
```

Run the benchmark script on the bundled sample:

```bash
python tests/eval/run_inlegalbench.py --dataset data/eval/inlegalbench_sample.json
```

API in short: `POST /cases` → `POST /cases/{id}/documents` → `POST /cases/{id}/query` (header `x-api-key`).

## Paper and code: what to know

- In this repository the domain router calls **Claude Haiku**; the paper describes an open-source
  **InLegalBERT** classification head as the reference router. The benchmark score does not depend on either,
  because benchmark questions carry their domain label.
- With several domains active, the code uses PEFT's standard additive composition; the paper's
  probability-weighted composition is the planned next step.
- The paper's final stage, which turns the validated analysis into prosecution and defence arguments with an
  external LLM, is not part of this repository.

## Roadmap

- Fine-tune the InLegalBERT router and remove the hosted-LLM dependency from routing.
- Weighted multi-adapter composition, and a benchmark for questions that span two domains.
- Per-domain scores for all 12 adapters, and precision / recall for the citation validator on a held-out set.
- A BNS ↔ IPC knowledge graph, so the validator can map a new BNS section to the IPC section it replaced.
- Hindi and other Indian languages.

---

**Chaitanya Roy** · [GitHub](https://github.com/codedchaitanya) ·
[LinkedIn](https://www.linkedin.com/in/chaitanya-roy-a8b756257/)
