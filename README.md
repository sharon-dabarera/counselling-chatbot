# Ontology-Enhanced RAG Counselling Chatbot

**A locally hosted AI chatbot that helps undergraduate students find study, exam, adjustment and wellbeing support — with sourced answers, ontology-guided referrals, and safety signposting.**

[▶ Demo video](https://drive.google.com/file/d/1WcWyq1ip-XLwtsd4Bl94yxIGupYbLv1C/view?usp=drivesdk) · Built with Python, Ollama (`llama3.2:3b` + `nomic-embed-text`), RDFLib/OWL-Turtle ontology, Streamlit

## Results (real local evaluation, 14 test queries)

| Metric | Result |
|---|---|
| Concern classification match | **14/14** |
| Response state match (answered / abstain / safety / clarify) | **14/14** |
| Retrieval Precision@3 — ontology-enhanced RAG | **1.00** |
| Retrieval Precision@3 — plain RAG baseline | 0.92 |

Knowledge base: 11 sourced guidance documents → 22 chunks (140 words, 30 overlap), 768-dim embeddings. Ontology: 9 classes, 7 student concerns, 350 RDF triples.

## What it does

- Classifies the student's concern using a formal ontology, then traverses `recommendsResource` / `requiresReferral` to choose support and referral services.
- Uses ontology terms to expand the query and filter retrieval categories before vector search.
- Answers only from retrieved evidence, shows sources with similarity scores, and abstains when evidence is weak instead of inventing fees, contacts or policies.
- Runs a pre-model safety layer: crisis disclosures get fixed signposting to Sri Lanka's National Mental Health Helpline **1926**; the language model is not called.
- Shows a visible evidence panel (classification, ontology path, retrieved chunks) so every answer can be inspected.

## Limitations

English only; keyword-based classification can miss paraphrases; small local model; preliminary information and signposting only — not a counsellor, no diagnosis or therapy.

---

CS32082 Natural Language Processing — Individual CW-01, General Sir John Kotelawala Defence University.

A locally hosted student-support chatbot. A rule-based safety layer runs
first, an RDF/OWL ontology (Turtle, loaded with RDFLib) classifies the
student's concern and selects a recommended resource, referral service,
knowledge-base categories and query-expansion terms, a RAG pipeline retrieves
grounded guidance with source citations, and a local Ollama model generates
the answer. If retrieval evidence is weak, the bot abstains instead of
inventing information.

This is preliminary information and signposting only. It is not a counsellor,
does not diagnose or provide therapy, supports English only, and must not be
given identifiable personal or medical details.

## Architecture

```
Student query
  -> Safety rules (fixed signposting response for risk disclosures)
  -> Ontology classification (keywords in counselling_ontology.ttl)
       -> recommendsResource / requiresReferral traversal
       -> query expansion terms + KB category filter
  -> Embeddings (Ollama nomic-embed-text) + cosine vector index (top-3)
  -> Abstention check on the original question's evidence score
  -> Ollama generation (llama3.2:3b) grounded in chunks + ontology facts
  -> Answer with sources + visible evidence/debug panel
```

## Windows setup (exact steps)

1. Install Python 3.11 or 3.12 from https://www.python.org/downloads/
   (tick "Add python.exe to PATH").
2. Install Ollama for Windows from https://ollama.com/download and start it.
3. Open PowerShell and pull the models (about 2.3 GB total):

   ```powershell
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ollama list
   ```

4. Unzip/copy this project folder, then in PowerShell inside the folder:

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

   If PowerShell blocks activation, run once:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.

5. Verify Ollama integration (screenshot this + `ollama list` for evidence E2):

   ```powershell
   python scripts\check_ollama.py
   ```

6. Build the vector index (evidence E3):

   ```powershell
   python scripts\build_index.py
   ```

7. Run the chatbot (evidence E1, E4, E6, E7 from the evidence panel):

   ```powershell
   streamlit run app.py
   ```

   It opens at http://localhost:8501

8. Ontology competency questions (evidence E5/E6 support):

   ```powershell
   python scripts\competency_questions.py
   ```

9. Evaluation with real Ollama models (evidence E8; writes
   `evaluation\results.csv` and `evaluation\results.md`):

   ```powershell
   python evaluation\run_evaluation.py
   ```

10. Unit tests (offline, no Ollama needed):

    ```powershell
    python -m unittest discover -s tests -v
    ```

### If answers abstain too often (or not enough)

Embedding similarity scores vary by model. After step 9, look at the
`top_score` column in `evaluation\results.csv`. Answerable queries should
score above `SIMILARITY_THRESHOLD` in `config.py` (default 0.45) and the
unanswerable query T13 below `UNCLASSIFIED_SIMILARITY_THRESHOLD` (default
0.55). If not, adjust those two values in `config.py`, re-run step 9, and
report the values you actually used.

### Changing models

Edit `config.py` only (or set environment variables
`CHATBOT_GENERATION_MODEL` / `CHATBOT_EMBEDDING_MODEL`). A 3B-class model is
the default because the target laptop has 16 GB RAM and a 4 GB GPU.

## Project structure

- `app.py` — Streamlit chat UI with evidence/debug panel
- `config.py` — models, chunking, thresholds (single place to change)
- `chatbot/safety.py` — pre-model safety rules and fixed signposting response
- `chatbot/ontology.py` — RDFLib loading, classification, traversal, SPARQL
- `chatbot/rag.py` — KB loading, chunking (140 words, 30 overlap), vector index
- `chatbot/embeddings.py` — Ollama embeddings; TF-IDF offline test embedder
- `chatbot/ollama_client.py` — Ollama HTTP client with plain-language errors
- `chatbot/pipeline.py` — safety -> ontology -> retrieval -> abstain/generate
- `knowledge_base/` — 11 sourced guidance documents (see its README)
- `ontology/counselling_ontology.ttl` — formal ontology (classes, properties,
  instances, keywords, expansion terms, categories, resources, referrals)
- `evaluation/` — 14 test queries, runner, results (CSV + Markdown)
- `tests/` — offline unit tests
- `scripts/` — Ollama check, index build, competency questions
- `REPORT_OUTLINE.md` — report structure mapped to the brief and E1–E8
- `AI_DECLARATION.md` — draft AI-assistance declaration to adapt

## Offline testing note (honesty)

`python evaluation\run_evaluation.py --offline` uses a TF-IDF embedder and a
labelled stub instead of Ollama generation, so classification, retrieval,
abstention and safety can be tested without a GPU/Ollama. Offline results are
labelled as such in the output files and must not be presented as Ollama
evidence. Final report numbers and screenshots must come from the real Ollama
run on the student's PC.

## Sources and acknowledgement

Knowledge-base documents summarise the reputable sources named in each file
header (KDU, NHS, WHO, National Institute of Mental Health Sri Lanka, and
university student-support pages). Libraries: Streamlit, RDFLib, NumPy.
Models: Llama 3.2 3B and Nomic Embed Text via Ollama. See
`AI_DECLARATION.md` for the AI-assistance declaration.
