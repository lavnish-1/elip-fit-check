# Fit check: explainable job-fit labels

A small working prototype of the fix I proposed in my [Elip product review](https://docs.google.com/document/d/158t2KAVfd-hOU49u6uqgg6UQoNb689OcAW7ttIWitqM/edit?usp=sharing).

**The problem:** in my Picks, jobs were labelled "Strong fit" even when the job was closed, or when I didn't meet a minimum requirement (for example, a role needing a finished Master's *or* a Bachelor's plus 2 years, while I'm still doing my M.Tech).

**The idea:** let the LLM only *read* the job posting, and let plain code decide the fit. Every label then comes with a checklist and a reason, gives the same answer every time, and can be tested.

![Fit check screenshot](docs_screenshot.png)

---

## How it works

```
job posting ──► 1. Extract (LLM) ──► structured requirements ──► 2. Compare (rules) ──► 3. Label
                   │ schema-validated                              degree / experience /     Strong fit
                   │ every item quotes its sentence                skills (embeddings)       Good fit
                   │ invented quotes are dropped                                             Stretch
                   │ cached: once per posting                                                Unclear
                                                         4. Liveness: is the job still open?
                                                         5. Evaluation: hand-labelled cases
```

1. **Extract** (`fitcheck/extraction.py`): the LLM turns the posting into a list of requirements: type, value, hard minimum or preferred, either/or group, degree level, whether students qualify, minimum years, and the exact sentence it came from.
2. **Compare** (`fitcheck/rules.py`, `fitcheck/skills.py`): plain rules check each requirement against the profile → Met / Not met / Not met yet / Unclear, each with a reason.
3. **Label** (`fitcheck/rules.py`): misses a minimum → **Stretch**; a minimum can't be judged (e.g. work authorization) → **Unclear**; meets all minimums and ≥ 60% of preferred skills → **Strong fit**; otherwise → **Good fit**.
4. **Liveness** (`fitcheck/liveness.py`): checks if the job is still open through Greenhouse and Lever's public APIs, or the page itself.
5. **Evaluation** (`eval/`): 30 hand-labelled (posting, profile) cases measure how often the label is right.

### Either/or requirements (the KLA case)

"Master's degree and 0 years, or Bachelor's degree and 2 years" is extracted as two groups:

| group | requirement |
|---|---|
| A | Master's degree + 0 years |
| B | Bachelor's degree + 2 years |

The candidate must meet **every** requirement in **at least one** group. An M.Tech in progress shows **Not met yet** for group A, and 0 full-time years fail group B, so the label is **Stretch**, with both reasons shown.

---

## Design decisions (and why)

| Decision | Why | Alternative I rejected |
|---|---|---|
| LLM extracts, code decides | Rules give the same answer every time, explain themselves ("needs 2 years, has 0") and can be unit tested | Asking the LLM "is this a strong fit?": not repeatable, no clear reason, can't be tested |
| Pydantic schema for the LLM output | Broken or incomplete answers are rejected before they reach the rules; one retry with the error shown to the model | Parsing free text with regex: brittle |
| `source_text` + grounding check | Each requirement must quote the posting. If the quote isn't in the posting, the model invented it, so it is dropped and shown to the user | Trusting the model's output as-is |
| Cache extraction by posting text | A posting is read once, however many profiles are checked against it: cost grows with jobs, not jobs × users | Calling the LLM for every profile |
| Temperature 0 | Same posting → same requirements | Default temperature: answers vary between runs |
| Rules for degree and experience | Simple, exact comparisons. "In progress" is a separate status, and internships count only when the posting says so | Embeddings for everything: can't do "2 years ≥ 1 year" |
| Embeddings for skills (lexical fallback) | Matches by meaning ("PyTorch" ↔ "deep learning frameworks"); the fallback needs no download and is fully predictable for tests | Exact string match: misses synonyms |
| "Unclear" instead of guessing | Work authorization or unclear skills can't be judged from a profile; saying so is more honest than a confident wrong label | Treating unknown as met or not met |
| Ollama or any OpenAI-compatible API | Ollama is free and local (I used it in two earlier projects); an API (e.g. Groq) is faster and more accurate. One setting switches | Locking into one provider |
| FastAPI + one HTML page | Same stack as a product backend; the page is a thin client over `POST /api/check` | Streamlit: quick, but not how a product API is built |
| SSRF guard in liveness | The app fetches user-supplied URLs, so it refuses non-http(s) and private/local addresses | Fetching any URL |

---

## Run it (Windows)

```powershell
cd fitcheck
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Option A: local model with Ollama (free)**

```powershell
ollama pull qwen2.5:7b          # ~4.7 GB, fits a 6 GB GPU
$env:LLM_PROVIDER = "ollama"
uvicorn app:app --reload
```

**Option B: hosted API (faster; e.g. Groq free tier, OpenAI, Gemini's OpenAI endpoint)**

```powershell
$env:LLM_PROVIDER = "api"
$env:LLM_BASE_URL = "https://api.groq.com/openai/v1"
$env:LLM_MODEL    = "llama-3.3-70b-versatile"
$env:LLM_API_KEY  = "your-key"
uvicorn app:app --reload
```

Open http://127.0.0.1:8000, paste a job description, edit the profile JSON if needed, and click **Check fit**.

**Better skill matching (optional):** `pip install sentence-transformers` turns on embedding-based matching (model `all-MiniLM-L6-v2`). Without it, the lexical fallback is used. `GET /api/health` shows which one is active.

API docs: http://127.0.0.1:8000/docs

---

## Tests and evaluation

```powershell
pytest -q                          # 18 unit tests, no LLM or network needed
python eval/run_eval.py --gold     # rules only, using hand-written requirements
python eval/run_eval.py            # full pipeline: the LLM extracts requirements itself
```

The evaluation set has 10 job postings written to cover the hard cases (either/or degrees, internships that count, students allowed, PhD only, work authorization) and 3 profiles (me, an experienced backend developer and a fresh Master's graduate) = 30 cases. I wrote the expected labels **before** running the code, from my own judgement, not from the code's output.

| Run | Label accuracy | Wrong "Strong fit" | Extraction |
|---|---|---|---|
| Rules only (`--gold`, lexical matching) | 29/30 (97%) | 0 of 3 | n/a |
| Full pipeline, Groq `openai/gpt-oss-120b` | 29/30 (97%) | 0 of 3 | 51/56 gold requirements found (91%), 0 invented, internships flag 10/10 |

**The one disagreement:** for the AI startup intern posting, I would call myself a Strong fit, but the rules say Good fit: I have 2 of the 4 preferred skills (SQL, RAG); "Embeddings" and "Docker" aren't on my profile, although my RAG project used embeddings. The profile doesn't say it, and lexical matching can't infer it. Embedding-based matching or a richer profile would fix this. I left the label as I judged it rather than changing it to match the code.

**Caveat:** the rules-only score is an upper bound. I wrote both the gold requirements and the labels, so the real test is the full pipeline on real postings.

---

## Limitations and next steps

- **Extraction errors:** a small local model will sometimes miss or mislabel a requirement. The evaluation measures how often; next step is more real postings and comparing models.
- **Degree field** (e.g. "Computer Science or related") is not checked yet, only the level.
- **Thresholds** (skill similarity 0.80 / 0.60, Strong fit at 60% of preferred skills) are starting points; they should be tuned on labelled data.
- **Liveness:** LinkedIn can't be checked automatically; DNS rebinding and redirects to private addresses are not yet blocked.
- **Not connected to Elip:** this runs on its own. In Elip, extraction would run when a job is ingested, and the checklist would appear on the job card.

---

## Project structure

```
app.py                  FastAPI app: GET /, POST /api/check, GET /api/health
fitcheck/
  schemas.py            Pydantic models (requirements, profile, checks, result)
  extraction.py         Step 1: LLM extraction, validation, retry, grounding, cache
  rules.py              Steps 2–3: degree / experience / skill / location checks and the label
  skills.py             Skill matching: embeddings with a lexical fallback
  liveness.py           Step 4: is the job still open? (Greenhouse, Lever, page check, SSRF guard)
static/index.html       The web page
profiles/lavnish.json   My profile (from my resume)
eval/                   Postings, gold requirements, profiles, labels, run_eval.py
tests/                  Unit tests (fake LLM, no network)
```

Built by Lavnish Kumar Singh, December 2026.
