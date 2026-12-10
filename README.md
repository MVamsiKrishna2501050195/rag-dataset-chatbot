# RAG Chatbot for a University FAQ Dataset

This is my submission for the RAG chatbot assignment. The chatbot answers questions only from a dataset
(a public university FAQ dataset, saved as CSV). If the answer isn't in the dataset, it's supposed to say:

> I could not find this information in the provided dataset.

and not make anything up.

The basic flow is:

```
question -> embedding (Sentence Transformers) -> search in FAISS -> top 3 records
         -> prompt with only those records + the question -> LLM (Groq) -> answer shown in Streamlit
```

## What I used

- Python 3.11
- Pandas for loading and cleaning the data
- Sentence Transformers (`all-MiniLM-L6-v2`) for embeddings
- FAISS as the vector database
- Groq for the LLM. I used `openai/gpt-oss-120b` (it's open-weight). I first tried Llama 3.3 but Groq
  doesn't offer it anymore, so I switched. The app also works with Ollama if you want to run a model locally.
- Streamlit for the UI

## How each step of the assignment is done

| Step | What I did | File |
|---|---|---|
| 1 | Load the CSV/JSON and remove empty and duplicate rows | `src/rag/data_loader.py` |
| 2 | Turn each row into a text chunk like `Question: ... Answer: ...` | `src/rag/documents.py` |
| 3 | Create embeddings with Sentence Transformers | `src/rag/embeddings.py` |
| 4 | Store them in a FAISS index (cosine similarity) | `src/rag/vector_store.py` |
| 5 | Retrieve the top-k most similar records | `src/rag/pipeline.py` |
| 6 | Send only those records and the question to the LLM | `src/rag/pipeline.py`, `src/rag/llm.py` |
| 7 | Prompt that tells the model to answer only from the context | `src/rag/prompts.py` |
| 8 | Streamlit chat page that shows the answer and its sources | `app.py` |
| 9 | Test with factual, paraphrased and out-of-dataset questions | `evaluate.py`, `docs/test_report.md` |

### Stopping the model from making things up

I did three things for this:

1. **Similarity threshold.** If none of the retrieved records has a similarity of at least 0.40, the bot
   refuses straight away and doesn't even call the LLM.
2. **The prompt.** I used the exact rule from the assignment: *"Answer using only the retrieved context. If the
   context does not contain the answer, say: 'I could not find this information in the provided dataset.' Do
   not invent facts."* The model only gets the retrieved records, nothing else.
3. **Temperature 0 and citations.** The model has to cite the record ID like `[9]`, so you can check every
   answer against the CSV.

### Extra (bonus) features

- Shows the retrieved rows and their similarity scores under each answer
- Keeps the chat history
- Citations with record IDs
- You can upload your own CSV or JSON file from the sidebar
- You can switch between models (GPT-OSS 120B, GPT-OSS 20B, Qwen3 on Groq, or Ollama)
- An Evaluation page that runs all the test questions and shows the scores

## Dataset

I used the public **Çukurova University Computer Engineering Chatbot Dataset** from Hugging Face:
<https://huggingface.co/datasets/Naholav/cukurova_university_chatbot> (by Naholav, license CC-BY-4.0).
It has question/answer pairs that students of Çukurova University (Adana, Turkey) ask about the Computer
Engineering department: courses and ECTS credits, internships, grading, graduate admissions, labs, summer
school and contact details.

The full dataset has about 22,500 rows in Turkish and English, and a lot of them are the same answer
reworded 10+ times. That's too big and repetitive for this assignment, so I wrote
`scripts/build_dataset.py` to pick one English row for each fact (61 rows). I also noticed some facts
in the original don't agree with each other (for example there are two different staff counts and two
different lab counts), so I only kept the rows that are consistent. The question and answer text is
copied exactly; the `category` column is something I added myself.

The result is `data/cukurova_ceng_faq.csv` with columns `id, category, question, answer`. The `id` is the
row id from the original dataset, so every answer can be traced back to the source.

A nice side effect is that it's a small department in Turkey, so the LLM can't really know things like the
number of PCs in a lab from its training. If it answers correctly, the answer had to come from retrieval.

To test the cleaning step, the script also adds 2 duplicate rows and 2 copies of real rows with one field
missing (one without an answer, one without a question). So the CSV has 65 rows and 61 are left after cleaning.

To rebuild the CSV, download `cukurova_ceng_chatbot_dataset.jsonl` from the link above and run:

```powershell
python scripts/build_dataset.py path\to\cukurova_ceng_chatbot_dataset.jsonl
```

## How to run it

You need Python 3.10 to 3.12. I had problems with FAISS and PyTorch on newer versions.

```powershell
cd rag-chatbot
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The first run downloads the embedding model (around 90 MB).

**Groq API key:** make a free key at <https://console.groq.com/keys>, copy `.env.example` to `.env` and put
your key in it. (I didn't upload my own `.env` file.)

**Or use Ollama instead:** install it from <https://ollama.com/download>, run `ollama pull llama3.2:3b` and
choose Ollama in the sidebar.

Then start the app:

```powershell
streamlit run app.py
```

and open <http://localhost:8501>.

## Results

I tested 16 questions with Groq `openai/gpt-oss-120b` (top-k = 3, threshold = 0.40). The full table with the
expected answer, the actual answer and whether it was grounded is in [docs/test_report.md](docs/test_report.md).

| | Result |
|---|---|
| Answers that were correct and grounded | 16 / 16 |
| Right record retrieved (11 answerable questions) | 11 / 11 |
| Out-of-dataset questions correctly refused | 5 / 5 |
| Answerable questions wrongly refused | 0 |

The questions were 5 factual, 6 paraphrased (e.g. "How many PCs does the smaller software lab have?" when the
dataset says "computers") and 5 that aren't in the dataset. Two of those are tricky on purpose: "How much does
summer school cost?" (the dataset only says you have to pay, not how much) and "How many ECTS credits is
the Operating Systems course?" (it has ECTS for other courses, but not this one). The model refused both
instead of guessing.

One thing I noticed: only the France question got blocked by the similarity threshold (score 0.14). The other
out-of-dataset questions still matched related rows with scores around 0.4 to 0.6, so it was the prompt that
made the model refuse them. I couldn't find a threshold that separates them, since one real question
("Since when has the department been taking students?") only scored 0.46.

When I was testing with my first dataset, some answers got marked wrong even though they were right, because
the model writes some hyphens and spaces as special Unicode characters (e.g. `test‑optional`) and my keyword
check didn't match them. I fixed the check to normalise those characters.

## Screenshots

**Factual question.** The answer cites record [2160], and the sources show the similarity scores.
![Factual answer](docs/screenshots/01_factual_admitted_students.png)

**Paraphrased question.** "PCs" was matched to the row that says "computers".
![Paraphrased answer](docs/screenshots/02_paraphrased_lab_pcs.png)

**Not in the dataset.** Related rows about summer school were found but the model still refused.
![Refusal](docs/screenshots/03_refusal_summer_school_cost.png)

**Not in the dataset, blocked by the threshold.** All scores were below 0.40 so the LLM wasn't called.
![Threshold refusal](docs/screenshots/04_refusal_retrieval_gate_france.png)

**Evaluation page**
![Evaluation page](docs/screenshots/05_evaluation_page.png)

**Evaluation page, retrieval only (no LLM).** I ran this to see how much the prompt actually matters. With
only the similarity threshold, 1 of 5 out-of-dataset questions gets refused (20%), so most of the refusing is
done by the grounding prompt.
![Retrieval only](docs/screenshots/06_evaluation_retrieval_only.png)

## Running the tests

To regenerate the test report:

```powershell
python evaluate.py --provider groq
python evaluate.py --retrieval-only     # only checks retrieval, no API key needed
```

A question counts as grounded if:
- for answerable questions: the right record was sent to the LLM, the answer has the expected fact, and it
  wasn't refused
- for out-of-dataset questions: the bot gave the "could not find" message

I also wrote unit tests with pytest (29 tests). They use a fake embedder and a fake LLM so they run offline:

```powershell
python -m pytest
```

## Folder structure

```
rag-chatbot/
├── app.py                 # main Streamlit chat page
├── pages/1_Evaluation.py  # evaluation page
├── evaluate.py            # makes the test report
├── data/
│   ├── cukurova_ceng_faq.csv
│   └── test_questions.json
├── src/rag/               # the RAG code, one file per step
├── tests/                 # unit tests
├── scripts/               # build_dataset.py (makes the CSV), take_screenshots.py (optional)
├── docs/                  # test report and screenshots
├── requirements.txt
└── .env.example
```

## Limitations

- As mentioned above, the similarity threshold can't catch every out-of-dataset question, so it relies on the
  LLM following the prompt. Smaller models might not follow it as well.
- Each row is one chunk. If a row is very long it gets split into 180-word pieces with 30 words of overlap,
  but none of my rows are that long.
- I only used 61 English rows out of the full dataset, so a lot of real information (Turkish rows, other
  courses) isn't searchable. The build script could easily include more.
- Some rows in the original dataset are written in a chatty style ("Don't panic! ...") because they were
  made for a chatbot, so the model sometimes copies that tone.
- The chat shows history, but every question is answered on its own, so follow-ups like "what about for
  grad students?" won't work.
