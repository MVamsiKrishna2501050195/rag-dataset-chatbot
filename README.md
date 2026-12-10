# RAG Chatbot for a College FAQ Dataset

This is my submission for the RAG chatbot assignment. The chatbot answers questions only from a dataset
(a college FAQ in CSV format). If the answer isn't in the dataset, it's supposed to say:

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

`data/college_faq.csv` has 54 rows of FAQs for a college called **Northbridge Institute of Technology**.
Columns are `id, category, question, answer`, covering admissions, tuition, financial aid, housing, academics,
campus life, policies and graduate programs.

I made this college up on purpose. If I had used a real, well-known university, the LLM might answer from
what it already learned in training and I couldn't tell whether the RAG part was actually working. With a
fake college, the only way the model can get "$38,400" for tuition is by retrieving it from my file.

I also added some messy rows to test the cleaning step: 2 duplicate rows, 1 question without an answer and
1 answer without a question. After cleaning, 50 rows are left.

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

The questions were 5 factual, 6 paraphrased (e.g. "dorms" instead of "on-campus housing") and 5 that aren't in
the dataset (e.g. "Who is the president?", "What is the capital of France?").

One thing I noticed: only the France question got blocked by the similarity threshold (score 0.07). The other
out-of-dataset questions still matched related rows with scores around 0.5 to 0.6, so it was the prompt that
made the model refuse them. I couldn't find a threshold that separates them, since some real questions scored
as low as 0.47.

On my first run I got 14/16, but when I looked at the two "wrong" ones the answers were actually right. The
model had written `test‑optional` with a special Unicode hyphen, so my keyword check didn't match. I fixed the
check to normalise those characters and re-ran it.

## Screenshots

**Factual question.** The answer cites record [9], and the sources show the similarity scores.
![Factual answer](docs/screenshots/01_factual_tuition_with_sources.png)

**Paraphrased question.** "Dorms" was matched to the housing record.
![Paraphrased answer](docs/screenshots/04_paraphrased_dorm_cost.png)

**Not in the dataset.** Related rows were found but the model still refused.
![Refusal](docs/screenshots/06_refusal_medical_school.png)

**Not in the dataset, blocked by the threshold.** All scores were below 0.40 so the LLM wasn't called.
![Threshold refusal](docs/screenshots/08_refusal_retrieval_gate_france.png)

**Evaluation page**
![Evaluation page](docs/screenshots/09_evaluation_page.png)

There are more screenshots in [docs/screenshots](docs/screenshots/).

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
│   ├── college_faq.csv
│   └── test_questions.json
├── src/rag/               # the RAG code, one file per step
├── tests/                 # unit tests
├── scripts/               # script to take screenshots automatically (optional)
├── docs/                  # test report and screenshots
├── requirements.txt
└── .env.example
```

## Limitations

- As mentioned above, the similarity threshold can't catch every out-of-dataset question, so it relies on the
  LLM following the prompt. Smaller models might not follow it as well.
- Each row is one chunk. If a row is very long it gets split into 180-word pieces with 30 words of overlap,
  but none of my rows are that long.
- The chat shows history, but every question is answered on its own, so follow-ups like "what about for
  grad students?" won't work.
