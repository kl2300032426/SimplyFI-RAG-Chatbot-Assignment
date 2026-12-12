# College FAQ RAG Chatbot

A Streamlit chatbot that searches a CSV or JSON dataset with Sentence Transformers embeddings and a FAISS cosine-similarity index, then generates a cited answer with Groq. The language model receives only the question and retrieved records. When no record clears the similarity threshold, the app returns exactly:

> I could not find this information in the provided dataset.

The included Northstar College FAQ is a small fictional teaching dataset; it is not official information about a real college.

## Requirements

- Python 3.10 or newer
- A Groq API key for generated answers (create one in the Groq console)
- Internet access the first time the embedding model is downloaded

## Install and run

```powershell
cd C:\Users\Nagendra\Downloads\chatbot
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your key to `.env` as `GROQ_API_KEY=...`. The key stays server-side and is never displayed in the browser. Do not paste it into chat or commit `.env`. Then start Streamlit:

```powershell
streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. The app binds to loopback so it is available only on this computer; do not expose it directly to a network. Uploaded CSV/JSON files are limited to 25 MB to constrain resource use. A shared deployment needs authentication and network restrictions, with the Groq key configured in the hosting platform's secret store. The first launch downloads `sentence-transformers/all-MiniLM-L6-v2` and creates the in-memory FAISS index. You can upload another `.csv` or `.json` file in the sidebar; JSON may be either a list of record objects or an object containing a `records`/`data` list. Rows that are empty or exact duplicates are removed. Retrieved records are used internally to ground answers and are not displayed in chat.

Optional `.env` settings:

```text
GROQ_API_KEY=your_key
GROQ_MODEL=openai/gpt-oss-120b
```

## How it works

1. Load and clean the selected CSV/JSON file with pandas.
2. Convert each row to a searchable text record and assign a source ID.
3. Generate normalized sentence embeddings and add them to FAISS `IndexFlatIP` (cosine similarity).
4. Retrieve up to the selected top-k records above the similarity threshold.
5. If retrieval is empty, return the fixed not-found response without calling the LLM.
6. Otherwise, send only those records and the question to Groq with a JSON-constrained prompt that forbids outside knowledge and requires record citations.
7. Display only the concise answer in the chat; retrieved dataset records remain internal.

The similarity threshold is an initial relevance guard, not a proof of factual entailment. Always review dataset quality, retrieval results, and model answers before using this demo for consequential decisions.

## Tests and evaluation

Run the local tests (they use a tiny deterministic embedding double and do not need an API key):

```powershell
python -m pytest -q
```

Run a real embedding/FAISS smoke evaluation against the bundled CSV:

```powershell
python evaluate.py
```

See [TEST_REPORT.md](TEST_REPORT.md) for ten example questions, expected/actual offline behavior, and groundedness notes. The local report uses a deterministic mock Groq response so it can be reproduced without credentials; to evaluate live generated answers, configure `GROQ_API_KEY` and ask the same questions in the app.

## Screenshots

Screenshots were captured from the running Streamlit app:

- [Chatbot home](screenshots/chatbot-home.png)
- [Library answer](screenshots/library-answer.png)
- [Tuition answer](screenshots/tuition-answer.png)

The answer screenshots show the chatbot returning concise answers without exposing dataset records.
