# FinAssist AI
A beginner document Q&A project. Local mode retrieves PDF excerpts using TF-IDF and cosine similarity. Optional API mode generates an answer from the retrieved excerpts (RAG). Local mode alone is search, not generative AI.

## Run on Windows (PowerShell)
Install Python 3.11 or 3.12, extract this ZIP, open a terminal inside the extracted project folder, then run:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Use the sample policy and ask `What is the minimum investment amount?` (INR 5000). Try `withdrawal processing` and an unrelated word such as `zebra`.

## Gemini free-tier setup
1. Open https://aistudio.google.com/api-keys and sign in with your Google account.
2. Create or select an eligible free-tier project and create an API key. Do not enable paid billing if you want to avoid charges. Check your limits at https://ai.google.dev/gemini-api/docs/rate-limits.
3. Start the app and choose **AI answer (Gemini API)** in the sidebar. Paste your key into the password field. Alternatively set the `GEMINI_API_KEY` environment variable locally.
4. Leave the default model as `gemini-3.5-flash-lite`, or enter another available free-tier model if necessary.
5. Keep the sample policy enabled and ask `What is the minimum investment amount?`.

Free-tier availability and quotas depend on your Google account and project and may change. Local search works without a key. Never commit or share keys. Only public or fictional documents should be used; retrieved excerpts are sent to Google and free-tier data may be used to improve its products. The prompt reduces but does not eliminate hallucinations or prompt injection. Source excerpts are displayed for verification. Scanned PDFs are not supported.

## Tests
```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

## Learn the code
1. `retrieval.py`: PDF extraction, word chunks and overlap, TF-IDF (term-frequency/inverse-document-frequency), cosine similarity and ranking. This uses sparse lexical vectors, not neural embeddings or a vector database.
2. `app.py`: Streamlit input widgets, conditions, error handling and source display.
3. `gemini_answer.py`: builds the prompt from retrieved excerpts, calls Gemini and returns text.
4. `test_retrieval.py`: unit tests for overlap, search and sample PDF.

## Interview practice
Explain why chunking helps; how TF-IDF differs from embeddings; why RAG differs from fine-tuning; why a similarity score is not a probability; what happens when retrieval fails; why prompts cannot guarantee security; how you would improve retrieval and validate answers.

## Limitations
Small in-memory index rebuilt per question; lexical search may miss synonyms; no OCR, authentication, production security or multi-user storage. The sample policy is fictional. Do not use for real investment decisions.
