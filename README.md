# FinAssist AI

FinAssist AI is a Streamlit app for finding terms across financial PDFs, comparing documents, and checking the original wording behind an answer. Financial disclosures can bury fees, return periods, and withdrawal restrictions across many pages. FinAssist AI puts the relevant excerpts and their PDF page numbers beside the result. An optional Gemini integration answers questions from those excerpts and routes requests to a supported tool.

## Features

| Tab | What you can do |
| --- | --- |
| Ask AI | Search several PDFs with Keyword, Semantic, or Hybrid retrieval. Read excerpts locally, ask Gemini to answer from the excerpts, or have Gemini select a tool. |
| Compare Documents | Compare two PDFs side by side for expense ratios, returns, fees, lock-in periods, and withdrawal restrictions. The table quotes the original text and uses **Not found in document** when the scan finds no evidence. |
| Risk Analysis | Locate excerpts about lock-ins, withdrawal restrictions, exit charges, penalties, management fees, market risk, and eligibility. |
| Financial Calculator | Calculate simple interest, compound interest, investment return, percentage change, and expense ratio in Python. |
| Retrieval Evaluation | Run the three search methods on 12 fictional passages and check which methods return the labeled source in their first three results. |

## Setup and run

From PowerShell in the repository folder, create an environment if needed, install dependencies, and start Streamlit. The commands use the environment's Python directly and work without activating it. The project was tested on Windows with Python 3.14.3.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

1. Leave the fictional sample enabled or upload one or more text-based PDFs. Uploads take priority over the sample.
2. In **Ask AI**, leave **Local search** selected and try “What is the minimum investment amount?” The sample gives `INR 5000` on page 1. Try “How long does withdrawal processing take?” to find the five-business-day policy on page 2.
3. Try **Semantic** or **Hybrid** in the sidebar. The first use of MiniLM downloads its model files from Hugging Face. Once the files are cached, inference runs on the app host. Keyword search works without this download.
4. To generate an answer, choose **Gemini answer** and enter an API key in the password field or supply the `GEMINI_API_KEY` environment variable on the app host. The default model is `gemini-3.5-flash-lite`. Set `GEMINI_MODEL` to use another compatible model. [Google API key setup](https://ai.google.dev/gemini-api/docs/api-key) · [Gemini model documentation](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite)
5. To try routing, select **AI tool router** and enter “Calculate simple interest on 1000 at 5% per year for 2 years.” Check the inputs Gemini extracted and the result of 100 from Python.

Run the tests or the live MiniLM evaluation from PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe evaluation.py
```

The tests use predictable sample embeddings and mock Gemini. The evaluation runs real MiniLM inference and does not call Gemini.

## Architecture and workflow

```mermaid
flowchart TD
    A[Streamlit interface] --> B[Text-based PDFs]
    B --> C[PyPDF extracts text by page]
    C --> D[Overlapping chunks with file name and page]
    D --> E[Keyword, Semantic, or Hybrid search]
    E --> F[Up to three excerpts with citations]
    F --> G[Optional Gemini answer from excerpts]
    C --> H[Local comparison and risk clause scan]
    A --> I[Optional Gemini routing of the user question]
    I --> E
    I --> H
    I --> J[Validated Python calculator]
    A --> J
    K[Fictional passages and labeled questions] --> L[Run all three methods and measure Hit Rate at 3]
```

PyPDF returns one text string per page, including blank pages so later citations stay accurate. For search, the app breaks each page into chunks of up to 120 words with 30 words of overlap by default. Both settings are adjustable. Each chunk carries its file name, one-based PDF page number, and text. Comparison and risk analysis scan the original extracted pages directly so they can use line breaks around labels and values.

| Search method | How it ranks chunks | Where it helps |
| --- | --- | --- |
| Keyword | Fits a TF-IDF vocabulary to the chunks, transforms the question into the same feature space, and scores each chunk with cosine similarity. | Exact terms, such as “expense ratio.” |
| Semantic | Encodes the question and chunks into dense vectors with `sentence-transformers/all-MiniLM-L6-v2`, then scores them with cosine similarity. | Paraphrases, such as “cash out” and “redemption.” |
| Hybrid | Uses 40% keyword score and 60% semantic score. Cosine scores share an upper bound of 1. Semantic scores below 0.20 contribute zero, so the combined score is on a 0–1 scale without per-query rescaling. | Questions with both specific financial terms and everyday wording. |

**TF-IDF** increases the weight of terms that occur in a chunk and are less common across the collection. An **embedding** is a list of learned numeric features. MiniLM produces 384 numbers per input. **Cosine similarity** compares the direction of the question and chunk vectors, with 1 meaning they point in the same direction. The threshold and hybrid weights are heuristics. A score is a ranking signal. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

**Retrieval-augmented generation (RAG)** first retrieves the most relevant excerpts, then optionally gives them to Gemini as evidence. Gemini is instructed to cite the document name and page and say when the excerpts are insufficient. The app displays the extracted source text separately, including when generation fails. Local search ends after retrieval.

**Tool routing** uses Gemini structured output to select one of four options. The router receives the typed question. The app validates the tool name and uses explicit Python branches to run question answering, comparison, risk analysis, or a calculation. The calculator validates the operation, exact input fields, numeric types, ranges, and result. A routed document question can make a second API call with the retrieved sources. A routed comparison uses the selected pair, and routed risk analysis scans all readable uploads. The manual tabs perform the same local tools directly. [Google Gen AI Python SDK](https://googleapis.github.io/python-genai/)

## Technology and files

| Component | Role |
| --- | --- |
| Python | Controls the workflow and performs validated arithmetic. |
| Streamlit | Provides the upload, tabs, forms, and shared model cache. |
| PyPDF | Reads embedded PDF text page by page. |
| scikit-learn | Creates TF-IDF vectors and computes cosine similarity for both vector types. |
| Sentence Transformers | Runs the pretrained MiniLM embedding model. PyTorch and Hugging Face packages are installed as dependencies. |
| Google Gen AI SDK | Sends optional Gemini requests with a timeout and parses responses. |
| Pytest | Runs repeatable checks without an API key or model download. |

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit widgets, PDF selection, model cache, tool dispatch, result display, and user-facing errors. |
| `retrieval.py` | Page extraction, overlapping chunks, TF-IDF scores, semantic scores, and ranking. |
| `finance.py` | Calculator formulas, input validation, and pattern-based comparison and risk excerpts. |
| `gemini.py` | Google SDK calls, evidence prompt, structured intent routing, and safe error messages. |
| `evaluation.py` | Fictional passages, labeled questions, MiniLM loading, and Hit Rate@3 calculation. |
| `test_retrieval.py` | PDF extraction, chunking, source tracking, and the three retrieval methods. |
| `test_finassist.py` | Financial arithmetic, missing data, validation, mocked Gemini, and Streamlit behavior. |
| `sample_policy.pdf` | The original two-page fictional policy. |
| `requirements.txt`, `.gitignore` | Dependencies and local files excluded from version control. |
| `INTERVIEW_PREPARATION.md` | Beginner walkthrough, mathematical examples, and interview practice. |

## Retrieval evaluation

Hit Rate@3 is the number of questions whose labeled passage appears anywhere in the first three results divided by the total number of questions. Every question searches the same 12 fictional passages. The dataset includes direct questions and paraphrases such as asking when cash arrives after a sale when the text says “redemption proceeds.” The Streamlit table shows the expected source and the returned page numbers for each method. The CLI prints the aggregate scores.

Measured on December 6, 2026 with the real MiniLM model on CPU, Sentence Transformers 5.7.0, and scikit-learn 1.9.1.

| Method | Hits / questions | Hit Rate@3 |
| --- | ---: | ---: |
| Keyword (TF-IDF) | 5 / 12 | 41.7% |
| Semantic (MiniLM) | 10 / 12 | 83.3% |
| Hybrid | 10 / 12 | 83.3% |

The benchmark measures retrieval of a labeled passage on this small dataset. It does not measure answer correctness, the extraction quality of real PDFs, or performance across financial products.

## Security and privacy

- Keep credentials in the masked field or the environment. The application does not save or log keys. `.gitignore` excludes local environments, secrets, keys, and caches.
- Use public or fictional prompts and PDFs with Gemini. The interface identifies the information sent to Google before submission. The router receives the user question, and Gemini Q&A receives the question and retrieved excerpts with their file names and pages. Search, comparison, risk analysis, and the calculator process data on the Streamlit host when used directly. [Gemini API terms](https://ai.google.dev/gemini-api/terms)
- Answer instructions use the SDK's separate system instruction field, and prompts send source text as JSON data. The router receives no PDF content. The app displays generated answers and excerpts as plain text and checks tool choices against an allowlist. These safeguards reduce exposure to prompt injection, which remains possible in model-generated answers.
- The app handles missing keys, unreadable or image-only PDFs, invalid calculation inputs, unavailable embeddings, and Gemini errors with short messages. Keyword search remains available if MiniLM fails.

## Limitations and future improvements

- PyPDF needs a readable text layer. Scans need OCR, and multi-column layouts or tables may extract out of order. Source references use the PDF page index, which can differ from printed page labels.
- Comparison and risk analysis use wording patterns and return up to three excerpts per category per document. They can miss unusual phrasing, values split across lines, or scanned text. Check the full policy before treating a missing match as an absent term. Verify fee definitions, return periods, and share classes before comparing figures.
- The calculator assumes consistent currencies, constant rates in interest examples, and no intermediate cash flows for investment returns. It uses floating-point arithmetic. An accounting implementation could use `decimal.Decimal` with explicit rounding rules.
- MiniLM truncates long input after 256 word pieces. The app chunks by words and may still truncate unusually dense text. Related passages can score well even when they fail to answer the question. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- The app re-extracts and indexes documents per question. It caches the model, and the evaluation reuses its fixed corpus embeddings within a run. At larger scale, reuse a per-collection index first, then measure latency and retrieval quality. FAISS could index normalized dense vectors and find closest candidates by inner product, equivalent to cosine ranking for unit vectors. Stable IDs would still need to link results to documents and pages. [FAISS documentation](https://faiss.ai/)
- Expand the evaluation with realistic multi-document questions, questions with no answer, and separately scored exact-term and paraphrase cases. Measure citation and answer accuracy separately.
