# FinAssist AI

FinAssist AI is a small Python app for asking questions about a financial policy PDF. Policy details such as minimum amounts and processing times can be buried in a document. The app finds relevant passages, shows their PDF page numbers, and can ask Gemini to explain what the passages say.

- **Local search** shows matching passages without an API key or a Gemini request.
- **Gemini answer** generates a short answer from the matching passages and shows those passages for verification.
- Use your own text-based PDF or the included two-page fictional policy.

The app uses Streamlit for the interface, PyPDF for extraction, scikit-learn for retrieval, the official Google Gen AI SDK for generation, and Pytest for tests.

## How the app works

```text
PDF -> text by page -> 120-word chunks with page numbers
    -> TF-IDF vectors for chunks and question -> cosine similarity
    -> up to three positive matches -> show excerpts and PDF page numbers
                                  -> in Gemini mode, also send a prompt and show the answer
```

TF-IDF is lexical retrieval. It uses word overlap and word importance. Dense semantic embeddings are learned vectors that can bring similar meanings closer even when the words differ. With Gemini enabled, fetching passages and adding them to the prompt is retrieval-augmented generation (RAG). When there are no matches, the app stops before the API call. This saves quota and avoids asking the model to answer without retrieved evidence.

| File | Role |
| --- | --- |
| `app.py` | Shows the interface, runs the pipeline, calls Gemini, and displays results and errors. |
| `retrieval.py` | Extracts page text, creates chunks, and ranks matches. |
| `test_retrieval.py` | Checks extraction, chunking, ranking, and edge cases without Gemini. |
| `sample_policy.pdf` | Supplies the two-page fictional policy. |
| `requirements.txt` | Lists the five direct dependencies. |
| `.gitignore` | Keeps local environments, caches, and common secret files out of Git. |
| `README.md` | Provides setup, a demo, and interview notes. |

## Windows setup

Install Python with the Windows launcher. Open PowerShell inside the folder containing `app.py` and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, use the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Try the fictional policy

1. Keep the sample checkbox selected and leave the uploader empty. An upload takes priority over the sample.
2. In **Local search**, enter a question and click **Search / answer**. Read the text under the retrieved page number.
3. For **Gemini answer**, create a key in an eligible free-tier project in Google AI Studio. Select **Gemini answer**, paste the key into the password field, and submit the same question. [Google AI Studio API keys](https://aistudio.google.com/api-keys) · [Google's key setup guide](https://ai.google.dev/gemini-api/docs/api-key)
4. Compare the answer and any model-written citations with the **Retrieved PDF excerpts**. The page numbers in that section come directly from the app's PDF extraction.

| Question | Expected evidence in the sample |
| --- | --- |
| What is the minimum investment amount? | INR 5000, page 1. |
| How long does withdrawal processing take? | Withdrawal requests are processed within five business days, page 2. |
| What identity verification is required? | Customers must complete identity verification before opening an account, page 1. |
| Where do zebras live? | No matching text. |

The app uses `gemini-3.5-flash-lite`. Free-tier access depends on eligibility, model availability, and project usage limits. Local search remains available when the API key is missing or the quota runs out. [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.5-flash-lite) · [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)

## Run the tests

```powershell
python -m pytest -q
```

The tests check the sample PDF, page numbers after a blank page, the best match and three-result cap, rejection of zero scores, unrelated questions, and empty or unsearchable inputs. They run without a Gemini key.

## Privacy and limitations

- Demo with public or fictional documents and questions. Gemini receives the question and retrieved passages with their page labels. Google may use free-tier requests and responses to improve products under its terms. [Gemini API terms](https://ai.google.dev/gemini-api/terms)
- The password field masks the key on screen. The app passes it to the SDK for authentication and has no code that writes or logs it. Keep keys out of source code, screenshots, and Git.
- Gemini can make mistakes, invent citations, or follow instructions embedded in a document despite the prompt. Check its claims against the excerpt and original PDF. The demo is for document lookup and learning.
- PyPDF reads embedded text. Scans without a text layer need OCR. Complex layouts and tables can extract out of order.
- Word matching can miss synonyms, and fixed chunk boundaries can split related sentences. Positive similarity means shared vocabulary and does not establish that an excerpt answers the question.
- Each submission reads and indexes one PDF in memory. For larger documents, a future version could reuse the index across questions, test sentence-based chunking, or evaluate semantic retrieval against a set of known answers.

## Interview concepts

| Concept | Meaning, usefulness, and example |
| --- | --- |
| Artificial intelligence | A broad field concerned with tasks such as reasoning and language. Here, Gemini writes an answer to a question about policy text. |
| Machine learning | Learning patterns from data. Gemini learned language patterns before use. The app fits TF-IDF statistics on the current PDF without training a language model. |
| Generative AI | AI that produces content. Gemini uses it to turn a policy excerpt into a readable answer. |
| Large language model (LLM) | A model trained on large amounts of text to process and generate language. Gemini is the LLM used to explain the retrieved passage. |
| Gemini API | Google's interface for calling Gemini from code. The SDK lets the Python app submit a prompt and get a result. |
| API request and response | A request asks a service to do work, and a response returns the result or an error. This app sends a model name and prompt, then reads the generated text through the SDK. |
| RAG | Retrieval-augmented generation supplies retrieved information to an LLM at answer time. This app puts the matching PDF passages into the prompt. |
| Why RAG helps | The model gets a source for document-specific details, such as the sample's INR 5000 minimum. Users can inspect that same evidence. |
| PDF text extraction | Reading the selectable text stored in a PDF. PyPDF extracts it page by page so the app can search it and point back to the original page. |
| Chunking | Dividing text into smaller passages. Fixed word groups let the app find a specific detail and send a shorter prompt. |
| Tokens and context window | Tokens are the pieces a model reads and generates. Its context window limits how much it can handle together. The app chunks by words for simplicity and sends at most three passages. |
| Vectors | Ordered lists of numbers. Each position in a TF-IDF vector represents a vocabulary term so the app can compare text numerically. |
| TF-IDF | Term frequency times inverse document frequency. Weighting highlights useful words such as withdrawal within a chunk. |
| Term frequency | How often a word occurs in one passage. A repeated term can carry more weight in that passage's vector. |
| Inverse document frequency | A weight based on how many passages contain a term. Words present in fewer passages help distinguish them. Here each chunk is treated as a document for the calculation. |
| Cosine similarity | Compares vector directions and scores similar word-weight patterns higher. The app uses it to rank passages for the question. |
| Lexical search | Search based on words. Typing withdrawal can find a passage that also contains withdrawal. |
| Semantic search | Search by meaning. It could match cashing out with a withdrawal passage even when they share few words. |
| TF-IDF and dense embeddings | TF-IDF uses a sparse vector of vocabulary weights and is easy to explain and run locally. Dense embeddings encode learned relationships that can help find paraphrases. |
| Vector database | A system that stores and searches vectors at scale. Here one PDF produces a small matrix that scikit-learn can compare in memory. |
| Prompt engineering | Writing task instructions and supplying useful context. The app asks Gemini to use the passages and say when they lack an answer. |
| Zero-shot prompting | Giving instructions without worked examples. The prompt supplies evidence and a question without sample answers to imitate. |
| RAG and fine-tuning | RAG supplies evidence at request time. Fine-tuning updates model weights using training examples. Changing the PDF updates the app's evidence immediately. |
| Hallucinations | Plausible claims without support. Gemini could give the wrong amount, so the app displays the actual passage for comparison. |
| Prompt injection | Content that tries to redirect an LLM through instructions embedded in its input. The prompt tells Gemini to treat the PDF as data, and a user can check the resulting answer against the PDF. |
| Data privacy | Controlling where information goes. Local search processes text on the app host. Gemini mode sends the question and matching text to Google. |
| API key security | A key authorizes access to a project and its quota. The app masks it during entry, and the SDK uses it to authenticate. |
| Human verification | Comparing a generated claim with its evidence. Users can confirm INR 5000 directly on page 1. |
| Automated testing | Running repeatable checks on the code. Pytest verifies facts such as whether chunking preserves page numbers. |
| Streamlit | A Python library that provides browser widgets and displays results. This project uses it for the uploader, mode selection, question, and source excerpts. |

## Practice questions

1. **Why did you build it?** I wanted to find policy details quickly and show the original text so users could verify the answers.
2. **How does it work end to end?** It extracts PDF text, splits it by page, ranks chunks with TF-IDF and cosine similarity, and optionally sends the best matches to Gemini.
3. **What happens after a PDF upload?** Streamlit holds the file in memory. When I submit a question, PyPDF reads the upload and extracts its text page by page.
4. **Why chunk the document?** A focused passage is easier to rank and uses less prompt space than the whole PDF.
5. **Why did you choose TF-IDF?** It is easy to explain, runs locally, and works well for policy questions that share terms with the document.
6. **How does cosine similarity work?** It compares how closely the question and chunk vectors point in the same direction.
7. **Why only three matches?** A small number keeps the context short and makes it easy to inspect the evidence.
8. **What happens when nothing matches?** The app shows a message and skips the Gemini request.
9. **What is sent to Gemini?** The question, up to three passages, their page labels, and short answer instructions. The SDK uses the key separately to authenticate.
10. **Did you train a model?** I fit the TF-IDF vocabulary and weights from the current PDF. Gemini uses a pretrained model.
11. **How does this differ from asking Gemini directly?** The app finds passages in a specific PDF, supplies them to Gemini, and shows the retrieved evidence beside the answer.
12. **Why is this RAG?** Retrieval provides document evidence before the model generates the answer.
13. **Why skip LangChain?** The pipeline is small enough to read and explain directly using PyPDF, scikit-learn, and the Gemini SDK.
14. **Why skip a vector database?** The small number of vectors fits in memory and scikit-learn can compare all of them directly.
15. **How do you reduce hallucinations?** I supply evidence, ask the model to acknowledge missing information, and show the passages so the user can check the response.
16. **How do you handle prompt injection?** The prompt tells Gemini to treat excerpts as data. This is a limited safeguard, so the user should check the answer against the source.
17. **How do you protect keys?** The interface masks the key, the SDK uses it for authentication, and the app has no key storage or logging code.
18. **Can you use confidential financial documents?** Use public or fictional data for this demo. Gemini mode sends excerpts and the question to an external service.
19. **What happens when Gemini fails?** The app shows a short error and still displays the retrieved excerpts. Local search is also available.
20. **What are TF-IDF's limits?** Good results depend on shared words. A high score can still point to a passage that misses the question.
21. **How could it scale to larger PDFs?** Start by reusing the index between questions, then measure retrieval quality and speed before changing the search method.
22. **How did you test it?** Pytest checks extraction, chunk boundaries, page numbers, ranking, and empty or unrelated inputs.
23. **How would you verify AI-generated code?** Trace the inputs and outputs, run the tests, try the known sample in Streamlit, and compare results with the original PDF.
24. **What works without Gemini?** PDF extraction, chunking, TF-IDF, cosine similarity, and display of matching passages and page numbers.
25. **How could this help in financial services?** It could help staff locate policy details in public documents while they verify the exact wording on the original page.

## Resume bullet points

- Built a Python and Streamlit document Q&A app that extracts financial policy text from PDFs and displays matching excerpts with their original page numbers.
- Implemented lexical retrieval using TF-IDF and cosine similarity, plus a Gemini SDK integration that uses retrieved passages as context for generation.
- Wrote Pytest checks for PDF extraction, page-aware chunking, ranking, and empty inputs, and exposed source excerpts so users can verify generated answers.

## Study the code in about three hours

1. **15 minutes. Run the sample and trace the pipeline.** Find the minimum amount in Local search. Explain how the page number gets from the PDF to the result.
2. **20 minutes. Explain every import.** `Path` locates the sample, `streamlit` supplies widgets, `genai` calls the API, `PdfReader` reads pages, `TfidfVectorizer` builds vectors, and `cosine_similarity` compares them. The app and tests import the same retrieval functions.
3. **25 minutes. Read extraction and chunking.** Write down the page list for a three-page PDF with a blank middle page. With a three-word limit, split the page text by hand and check the page labels.
4. **35 minutes. Trace retrieval.** Identify what `fit_transform` learns, what `transform` reuses, where the scores come from, and why the indices are reversed. Try a query with a shared term, then an unrelated term.
5. **25 minutes. Trace the prompt and API call.** Build the sample prompt on paper. Point out which variable is the credential and which values become document context. Explain how a missing answer and a quota error are displayed.
6. **25 minutes. Follow the Streamlit script.** Identify the widgets and the button branch. Try an empty question, disable the sample without uploading a file, and try Gemini mode with an empty key.
7. **20 minutes. Run the tests.** Read the assertions, predict what will pass, and explain why each check matters.
8. **15 minutes. Practise aloud.** Use the walkthrough and two-minute explanation below, then pick five interview questions at random.

### Function walkthrough

| Function or script | Inputs, outputs, and key statements | Where it runs and what to practise |
| --- | --- | --- |
| `extract_text(pdf_file)` | Takes a file path or uploaded file and returns one string per PDF page. `PdfReader` opens it, `reader.pages` lists the pages, and `extract_text() or ""` preserves an empty page's position. | The button handler calls it before chunking. Why keep empty pages? |
| `chunk_pages(pages, size=120)` | Takes page strings and a word limit. `enumerate(..., start=1)` supplies the page number. `split`, a slice, and `join` turn each word group into a text chunk. Returns a list of page and text pairs. | The handler passes the result to retrieval. What happens to a short final chunk? |
| `retrieve_chunks(chunks, question)` | Takes those pairs and a question. `fit_transform` creates the chunk vectors, `transform` uses the same vocabulary for the query, and cosine similarity scores each row. The loop returns up to three positive matches in descending score order. Empty input or a missing vocabulary returns an empty list. | The handler uses matches for both the source display and the Gemini context. Why use one vocabulary for both? |
| `generate_answer(api_key, question, matches)` | Takes the credential, question, and matching pairs. The loop labels the passages by page, `join` builds the context, and `generate_content` sends the prompt. It returns trimmed answer text or an empty string. API failures reach the handler. | The handler calls it only in Gemini mode with a key and matches. What data leaves the app? |
| `app.py` button handler | Reads the widgets, uses `st.stop()` after checks that prevent a search, and shows short errors for API failures. It writes the answer when present and displays the source text for every match. | Streamlit runs the script on widget changes and enters the handler when the button is clicked. Why can a Gemini error still leave the source passages visible? |
| `test_extract_sample_pdf()` | Takes no arguments and returns no value. Opens the included PDF and asserts the page count and known facts. | Pytest discovers it by the `test_` prefix. How do you know the extracted text came from the expected page? |
| `test_chunks_keep_page_numbers()` | Takes no arguments and returns no value. Compares the chunk pairs for three short pages, including an empty page, with the expected list. | Pytest runs it during local verification. Why does the result jump from page 1 to page 3? |
| `test_retrieve_best_chunks()` | Takes no arguments and returns no value. Checks the highest-scoring passage and verifies that four matching inputs produce only three results. | Pytest checks the app's ranking behavior. What would happen if you removed the three-result cap? |
| `test_retrieve_only_positive_matches()` | Takes no arguments and returns no value. Checks that one positive match is returned and the zero-score passage stays out. | Pytest tests the relevance filter. Why would including the second passage hurt the prompt? |
| `test_unrelated_question()` | Takes no arguments and returns no value. Uses a question with no shared vocabulary and expects an empty list. | Pytest checks the no-match behavior. Why can the app safely skip Gemini afterward? |
| `test_empty_inputs()` | Takes no arguments and returns no value. Checks no pages, no chunks, a blank query, and text that produces no vocabulary. | Pytest checks cases that could otherwise cause a vectorization error. Why does punctuation-only text produce no terms? |

### Two-minute project explanation

I built FinAssist AI to make it easy to look up details in a financial policy and verify where they came from. The demo uses a fictional policy, and the same workflow accepts a text-based PDF upload. PyPDF extracts the text one page at a time. I split each page into chunks of up to 120 words and keep the page number with each chunk.

Scikit-learn turns those chunks into TF-IDF vectors. This gives more weight to words that help distinguish a chunk. I turn the user's question into a vector using the same vocabulary, compare it with each chunk using cosine similarity, and keep up to three positive matches. This is lexical search, so it works best when the question uses words found in the policy.

Local mode shows the results immediately. Gemini mode adds the passages and question to a short prompt and asks Gemini to answer from that evidence. When nothing matches, the app skips the API call. For example, the fictional PDF gives a minimum investment of INR 5000 on page 1, and the app shows the passage so the user can verify it. The model can still make mistakes, so I treat the original document as the source. I used Pytest to verify PDF extraction, chunking and page numbers, ranking, and empty or unrelated inputs.
