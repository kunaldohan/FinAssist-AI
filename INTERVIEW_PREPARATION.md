# FinAssist AI interview preparation

## 30-second introduction

I upgraded FinAssist AI into a Streamlit app for searching and comparing financial PDFs. It extracts text page by page and uses TF-IDF, MiniLM embeddings, or both to find relevant passages. Every excerpt includes the document name and PDF page. Users can ask Gemini to answer from that evidence, compare terms and risks locally, or run financial calculations in Python. I tested the tools with Pytest and measured retrieval on a small labeled set of fictional questions.

## Two-minute introduction

Financial disclosures often put fees, return periods, and withdrawal restrictions in different sections. My goal was to make those details easier to locate and give users a way to verify what the app finds.

The app accepts several PDFs through Streamlit. PyPDF reads each page, and the search code turns each page into overlapping passages that keep the filename and page number. The user can choose one of three search methods. TF-IDF ranks shared words by how useful they are for distinguishing one passage from another. MiniLM maps text to dense vectors so it can match some questions with different wording. Hybrid search combines their cosine scores, with 40% weight on keyword similarity and 60% on semantic similarity. The app displays up to three excerpts.

In Gemini mode, the question and retrieved excerpts go to Google. The model receives instructions to answer from those sources and acknowledge missing evidence. The excerpts remain on screen so the user can check the answer. In router mode, Gemini first sees the question alone and selects one of four allowed tools. Python validates the model's output before running the selected task. For example, the model can extract the inputs for simple interest, and Python validates the inputs and computes the amount.

The other tabs work locally. Comparison and risk analysis quote the original lines and show page numbers. I used Pytest for automated checks and a separate 12-question evaluation with real MiniLM inference to measure whether the expected passage was in the top three. I would extend the benchmark before making claims about how well the system works on real prospectuses.

## Problem and workflow

Finding where a policy mentions a charge is one task. Checking what the charge applies to, on what date, and for which share class is another. FinAssist AI brings the relevant language to the reader and preserves enough source information to check the full document.

```text
Upload PDFs -> PyPDF extracts page text
  Question -> overlapping chunks -> chosen scorer -> ranked excerpts with citations
                                                  -> optional Gemini answer
  Compare or review risks -> targeted scan of original PDF pages -> quoted findings
  Enter numbers -> validation -> Python arithmetic -> result and unit
  Ask the optional Gemini router -> validate selected tool -> run one of the paths above
  Run evaluation -> real MiniLM + fixed labeled sample -> Hit Rate@3 for each method
```

Streamlit reruns the script when controls change. Forms and buttons guard the work so text extraction and API calls happen on submission. The cached object is the pretrained MiniLM model. Each search rebuilds the PDF chunks and vectors for the current uploads. Comparison and risk analysis use extracted pages directly because chunks can split labels from values. Photograph or scan-only PDFs need OCR before this app can read them.

## Libraries and files

| Library | What to say in an interview |
| --- | --- |
| Streamlit | Builds the browser UI in Python. A resource cache keeps the loaded embedding model available across reruns. `AppTest` exercises the form without a browser. |
| PyPDF | Opens PDF files and extracts selectable text. It preserves page order and does not perform OCR. |
| scikit-learn | Fits a TF-IDF vocabulary, applies it to questions, and computes cosine similarity for sparse and dense vectors. |
| Sentence Transformers | Loads the pretrained MiniLM model and runs `encode` to turn a batch of text into vectors. It uses PyTorch and Hugging Face libraries as dependencies. |
| Google Gen AI SDK | Builds and sends Gemini requests. It supports system instructions, JSON response schemas, timeouts, and closing the client via `with`. |
| Pytest | Discovers tests, runs repeatable checks, and provides fixtures, parameterized tests, and patches. |
| Python standard library | `pathlib` locates files, `os` reads environment variables, `json` packages prompts and parses tool choices, `re` searches for clause patterns, and `math` checks numeric finiteness. The tests use `types.SimpleNamespace` for simple mock uploads and `unittest.mock` to imitate the Gemini client. |

| File | Responsibility |
| --- | --- |
| `app.py` | Connects the interface, PDF uploads, local tools, model cache, and optional Gemini paths. |
| `retrieval.py` | Extracts text per page, chunks it, computes retrieval scores, and ranks the original chunks. |
| `finance.py` | Implements formulas, validates model and widget inputs, and finds comparison and risk excerpts. |
| `gemini.py` | Creates the evidence prompt, asks Gemini to pick a tool, and maps service errors to friendly messages. |
| `evaluation.py` | Stores the fictional dataset, loads MiniLM, evaluates all three methods, and prints live scores from the CLI. |
| `test_retrieval.py` | Preserves the original extraction and retrieval checks and adds overlap, multiple-source, semantic, and hybrid tests. |
| `test_finassist.py` | Tests formulas, input checks, clause extraction, Gemini request construction, and app behavior. |
| `sample_policy.pdf` | The included fictional source. |
| `requirements.txt`, `.gitignore`, `README.md` | Dependencies, ignored local files, and project instructions. |
| `INTERVIEW_PREPARATION.md` | This study guide. |

## Function-by-function walkthrough

### PDF retrieval

| Function | Input, work, and output |
| --- | --- |
| `extract_text` | Accepts a file path or a file-like upload. Iterates `PdfReader.pages` and returns a string for each page. Empty strings preserve page numbering. |
| `chunk_pages` | Accepts pages, chunk size, overlap, and an optional name. Validates the settings, splits one page at a time, and returns tuples. Existing callers can still receive `(page, text)` pairs. The app receives `(name, page, text)` triples. |
| `keyword_scores` | Fits TF-IDF to the chunk texts and transforms the question against the same vocabulary. Returns one cosine score per chunk. A missing vocabulary produces zero scores. |
| `semantic_scores` | Uses MiniLM to encode the chunks and question, then returns their cosine scores. The evaluation can supply chunk vectors it already computed. |
| `retrieve_chunks` | Selects the scoring method, drops weak semantic contributions, and sorts chunk indices by score. Returns the original tuples for up to three positive scores. |

### Financial tools

| Function | Input, work, and output |
| --- | --- |
| `read_number` | Accepts a value, a field label, and an optional minimum. Accepts only finite integers or floats and raises an error with the label when invalid. |
| `simple_interest` | Accepts principal, annual rate in percent, and years. Returns interest earned on the initial principal. |
| `compound_interest` | Also accepts a whole number of periods per year. Grows the balance by a fixed factor each period and subtracts the principal. |
| `investment_return` | Checks that initial and final values are nonnegative. Uses the percentage change formula under a no-intermediate-cash-flow assumption. |
| `percentage_change` | Accepts an original and new value, rejects a zero starting value, and returns their signed percentage change. |
| `expense_ratio` | Accepts annual expenses and positive average net assets in the same currency. Returns expenses divided by net assets as an annual percentage. |
| `calculate` | Checks that the operation is listed in `CALCULATIONS` and that the input keys match it exactly. Calls the chosen function, checks the result, and returns it with its display unit. |
| `find_clauses` | Accepts page strings, field patterns, and optional value patterns. Scans the page text and returns up to three unique page and excerpt pairs per field. Empty lists become the missing marker in the app. |

### Gemini and evaluation

| Function | Input, work, and output |
| --- | --- |
| `gemini_text` | Takes a key, data, system instruction, and optional response schema. Sends a JSON request, closes the client, and returns trimmed response text. |
| `generate_answer` | Builds source records from retrieved chunks and asks Gemini to answer using those records. Returns the answer text. |
| `route_question` | Takes the key and question. Its schema constrains tool names and calculation fields. It validates the returned JSON and returns the tool, optional operation, and optional inputs. |
| `gemini_error_message` | Reads a service status code, when available, and returns a short message without displaying credentials or raw request information. |
| `load_embedding_model` | Imports Sentence Transformers on demand and loads MiniLM on the CPU. |
| `evaluate_retrieval` | Accepts a MiniLM-compatible encoder, computes vectors for the fictional dataset, and compares retrieved pages with expected pages. Returns aggregate scores and rows for individual questions. |

### Streamlit presentation

| Function | Input, work, and output |
| --- | --- |
| `embedding_model` | Calls `load_embedding_model` inside Streamlit's resource cache so different searches can reuse the loaded model. |
| `document_sources` | Maps file labels to uploads. Duplicate names get a suffix, and the sample path is used when enabled and no PDF is uploaded. |
| `read_document` | Opens a chosen source and checks for extractable text. Displays a message and returns an empty list for an unusable PDF. |
| `show_answer` | Reads the selected collection, retrieves evidence, and optionally asks Gemini for an answer. On embedding failure it uses Keyword search. The source excerpts stay visible after Gemini errors. |
| `show_comparison` | Validates two different document selections, scans both, and shows a metric row with one cell per document. |
| `show_risks` | Scans the chosen documents, displays each risk category, and prints its original quotes and page numbers. |
| `show_calculation` | Calls the calculator and displays its result or validation error. Router mode also shows the numbers it extracted. |
| `compare_selectors` | Creates two dropdowns with different defaults when at least two documents are available. |
| `main` | Sets up the sidebar, five tabs, and action controls. Calls the chosen view when a form or button is submitted. |
| `run_question` | Checks for a question and dispatches regular search or one validated routed operation. |

### Tests

| Function or fixture | What it verifies |
| --- | --- |
| `test_extract_sample_pdf` | The real sample returns two pages and the expected facts appear on the correct pages. |
| `test_chunks_keep_page_numbers`, `test_overlap_keeps_source_and_stops_at_page_end` | Empty pages preserve numbering. Overlap keeps boundary words and leaves source labels intact across uploads. |
| `test_retrieve_best_chunks`, `test_retrieve_only_positive_matches`, `test_unrelated_question`, `test_empty_inputs` | Keyword ranking returns the best result first, caps results at three, and handles irrelevant, zero-score, or empty inputs. |
| `test_invalid_chunk_settings` | Invalid sizes and overlaps are rejected before chunking. |
| `ExampleEmbeddings.encode`, `test_semantic_search_finds_paraphrase`, `test_hybrid_search_keeps_keyword_and_meaning_matches` | Predictable vectors isolate scoring and ranking. Semantic search finds a paraphrase and Hybrid retains both types of match. |
| `test_calculator`, `test_invalid_calculator_inputs` | Known arithmetic answers are correct and bad data is rejected. |
| `test_duplicate_upload_names_get_distinct_labels` | Files with identical names still appear under separate citation labels. |
| `test_comparison_quotes_values_and_preserves_missing_fields`, `test_risk_excerpts_include_clauses_and_skip_page_headings` | The scanner returns the source wording and page, leaving unavailable results empty. |
| `model_request`, `test_gemini_answer_sends_structured_evidence`, `test_router_sends_only_question_and_can_request_a_calculation`, `test_router_rejects_invalid_replies` | The mock SDK records what the app sends. Answering includes source records, routing includes only the question, and malformed or unknown tools are rejected. |
| `test_app_keeps_pdf_evidence_after_api_error` | A quota error during a real Streamlit form submission leaves the source excerpt visible and omits the raw error. |

## Read the important code one line at a time

### Number the pages and overlap the chunks

```python
for page_number, text in enumerate(pages, start=1):
    words = text.split()
    for start in range(0, len(words), size - overlap):
        end = start + size
        chunk = " ".join(words[start:end])
```

1. `enumerate` gives the current text and its page number. `start=1` matches the app's PDF page labels.
2. `split` separates the text on whitespace.
3. `range` chooses the starts. With size 4 and overlap 2, the starts are 0, 2, and 4 until the loop reaches the end of the page.
4. `end` marks the exclusive end of the slice.
5. The slice selects the words. `join` turns them into one string. The next lines store the citation with it and stop when the end of the page is already covered.

### Score the same question in two vector spaces

```python
chunk_vectors = vectorizer.fit_transform(texts)
question_vector = vectorizer.transform([question])
return cosine_similarity(question_vector, chunk_vectors)[0]
```

1. `fit_transform` learns which chunk words exist and their weights, then builds one sparse vector per chunk.
2. `transform` computes question weights with the already fitted vocabulary. `[question]` gives scikit-learn a collection with one question.
3. `cosine_similarity` produces a matrix with one row for that question and one column per chunk. `[0]` takes the row of scores.

```python
if chunk_vectors is None:
    chunk_vectors = model.encode(texts, show_progress_bar=False)
question_vector = model.encode([question], show_progress_bar=False)
return cosine_similarity(question_vector, chunk_vectors)[0]
```

1. Check whether the caller already supplied the vectors for the chunk collection.
2. Encode the chunk texts in a batch when needed.
3. Encode the question with the same model so the learned features are comparable.
4. Return the same kind of cosine score array as keyword retrieval uses.

```python
meaning = semantic[index] if semantic[index] >= 0.20 else 0.0
score = 0.40 * keyword[index] + 0.60 * meaning
```

1. Retain the semantic score when it reaches the heuristic cutoff.
2. Combine the two scores with fixed weights. A large score in one method can help when the other method misses that passage.

### Validate a requested calculation

```python
function, fields, unit = CALCULATIONS[operation]
if not isinstance(inputs, dict) or set(inputs) != set(fields):
    raise ValueError("Enter the required inputs: " + ", ".join(fields).replace("_", " ") + ".")
```

1. After checking the operation allowlist, fetch its fixed function, allowed field names, and output unit.
2. Check the input type and compare the input field names with the required names. This rejects missing and unexpected arguments.
3. If the check fails, report which arguments are required. Otherwise `function(**inputs)` passes the validated names as keyword arguments. The target then checks the numeric values before arithmetic.

### Keep model instructions and PDF evidence distinct

```python
sources.append({"document": document, "page": page, "text": text})
```

This creates one record per retrieved chunk. `generate_answer` includes these records and the question in a JSON payload. `gemini_text` sends the answer rules through `system_instruction` and the serialized data through `contents`. Gemini gets the API key separately through the client. PDF-derived citations shown by Streamlit come from the app's tuples.

## Math you can explain on a whiteboard

### TF-IDF

Use two chunks: `fund fee fee` and `fund withdrawal`. For a simplified version of the app's scikit-learn calculation, take the raw term count and multiply by smoothed inverse document frequency, `ln((1 + N) / (1 + df)) + 1`. Here `N = 2` and `df` counts the chunks containing the word.

- `fund` occurs in two chunks, so its IDF is `ln(3/3) + 1 = 1`.
- `fee` occurs in one chunk, so its IDF is `ln(3/2) + 1 ≈ 1.405`.
- In the first chunk, `fee` appears twice, so the weight before L2 normalization is `2 × 1.405 ≈ 2.81`. That weight is larger than the weight of `fund`.

Scikit-learn normalizes the vectors by default and the app removes common English stop words. Words unseen in the chunk vocabulary get no feature in the question vector.

### Cosine similarity

Take question vector `[1, 0]`, passage A `[3, 4]`, and passage B `[0, 1]`. Cosine similarity is the dot product divided by the product of the two vector lengths.

- Passage A has a dot product of `1×3 + 0×4 = 3`. The lengths are 1 and 5. The score is `3 / (1×5) = 0.6`.
- Passage B has a dot product of 0 and both lengths are 1, so its score is 0.
- Multiplying passage A by 10 changes its length but leaves the direction and cosine score unchanged.

### Embeddings and hybrid RAG

The 384 MiniLM coordinates are learned features. Nearby vectors can describe similar concepts such as “cash out” and “redemption,” even with little word overlap. Individual dimensions rarely have names you can interpret. TF-IDF features, by comparison, correspond to known vocabulary terms. Both methods produce a numeric score by cosine similarity. For a chunk with a keyword score of 0.50 and a semantic score of 0.70, Hybrid gives `0.40 × 0.50 + 0.60 × 0.70 = 0.62`. RAG sends the top excerpts to Gemini after this ranking step when the user enables a Gemini answer.

### Financial calculations

| Operation | Formula and example |
| --- | --- |
| Simple interest | `principal × annual_rate/100 × years`. On 1,000 at 5% for two years the interest is 100. |
| Compound interest | `principal × (1 + annual_rate/100/periods)^(periods × years) − principal`. With annual compounding the same example earns 102.50. |
| Investment return | `(final_value − initial_value) / initial_value × 100`. Moving from 800 to 1,000 returns 25% with no other cash flows. |
| Percentage change | `(new − original) / original × 100`. A move from 50 to 40 is −20%. |
| Expense ratio | `annual_expenses / average_net_assets × 100`. Expenses of 5,000 against 1,000,000 of average assets yield 0.5%. |

## Testing and security

The automated tests use the original sample PDF, small synthetic passages, predictable vectors, and mocked Gemini responses. This isolates the ranking code and makes tests repeatable without network access or a paid key. A separate evaluation loads the real MiniLM model and records the expected page and top results for each question. Hit Rate@3 counts each question as one hit when any of its first three results is the expected source. Keyword found the expected source for 5 of 12 questions. Semantic and Hybrid each found it for 10 of 12. These counts describe the fictional evaluation set.

Use the masked key field or environment variable. Local search and the manual financial tools process data on the Streamlit host. Gemini mode sends external requests after the user selects it. Text from PDFs is untrusted, so the app places it in source records, instructs Gemini to ignore commands in those records, and shows the output as plain text. During routing, Gemini never sees PDF text. Python dispatches only named tools and checks calculation fields and values. Human verification still matters because the generated answer can misunderstand a clause or cite the wrong page.

## Interview questions and answers

| # | Question | Simple answer |
| ---: | --- | --- |
| 1 | What problem did you solve? | I made it easier to find, compare, and verify terms that are spread across financial PDFs. |
| 2 | How would you demonstrate it? | Use the sample, ask for the minimum investment, and show `INR 5000` on PDF page 1. |
| 3 | Why did you keep Streamlit? | It was already working, and Python widgets kept the interface easy to change and explain. |
| 4 | How do you read a PDF? | I use `PdfReader` and call `extract_text()` for each page. |
| 5 | Why keep blank pages in the list? | Later pages need to keep their original numbers. |
| 6 | What happens with an unreadable PDF? | The app shows a message for that file and can search the other readable uploads. |
| 7 | Can it read scans? | PyPDF needs selectable text, so image-only pages need OCR first. |
| 8 | Why split into chunks? | A smaller passage concentrates related information and keeps the prompt short. |
| 9 | What does overlap do? | It repeats boundary words in the next chunk so a split sentence can still be retrieved in context. |
| 10 | How is overlap validated? | It must be a whole number from zero through one less than chunk size. |
| 11 | Can a chunk contain two pages? | Each chunk comes from a single page, which keeps its citation clear. |
| 12 | What does a chunk contain? | In the app, its filename, PDF page number, and passage text. |
| 13 | How do you handle files with the same name? | The app adds a numeric suffix to the duplicate label. |
| 14 | Are page numbers printed in the file? | Citations use the physical PDF page order, starting at 1. |
| 15 | What is term frequency? | How often a vocabulary term appears in a chunk. |
| 16 | What is inverse document frequency? | A weight that is higher for terms appearing in fewer chunks. |
| 17 | What does TF-IDF combine? | Term frequency and inverse document frequency. |
| 18 | What does `fit_transform` do? | It learns the collection vocabulary and weights and returns vectors for the chunk texts. |
| 19 | Why call `transform` for the question? | The question must use the vocabulary and feature weights learned from the chunks. |
| 20 | What is a sparse vector? | A vector with many zeros. Each chunk typically uses only a small part of the combined vocabulary. |
| 21 | What is a dense embedding? | A learned numerical representation with many informative coordinates. |
| 22 | Which model do you use? | Sentence Transformers' pretrained `all-MiniLM-L6-v2`, with 384 output dimensions. |
| 23 | Did you train a model? | I use pretrained models and fit TF-IDF vocabulary statistics on the current chunks. |
| 24 | Why cache MiniLM? | Loading it repeatedly would add delay and memory overhead on Streamlit reruns. |
| 25 | Does local Semantic search send text to Hugging Face? | Hugging Face provides the model files. Encoding happens on the app host. |
| 26 | Why use cosine similarity? | It compares vector directions and works for both TF-IDF and learned embeddings. |
| 27 | How does Hybrid search work? | It combines 40% TF-IDF cosine with 60% MiniLM cosine, after suppressing weak semantic scores. |
| 28 | Where did the weights come from? | They are a simple design choice. A larger held-out set could test better values. |
| 29 | What does the 0.20 cutoff mean? | Semantic scores below it contribute zero. It acts as a coarse filter and carries no probability interpretation. |
| 30 | Why return three passages? | Three sources keep the prompt and the verification workload small. |
| 31 | What happens with no positive scores? | The app displays a no-match message and skips Gemini. |
| 32 | What happens when MiniLM is unavailable? | Search falls back to Keyword, and the evaluation reports that it needs the embedding model. |
| 33 | What is RAG? | Retrieval-augmented generation finds evidence before an LLM writes its answer. |
| 34 | How do you reduce hallucinations? | Supply retrieved evidence, ask Gemini to acknowledge missing information, and show the exact passages for verification. |
| 35 | Can Gemini make up a page cite? | Yes. The excerpt list carries the app's source citations for checking any generated citation. |
| 36 | What goes to Gemini for Q&A? | The question and retrieved records containing filename, page number, and excerpt. |
| 37 | What is a structured router? | An LLM returns a JSON tool choice from a fixed list and possibly arguments. Python handles execution. |
| 38 | Which tools can it select? | Question answering, financial calculation, document comparison, and risk analysis. |
| 39 | Does the router read the PDF? | It receives the typed question. Local tools read documents after a tool is selected. |
| 40 | Could Gemini run Python it wrote? | The app uses explicit branches and a function allowlist. Model text is never evaluated as code. |
| 41 | What if Gemini omits a number? | The calculator checks the required fields and reports which inputs are needed. |
| 42 | Why use Python for arithmetic? | Formulas are deterministic, testable, and easy to verify. |
| 43 | How do you reject `NaN` or infinity? | `math.isfinite` checks every numeric input and the calculator result. |
| 44 | Is 5% passed as `5` or `0.05`? | Inputs use `5` for 5%. The formula divides by 100. |
| 45 | What does compound interest return? | It returns the growth earned after subtracting the original principal from the ending balance. |
| 46 | How do you handle zero initial value? | The percent change and investment return have no usable denominator, so validation raises an error. |
| 47 | Is investment return annualized? | The calculator returns total change over the period, assuming no intermediate cash flows. |
| 48 | What do you compare in PDFs? | Expense ratio, returns, fees, lock-in period, and withdrawal restrictions. |
| 49 | What do you show if a fee is missing? | The table says “Not found in document.” The scan can miss wording or extraction artifacts, so a missing result warrants checking the PDF. |
| 50 | Are risk findings a legal assessment? | The app quotes candidate clauses with their pages for human review. |
| 51 | What is an indirect prompt injection? | It is a command placed inside retrieved content, such as a PDF excerpt intended to redirect the answering model. |
| 52 | What safeguard do you use? | Separate system instructions from JSON evidence, show the output as plain text, and keep document data out of the router. |
| 53 | How do you store the key? | The app reads a masked input or environment variable and passes it to the SDK. It does not write the key to disk. |
| 54 | What do you do after a quota error? | Show a short quota message and keep the source excerpts available. |
| 55 | How do tests run without an API key? | A mock client returns simulated Gemini responses and errors. |
| 56 | Why use predictable embeddings in unit tests? | It isolates the behavior of the ranking code from model downloads and model variability. |
| 57 | What does Hit Rate@3 measure? | The proportion of questions whose labeled source appears in the first three results. |
| 58 | Does Hit Rate@3 measure generated answer accuracy? | It measures source retrieval. Generation and citation accuracy need separate checks. |
| 59 | Why is the evaluation small? | Twelve fictional passages make annotation and debugging manageable. The results describe those cases. |
| 60 | Why skip FAISS? | A few small PDFs can be scored in memory. FAISS could help after measuring larger workloads. |
| 61 | Can you compare returns across any two documents directly? | Check return period, share class, cash distributions, and fees before treating the numbers as comparable. |
| 62 | Why keep a local mode? | It remains usable without a Gemini key and keeps the document processing on the app host. |

## Difficult follow-up questions

| Follow-up | Answer to practice |
| --- | --- |
| If semantic retrieval matches similar meaning, why keep keywords? | Fund names, codes, exact definitions, and dates can depend on the literal term. The two signals can recover different evidence. |
| Why might Hybrid get a lower Hit Rate than Semantic? | Keyword matches can lift distractors ahead of the expected passage. Measure the trade-off on a held-out set before retuning. |
| Does your evaluation test failed PDF extraction? | It starts from fictional passage strings, so it measures ranking. Separate extraction and end-to-end tests cover that workflow. |
| How would you evaluate different kinds of questions? | Label direct matches, paraphrases, multi-source answers, and unanswerable cases separately. Report group-level metrics and check generated claims against cited spans. |
| What happens when an overlap produces several near-identical results? | The ranking can return overlapping passages from one page. A future reranker could limit duplicates while preserving relevant context. |
| Why does a semantic threshold fail to guarantee relevance? | Similarity measures related language. A relevant topic can still omit the amount, product scope, or condition needed to answer. |
| How would you handle a fee table with several share classes? | Extract structured rows and column headings, keep page and text locations, and ask the user which share class to compare. The current app presents quoted evidence. |
| What would you change for real money calculations? | Use explicit currency and cash-flow inputs, define rounding and calendar conventions, and use decimal arithmetic with tested business rules. |
| What would you cache next? | Reuse an index per authorized document collection. Include file content and chunk settings in the cache key and keep user-specific data scoped to that collection. |
| Could a malicious PDF still influence Gemini? | Yes. Source boundaries and system instructions reduce the risk. A larger deployment should test adversarial excerpts and verify each generated claim against its source. |
| Does the model automatically choose which documents to compare? | The UI supplies the pair. If there are exactly two uploads, it uses those. More uploads give the user a pair selector. |
| Why does the system sometimes need two Gemini calls? | Router mode requests a tool choice first. Only a routed Q&A then sends retrieved evidence in a separate answer request. |

## Limitations, alternatives, and financial services relevance

Current extraction works on text-based PDFs. OCR and table-aware parsing would cover more filings and prospectuses. Fixed word chunks are easy to trace but can split sentences, and semantic search can truncate very long token sequences. Alternatives include sentence-aware chunking, reranking with a cross-encoder, and a larger domain evaluation. FAISS could search a large collection of normalized embeddings efficiently. A separate record must retain the filename, page, and passage text for each vector ID. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [FAISS documentation](https://faiss.ai/)

At a financial services company such as Fidelity, the same pattern could help analysts locate fees, expenses, and clauses in public fund prospectuses before they check the original table or policy. Fidelity's educational material, for example, points readers to prospectus fee tables for shareholder charges. An internal deployment would need document access controls, approved data handling, versioned sources, and a review process. FinAssist AI demonstrates a document lookup and verification workflow with fictional data. [Fidelity's mutual fund fees and expenses guide](https://www.fidelity.com/learning-center/investment-products/mutual-funds/fees-expenses)
