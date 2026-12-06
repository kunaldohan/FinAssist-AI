"""Run FinAssist AI with Streamlit and connect the five tabs to their Python functions."""

import os
from pathlib import Path

import streamlit as st

from evaluation import METHODS, evaluate_retrieval, load_embedding_model
from finance import CALCULATIONS, COMPARISON_FIELDS, COMPARISON_VALUES, MISSING, RISK_FIELDS, calculate, find_clauses
from gemini import gemini_error_message, generate_answer, route_question
from retrieval import chunk_pages, extract_text, retrieve_chunks


@st.cache_resource
def embedding_model():
    """Keep one loaded MiniLM model on the app host for search and evaluation."""
    # Only the model is cached. Search inputs, document vectors, and API keys stay out of this cache.
    return load_embedding_model()


def document_sources(uploads, use_sample):
    """Return a mapping of unique display names to uploaded files or the sample path."""
    sources = {}
    for upload in uploads:
        name = upload.name
        copy_number = 2
        # Two files can have the same original name, so give each a distinct citation label.
        while name in sources:
            name = f"{upload.name} ({copy_number})"
            copy_number += 1
        sources[name] = upload
    if not sources and use_sample:
        sources["sample_policy.pdf"] = Path(__file__).with_name("sample_policy.pdf")
    return sources


def read_document(sources, name):
    """Return a document's page text, or show a message and return an empty list."""
    try:
        pages = extract_text(sources[name])
    except Exception:
        # Keep PDF parser errors and file details out of the interface.
        st.warning(f"Could not read {name}. Try a valid, unlocked PDF.")
        return []
    if not any(page.strip() for page in pages):
        st.info(f"{name} has no extractable text. Try a text-based PDF.")
        return []
    return pages


def show_answer(sources, question, method, size, overlap, api_key, use_gemini):
    """Retrieve across readable PDFs and optionally explain the matches with Gemini."""
    if not sources:
        st.info("Upload a PDF or enable the sample policy.")
        return

    chunks = []
    for name in sources:
        pages = read_document(sources, name)
        chunks.extend(chunk_pages(pages, size, overlap, name))
    if not chunks:
        return

    # Keyword search needs only scikit-learn. A failed semantic search can still show keyword evidence.
    if method == "Keyword":
        matches = retrieve_chunks(chunks, question)
    else:
        try:
            with st.spinner("Scoring passages with MiniLM…"):
                matches = retrieve_chunks(chunks, question, method, embedding_model())
        except Exception:
            st.warning("MiniLM is unavailable. Showing Keyword search results.")
            matches = retrieve_chunks(chunks, question)

    if not matches:
        st.info("No matching text found. Try rephrasing the question or using words from the PDF.")
        return

    if use_gemini and not api_key:
        st.warning("Enter a Gemini API key to generate an answer. Local excerpts are below.")
    elif use_gemini:
        try:
            with st.spinner("Generating an answer from the excerpts…"):
                answer = generate_answer(api_key, question, matches)
        except Exception as error:
            st.error(gemini_error_message(error))
        else:
            if answer:
                st.subheader("Gemini answer")
                st.text(answer)  # Plain text prevents model output from loading embedded web content.
                st.caption("Verify generated claims and citations against the PDF excerpts.")
            else:
                st.info("Gemini returned no answer. Check the excerpts below.")

    # These citations come directly from the PDFs, even after an API failure.
    st.subheader("Retrieved PDF excerpts")
    for name, page, text in matches:
        st.text(f"{name} · Page {page}\n{text}")


def show_comparison(sources, left, right):
    """Display two documents' original metric excerpts in a side-by-side table."""
    if not left or not right or left == right:
        st.info("Upload and select two different PDFs to compare them.")
        return
    left_pages = read_document(sources, left)
    right_pages = read_document(sources, right)
    if not left_pages or not right_pages:
        return

    first = find_clauses(left_pages, COMPARISON_FIELDS, COMPARISON_VALUES)
    second = find_clauses(right_pages, COMPARISON_FIELDS, COMPARISON_VALUES)
    heading = st.columns([1, 2, 2])
    heading[0].text("Metric")
    heading[1].text(left)
    heading[2].text(right)

    # Use plain-text cells to show quoted financial figures and their surrounding terms safely.
    for metric in COMPARISON_FIELDS:
        columns = st.columns([1, 2, 2])
        columns[0].text(metric)
        for column, findings in zip(columns[1:], (first, second)):
            quotes = [f"Page {page} · {quote}" for page, quote in findings[metric]]
            column.text("\n\n".join(quotes) or MISSING)
    st.caption("Check return periods, fee definitions, and share classes in the original PDFs.")


def show_risks(sources, names):
    """Show risk and clause evidence for the chosen document names."""
    if not names:
        st.info("Upload a PDF or enable the sample policy.")
        return
    st.caption("Verify any findings in the original PDF. This scan does not provide financial or legal conclusions.")
    for name in names:
        pages = read_document(sources, name)
        if not pages:
            continue
        st.text(name)
        findings = find_clauses(pages, RISK_FIELDS)
        # Every category shows its matching quotes or an explicit missing-information marker.
        for clause, matches in findings.items():
            st.markdown(f"**{clause}**")
            quotes = [f"Page {page} · {quote}" for page, quote in matches]
            st.text("\n\n".join(quotes) or MISSING)


def show_calculation(operation, inputs, show_inputs=False):
    """Run the validated Python calculation and display the result or a short message."""
    try:
        value, unit = calculate(operation, inputs)
    except ValueError as error:
        st.warning(str(error))
        return
    if show_inputs:
        # Let the user verify the numbers Gemini took from the question.
        st.write(operation)
        st.json(inputs)
    st.text(f"{value:,.6g}{unit}" if unit == "%" else f"{value:,.6g} {unit}")


def compare_selectors(names, key):
    """Return the two selected document names, with different defaults when possible."""
    if len(names) < 2:
        return None, None
    columns = st.columns(2)
    left = columns[0].selectbox("First PDF", names, key=f"{key}_first")
    right = columns[1].selectbox("Second PDF", names, index=1, key=f"{key}_second")
    return left, right


def main():
    """Show the Streamlit app and run only the tool submitted by the user."""
    st.set_page_config(page_title="FinAssist AI", layout="wide")
    st.title("FinAssist AI")
    st.caption("Search financial PDFs, compare terms, and review the source for each finding.")

    with st.sidebar:
        st.header("Documents and search")
        uploads = st.file_uploader("Upload financial PDFs", type="pdf", accept_multiple_files=True)
        use_sample = st.checkbox("Use the fictional sample if no PDFs are uploaded", value=True)
        # The sidebar search settings apply to direct and routed document questions.
        method = st.selectbox("Search method", METHODS, help="Hybrid combines exact terms with similarity in meaning.")
        size = st.slider("Chunk size (words)", 40, 160, 120, step=10)
        overlap = st.slider("Chunk overlap (words)", 0, size - 1, 30)
    sources = document_sources(uploads, use_sample)
    names = list(sources)

    ask_tab, compare_tab, risk_tab, calculator_tab, evaluation_tab = st.tabs(
        ["Ask AI", "Compare Documents", "Risk Analysis", "Financial Calculator", "Retrieval Evaluation"]
    )
    with ask_tab:
        mode = st.radio("Answer mode", ["Local search", "Gemini answer", "AI tool router"], horizontal=True)
        api_key = ""
        left, right = None, None
        if mode != "Local search":
            st.info("Gemini sends the question to Google. For document answers, it also sends retrieved excerpts, file names, and page numbers. Use public or fictional data.")
            api_key = st.text_input("Gemini API key", type="password").strip() or os.getenv("GEMINI_API_KEY", "").strip()
        if mode == "AI tool router":
            if len(names) == 2:
                left, right = names
            elif len(names) > 2:
                with st.expander("Select PDFs for a routed comparison"):
                    left, right = compare_selectors(names, "router")

        # A form lets the user compose a question before any search or API call happens.
        with st.form("ask"):
            question = st.text_input("Ask a question", max_chars=1500, placeholder="What is the minimum investment amount?")
            submitted = st.form_submit_button("Search / answer", type="primary")
        if submitted:
            run_question(sources, question.strip(), mode, api_key, method, size, overlap, left, right)

    # These tabs call the same local tools used by the router, without any API request.
    with compare_tab:
        left, right = compare_selectors(names, "compare")
        if left is None:
            st.info("Upload two financial PDFs to compare their fees, returns, and restrictions.")
        elif st.button("Compare selected PDFs"):
            show_comparison(sources, left, right)

    with risk_tab:
        if sources:
            name = st.selectbox("PDF to review", names)
            if st.button("Find risks and clauses"):
                show_risks(sources, [name])
        else:
            st.info("Upload a PDF or enable the sample policy.")

    with calculator_tab:
        operation = st.selectbox("Calculation", list(CALCULATIONS))
        _, fields, _ = CALCULATIONS[operation]
        inputs = {}
        # Each form shows just the fields required by the chosen formula.
        with st.form(f"calculator_{operation}"):
            for field in fields:
                label = field.replace("_", " ").capitalize()
                if field == "annual_rate":
                    label += " (%)"
                inputs[field] = st.number_input(label, value=None, step=1 if field == "periods_per_year" else 0.01)
            if st.form_submit_button("Calculate"):
                show_calculation(operation, inputs)

    with evaluation_tab:
        st.write("Hit Rate@3 is the share of fictional questions whose expected passage appears among the first three results.")
        # The evaluation collection is independent of the uploaded PDFs.
        if st.button("Run retrieval evaluation"):
            try:
                with st.spinner("Running the same questions through all three search methods…"):
                    scores, details = evaluate_retrieval(embedding_model())
            except Exception:
                st.error("MiniLM is unavailable. Connect to the internet for the first model download and try again.")
            else:
                st.table(scores)
                st.dataframe(details, hide_index=True)


def run_question(sources, question, mode, api_key, method, size, overlap, left, right):
    """Handle an Ask AI submission and dispatch at most one allowlisted local tool."""
    if not question:
        st.info("Enter a question first.")
        return
    if mode != "AI tool router":
        show_answer(sources, question, method, size, overlap, api_key, mode == "Gemini answer")
        return
    if not api_key:
        st.warning("Enter a Gemini API key to use the router, or use the tabs directly.")
        return

    try:
        with st.spinner("Choosing a tool…"):
            tool, operation, inputs = route_question(api_key, question)
    except ValueError:
        st.error("Gemini returned an invalid tool choice. Rephrase the question or use the tabs directly.")
        return
    except Exception as error:
        st.error(gemini_error_message(error))
        return

    # Explicit branches let the model choose a supported task without executing its output as code.
    st.caption(f"Selected tool · {tool}")
    if tool == "Financial calculation":
        show_calculation(operation, inputs, show_inputs=True)
    elif tool == "Document comparison":
        show_comparison(sources, left, right)
    elif tool == "Risk analysis":
        show_risks(sources, list(sources))
    elif tool == "Question answering":
        show_answer(sources, question, method, size, overlap, api_key, use_gemini=True)


if __name__ == "__main__":
    main()
