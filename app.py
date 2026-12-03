import os
import streamlit as st
from pathlib import Path
from gemini_answer import generate_answer, DEFAULT_MODEL
from retrieval import read_pdf, SearchIndex

st.set_page_config(page_title='FinAssist AI', page_icon='📄')
st.title('FinAssist AI')
st.caption('Ask questions about public financial documents.')
st.warning('Use public or fictional documents only. In API mode, retrieved text is sent to Google Gemini; free-tier data may be used to improve Google products. Not financial advice.')
mode = st.sidebar.radio('Answer mode', ['Local search (no API)', 'AI answer (Gemini API)'])
key = ''
if mode == 'AI answer (Gemini API)':
    key = st.sidebar.text_input('Gemini API key', type='password') or os.getenv('GEMINI_API_KEY', '')
    model = st.sidebar.text_input('Model', value=DEFAULT_MODEL)
    st.sidebar.caption('Use an eligible free-tier project. Do not enable billing if you want to avoid charges.')
    st.sidebar.markdown('[Get a Gemini API key](https://aistudio.google.com/api-keys)')

uploaded = st.file_uploader('Upload a text-based PDF', type='pdf')
use_demo = st.checkbox('Use fictional sample policy', value=True)
question = st.text_input('Question', placeholder='What is the minimum investment amount?')
if st.button('Search / answer', type='primary'):
    if not question.strip():
        st.info('Enter a question first.')
    elif not uploaded and not use_demo:
        st.info('Upload a PDF or enable the sample policy.')
    else:
        try:
            source = uploaded if uploaded else Path(__file__).with_name('sample_policy.pdf')
            hits = SearchIndex(read_pdf(source)).search(question)
            if not hits:
                st.info('No matching text found. Try different words.')
            else:
                if mode == 'AI answer (Gemini API)':
                    if not key:
                        st.error('Enter an API key, or use local search mode.')
                    else:
                        try:
                            with st.spinner('Generating answer...'):
                                answer = generate_answer(key, model, question, hits)
                            st.subheader('AI answer')
                            st.write(answer)
                        except Exception as exc:
                            if getattr(exc, 'code', None) == 429:
                                st.error('Gemini quota or rate limit reached. Use local search or try again later.')
                            else:
                                st.error(f'Gemini request failed ({type(exc).__name__}). Check your key, model access and connection.')
                        st.caption('Verify the generated answer against the excerpts below.')
                st.subheader('Retrieved source excerpts')
                for page, text, score in hits:
                    with st.expander(f'Page {page} · similarity {score:.2f}', expanded=True):
                        st.write(text)
        except Exception as exc:
            st.error(f'Unable to complete request ({type(exc).__name__}). Check the PDF, API settings or connection.')
