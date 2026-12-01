import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# If this model name stops working, pick a current one at
# https://console.groq.com/docs/models
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 PDF Question-Answering Chatbot")

chunk_size = st.sidebar.slider("Chunk size", 300, 2000, 1000, 100)
chunk_overlap = st.sidebar.slider("Chunk overlap", 0, 400, 150, 50)
top_k = st.sidebar.slider("Chunks retrieved (k)", 1, 8, 4)


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def build_index(files):
    docs = []
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.read())
            path = tmp.name
        pages = PyPDFLoader(path).load()
        for p in pages:
            p.metadata["source_name"] = f.name
        docs.extend(pages)
        os.remove(path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise ValueError("No text found. The PDF may be scanned (needs OCR).")
    return FAISS.from_documents(chunks, get_embeddings()), len(docs), len(chunks)


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer the question using ONLY the "
            "context below. If the answer is not in the context, say you "
            "don't know. Keep the answer clear and concise.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

files = st.sidebar.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
if st.sidebar.button("Process PDFs") and files:
    try:
        with st.spinner("Indexing documents..."):
            vs, n_pages, n_chunks = build_index(files)
        st.session_state.vs = vs
        st.session_state.history = []
        st.sidebar.success(f"Ready: {n_pages} pages, {n_chunks} chunks")
    except Exception as e:
        st.sidebar.error(str(e))

if "history" not in st.session_state:
    st.session_state.history = []

for role, msg in st.session_state.history:
    st.chat_message(role).write(msg)

question = st.chat_input("Ask a question about your PDFs")
if question:
    st.chat_message("user").write(question)

    if "vs" not in st.session_state:
        answer = "Please upload and process a PDF first."
    elif not os.getenv("GROQ_API_KEY"):
        answer = "GROQ_API_KEY is missing. Add it to your .env file."
    else:
        docs = st.session_state.vs.similarity_search(question, k=top_k)
        context = "\n\n".join(d.page_content for d in docs)
        llm = ChatGroq(model=GROQ_MODEL, temperature=0)
        try:
            answer = (prompt | llm).invoke(
                {"context": context, "question": question}
            ).content
        except Exception as e:
            answer = f"LLM error: {e}"
        else:
            cites = sorted(
                {
                    f"{d.metadata.get('source_name', 'doc')} p.{d.metadata.get('page', 0) + 1}"
                    for d in docs
                }
            )
            answer += "\n\n*Sources: " + ", ".join(cites) + "*"
            with st.expander("Retrieved chunks"):
                for i, d in enumerate(docs, 1):
                    st.markdown(f"**Chunk {i}**")
                    st.write(d.page_content)

    st.chat_message("assistant").write(answer)
    st.session_state.history += [("user", question), ("assistant", answer)]