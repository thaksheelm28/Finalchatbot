import streamlit as st
import hashlib

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain.prompts import PromptTemplate

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Intelligent RAG Chatbot", layout="centered")
st.title("📄 Intelligent RAG Chatbot (Document Q&A Assistant)")
st.caption("Upload a PDF and ask questions in English or Tamil")

# ---------------- UTILS ----------------
def get_file_hash(uploaded_file):
    return hashlib.md5(uploaded_file.getvalue()).hexdigest()

def load_pdf(file):
    with open("temp.pdf", "wb") as f:
        f.write(file.getvalue())
    loader = PyPDFLoader("temp.pdf")
    return loader.load()

@st.cache_resource
def build_vectorstore(_pages, file_hash):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(_pages)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectordb = FAISS.from_documents(chunks, embeddings)
    return vectordb

# ---------------- UI ----------------
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

if uploaded_file:
    file_hash = get_file_hash(uploaded_file)

    with st.spinner("Reading PDF..."):
        pages = load_pdf(uploaded_file)

    st.success(f"PDF loaded successfully! Pages: {len(pages)}")

    with st.spinner("Building vector store (FAST MODE)..."):
        vectordb = build_vectorstore(pages, file_hash)

    st.success("PDF processed successfully")

    query = st.text_input("Ask a question")

    if query:
        retriever = vectordb.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(query)

        context = "\n\n".join([d.page_content for d in docs])

        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are a strict document-based assistant.

Answer ONLY using the given context.
If the answer is not explicitly present, say:
"Answer not found in the document."

Context:
{context}

Question:
{question}

Answer:
"""
        )

        llm = ChatOllama(
            model="phi3",
            temperature=0
        )

        with st.spinner("Thinking..."):
            final_prompt = prompt.format(context=context, question=query)
            answer = llm.invoke(final_prompt)

        st.subheader("Answer")
        st.write(answer.content)

# ---------------- CACHE RESET ----------------
st.divider()
if st.button("Clear Cache (Upload New PDF)"):
    st.cache_resource.clear()
    st.rerun()
