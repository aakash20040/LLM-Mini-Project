import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()

st.set_page_config(page_title="Chat with PDF", page_icon="📄")
st.title("Chat with PDF")
st.write("Upload a PDF and ask a question. Answers include the source page number.")


def make_vector_store(pdf_bytes: bytes) -> FAISS:
    """Load the uploaded PDF, split its pages, and index chunks with FAISS."""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as pdf_file:
            pdf_file.write(pdf_bytes)
            temp_path = pdf_file.name

        pages = PyPDFLoader(temp_path).load()
        if not pages or not any(page.page_content.strip() for page in pages):
            raise ValueError("This PDF contains no extractable text.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            add_start_index=True,
        )
        chunks = splitter.split_documents(pages)
        if not chunks:
            raise ValueError("No text chunks could be created from this PDF.")

        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        return FAISS.from_documents(chunks, embeddings)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def answer_question(question: str, vector_store: FAISS) -> tuple[str, list]:
    matches = vector_store.similarity_search(question, k=3)
    context_parts = []
    for document in matches:
        page_number = int(document.metadata.get("page", 0)) + 1
        context_parts.append(f"[Page {page_number}]\n{document.page_content}")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the user's question using only the supplied PDF excerpts. "
                "Cite supporting information with its page label, such as [Page 2]. "
                "If the excerpts do not contain the answer, say you could not find it in the PDF. "
                "Do not guess.",
            ),
            ("human", "PDF excerpts:\n{context}\n\nQuestion: {question}"),
        ]
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    response = (prompt | llm).invoke(
        {"context": "\n\n---\n\n".join(context_parts), "question": question}
    )
    return response.content, matches


if not os.getenv("OPENAI_API_KEY"):
    st.info("Set OPENAI_API_KEY in a .env file before uploading a PDF.")

uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_pdf is not None:
    current_signature = (uploaded_pdf.name, uploaded_pdf.size)
    if st.session_state.get("pdf_signature") != current_signature:
        st.session_state.pop("vector_store", None)
        st.session_state.pop("messages", None)

    if st.button("Process PDF", type="primary", disabled=not bool(os.getenv("OPENAI_API_KEY"))):
        try:
            with st.spinner("Reading and indexing the PDF…"):
                st.session_state.vector_store = make_vector_store(uploaded_pdf.getvalue())
                st.session_state.pdf_signature = current_signature
                st.session_state.messages = []
            st.success(f"{uploaded_pdf.name} is ready for questions.")
        except Exception as error:
            st.error(f"Could not process this PDF: {error}")

if st.session_state.get("vector_store"):
    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Source pages"):
                    for index, source in enumerate(message["sources"], start=1):
                        page_number = int(source.metadata.get("page", 0)) + 1
                        st.markdown(f"**Page {page_number}**")
                        st.caption(source.page_content[:700])

    question = st.chat_input("Ask a question about this PDF")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Finding the relevant pages…"):
                    answer, sources = answer_question(question, st.session_state.vector_store)
                st.markdown(answer)
                with st.expander("Source pages"):
                    for source in sources:
                        page_number = int(source.metadata.get("page", 0)) + 1
                        st.markdown(f"**Page {page_number}**")
                        st.caption(source.page_content[:700])
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as error:
                st.error(f"Could not answer this question: {error}")
