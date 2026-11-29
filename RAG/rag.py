import os
from pathlib import Path

import gradio as gr
import requests
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_groq import ChatGroq
from langchain_text_splitters import CharacterTextSplitter

PDF_URL = (
    "https://web.stanford.edu/class/archive/cs/cs106ap/cs106ap.1198/"
    "lectures/6-PythonFunctions/6-Python_Functions.pdf"
)
DEFAULT_QUERY = "Can you summarize the topics from the PDF?"
PDF_PATH = Path("python_function.pdf")
PERSIST_DIRECTORY = Path("vector_db")


# Download the source PDF and save it locally for the document loader.
def download_pdf(url: str, destination: Path) -> Path:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(response.content)
    return destination


# Extract the PDF text and split it into overlapping chunks for retrieval.
def split_pdf(pdf_path: Path) -> list[Document]:
    documents = UnstructuredPDFLoader(str(pdf_path)).load()
    splitter = CharacterTextSplitter(chunk_size=2000, chunk_overlap=400)
    return splitter.split_documents(documents)


def create_vector_store(
    documents: list[Document], persist_directory: Path
) -> Chroma:
    # Convert the text chunks to embeddings and persist them in Chroma.
    embeddings = HuggingFaceEmbeddings()
    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(persist_directory),
    )


def create_qa_chain(retriever: BaseRetriever) -> RetrievalQA:
    # Load the Groq API key and build a QA chain around the document retriever.
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Set GROQ_API_KEY in the environment or .env file.")

    llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=1)
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )


class PDFRAGPipeline:
    # Keep the PDF source and storage locations together for each pipeline run.
    def __init__(
        self,
        pdf_url: str = PDF_URL,
        pdf_path: Path = PDF_PATH,
        persist_directory: Path = PERSIST_DIRECTORY,
    ) -> None:
        self.pdf_url = pdf_url
        self.pdf_path = pdf_path
        self.persist_directory = persist_directory
        self.qa_chain: RetrievalQA | None = None

    def initialize(self) -> None:
        # Download and index the PDF once before accepting chat messages.
        pdf_path = download_pdf(self.pdf_url, self.pdf_path)
        chunks = split_pdf(pdf_path)
        if not chunks:
            raise ValueError(f"No text could be extracted from {pdf_path}.")

        print(f"Split the PDF into {len(chunks)} chunks.")
        vector_store = create_vector_store(chunks, self.persist_directory)
        self.qa_chain = create_qa_chain(vector_store.as_retriever())

    def answer(
        self, query: str, history: list[dict[str, str]] | None = None
    ) -> str:
        if self.qa_chain is None:
            raise RuntimeError("Initialize the RAG pipeline before asking questions.")

        # Include earlier turns so follow-up questions have conversational context.
        contextual_query = query
        if history:
            transcript = "\n".join(
                f"{turn['role']}: {turn['content']}" for turn in history
            )
            contextual_query = (
                f"Conversation history:\n{transcript}\n\n"
                f"Latest question: {query}"
            )

        result = self.qa_chain.invoke({"query": contextual_query})
        answer = result.get("result")
        if not isinstance(answer, str):
            raise TypeError("The QA chain did not return a text answer.")
        return answer


def main() -> None:
    pipeline = PDFRAGPipeline()
    pipeline.initialize()
    gr.ChatInterface(
        fn=pipeline.answer,
        title="PDF RAG Chat",
        description="Ask questions about the downloaded Python-functions PDF.",
        examples=[DEFAULT_QUERY],
    ).launch()


if __name__ == "__main__":
    main()
