import os
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_groq import ChatGroq
from langchain_text_splitters import CharacterTextSplitter

DEFAULT_QUERY = "Can you summarize the human body systems?"
PDF_PATH = Path(__file__).with_name("human-body-systems.pdf")
PERSIST_DIRECTORY = Path(__file__).with_name("vector_db_human_body_systems")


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
        pdf_path: Path = PDF_PATH,
        persist_directory: Path = PERSIST_DIRECTORY,
    ) -> None:
        self.pdf_path = pdf_path
        self.persist_directory = persist_directory
        self.qa_chain: RetrievalQA | None = None

    def initialize(self) -> None:
        # Index the local PDF once before accepting chat messages.
        if not self.pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

        chunks = split_pdf(self.pdf_path)
        if not chunks:
            raise ValueError(f"No text could be extracted from {self.pdf_path}.")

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
        description="Ask questions about the local human body systems PDF.",
        examples=[DEFAULT_QUERY],
    ).launch()


if __name__ == "__main__":
    main()
