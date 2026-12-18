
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
from langchain_text_splitters import CharacterTextSplitter,RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from transformers import AutoTokenizer
from langchain_text_splitters import TokenTextSplitter

DEFAULT_QUERY = "Can you summarize this book?"
PDF_PATH = Path(__file__).with_name("YourLifeForever.pdf")
PERSIST_DIRECTORY = Path(__file__).with_name("YourLifeForever")


# SECTION BASED CHUNKING

EMBEDDING = HuggingFaceEmbeddings()


def section_based_chunking(pdf_path: Path) -> list[Document]:
    documents = UnstructuredPDFLoader(str(pdf_path)).load()

   # Extract PDF elements with their document categories.
    loader = UnstructuredPDFLoader(str(pdf_path), mode="elements")

    elements = loader.load()

    sections = []
    current_title = 'Introduction'
    current_content = []

    for element in elements:
        content = element.page_content.strip()
        category = element.metadata.get("category","")

        if not content:
            continue

        # Detect section headings
        if category == "Title":
            if current_content:
                sections.append(
                    Document(
                        page_content="\n".join(current_content),
                        metadata={"section": current_title},
                    )
                )

            current_title = content
            current_content = [content]
        else:
            current_content.append(content)


        # Store the final section.
        if current_content:
            sections.append(
                Document(
                    page_content="\n".join(current_content),
                    metadata={"section": current_title},
                )
            )
        # split large sections while retaining section metadata.
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " "],
            chunk_size=2000,
            chunk_overlap=0,
        )

    return splitter.split_documents(documents)

# 10. Document Structure-Based Chunking.
# Preserves document elements such as titles, headings,
# paragraphs and tables as individual chunks.

def document_structure_chunking(pdf_path: Path,) ->list[Document]:
    loader = UnstructuredPDFLoader(
        str(pdf_path),
        mode="elements",
    )

    elements = loader.load()

    structured_chunks = []
    for element in elements:
        content = element.page_content.strip()
        if not content:
            continue
        category = element.metadata.get(
            "category",
            "Unknown",
        )

        structured_chunks.append(
            Document(
                page_content=content,
                medadata={
                    **element.metadata,
                    "element_type": category,
                },
            )
        )
    return structured_chunks

# 11. Sliding Window Chunking.
# Creates fixed-size windows that move forward by a defined step size.

def sliding_window_chunking(
        documents: list[Document],
)-> list[Document]:
    chunks = []
    window_size = 2000
    step_size = 1000

    for document in documents:
        text = document.page_content
        for start in range(0,len(text),step_size):
            chunk_text = text[start:start + window_size]
            if chunk_text.strip():
                chunks.append(
                    Document(
                        page_content=chunk_text,
                        metadata=document.metadata.copy(),
                    )
                )
    return chunks


# 12. Hierarchical Chunking.
# Creates parent chunks and smaller child chunks.
# Child chunks retain the parent ID for parent-child retrieval.

import uuid

def hierarchical_chunking(
    documents: list[Document],
) -> tuple[list[Document], list[Document]]:

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
    )

    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

    parent_chunks = parent_splitter.split_documents(documents)

    child_chunks = []

    for parent in parent_chunks:

        parent_id = str(uuid.uuid4())

        parent.metadata["parent_id"] = parent_id

        children = child_splitter.split_documents([parent])

        for child in children:
            child.metadata["parent_id"] = parent_id
            child_chunks.append(child)

    return parent_chunks, child_chunks


# 13. Metadata-aware Chunking.
# Preserves existing document metadata and adds useful
# metadata to every generated chunk.

def metadata_aware_chunking(
    documents: list[Document]
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=2000,
        chunk_overlap=200,
        add_start_index=True
    )

    # Split documents while preserving existing metadata.
    chunks = splitter.split_documents(documents)

    # Add additional metadata to each chunk.
    for index, chunk in enumerate(chunks):

        chunk.metadata["chunk_id"] = index
        chunk.metadata["source_type"] = "PDF"
        chunk.metadata["chunk_length"] = len(chunk.page_content)

        # Preserve existing section metadata if available.
        chunk.metadata["section"] = chunk.metadata.get(
            "section",
            "General"
        )

    return chunks






# Split PDF into fixed-size chunks with 400-character overlap.
def split_pdf(pdf_path: Path) -> list[Document]:
    documents = UnstructuredPDFLoader(str(pdf_path)).load()

# 1. Fixed Size Chunking with 400-character overlap.
#     splitter = CharacterTextSplitter(
#     separator="",
#     chunk_size=2000,
#     chunk_overlap=1000,
#     strip_whitespace=False,
# )

# 2. Fixed Size Chunking without overlap.
#     splitter = CharacterTextSplitter(
#     separator="",
#     chunk_size=2000,
#     chunk_overlap=0,
#     strip_whitespace=False,
# )

# 3. Sentence-Based Chunking.
# Splits text at sentence boundaries.
#     splitter = RecursiveCharacterTextSplitter(
#     separators=[". ", "? ", "! ", "\n"],
#     chunk_size=2000,
#     chunk_overlap=0,
#     keep_separator="end",
#    )

# 4. Paragraph-Based Chunking.
# Splits text at paragraph boundaries.
#     splitter = RecursiveCharacterTextSplitter(
#     separators=["\n\n", "\n", " "],
#     chunk_size=2000,
#     chunk_overlap=0,
#    )

# 5. section -Based Chunking.
#   return section_based_chunking(pdf_path)

# 6. Semantic Based chunking
    # splitter = SemanticChunker(
    #     EMBEDDING,
    #     breakpoint_threshold_type="percentile",
    # )

# 7. Recursive Character Chunking.
# Recursively splits text using a hierarchy of separators.
# First attempts paragraph boundaries, then line breaks,
# then sentence/word boundaries, and finally characters.

    # splitter = RecursiveCharacterTextSplitter(
    # separators=["\n\n", "\n", ". ", " ", ""],
    # chunk_size=2000,
    # chunk_overlap=200,
    # keep_separator=True,
    # )


# 8. Token-Based Chunking.
# a.
# Splits documents based on token count instead of character count.
# Useful for controlling LLM context-window usage.

    # splitter = TokenTextSplitter(
    # encoding_name="cl100k_base",
    # chunk_size=500,
    # chunk_overlap=100,
    # )

# b.
# Token-Based Chunking using Qwen tokenizer.
# Measures chunk size in Qwen tokens instead of characters.

    # tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    # splitter = RecursiveCharacterTextSplitter(
    # chunk_size=500,
    # chunk_overlap=100,
    # length_function=lambda text: len(
    #     tokenizer.encode(text, add_special_tokens=False)
    #  ),
    # separators=["\n\n", "\n", ". ", " ", ""],
    # )

#9. Charcter Based chunking
# Splits text into chunks based on a fixed character count.
# Does not consider sentence or paragraph boundaries.

    # splitter = CharacterTextSplitter(
    # separator="",
    # chunk_size=2000,
    # chunk_overlap=0,
    # strip_whitespace=False,
    # )


# 10.Document Structure chunking 
    #return document_structure_chunking(pdf_path)
# 11.Sliding Window Chunking 
    # return sliding_window_chunking(documents)
# 12. Hierarchical Chunking 
# 12. Hierarchical Chunking.
#    parent_chunks, child_chunks = hierarchical_chunking(documents)
#    return child_chunks
# 13. Medadata-aware Chunking 
    return metadata_aware_chunking(documents)

# 14. Agentic/Dynamic Chunking 

    #return splitter.split_documents(documents)




def create_vector_store(
    documents: list[Document], persist_directory: Path
) -> Chroma:
    # Convert text chunks to embeddings and persist them in Chroma.
    #embeddings = HuggingFaceEmbeddings()

    return Chroma.from_documents(
        documents=documents,
        embedding=EMBEDDING,
        persist_directory=str(persist_directory),
    )


def create_qa_chain(retriever: BaseRetriever) -> RetrievalQA:
    # Load Groq API key and build the QA chain.
    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Set GROQ_API_KEY in the environment or .env file.")

    llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0.5, # play with temperature for more creative or deterministic responses
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )


class PDFRAGPipeline:

    def __init__(
        self,
        pdf_path: Path = PDF_PATH,
        persist_directory: Path = PERSIST_DIRECTORY,
    ) -> None:
        self.pdf_path = pdf_path
        self.persist_directory = persist_directory
        self.qa_chain: RetrievalQA | None = None

    def initialize(self) -> None:
        # Index the local PDF before accepting chat messages.
        if not self.pdf_path.is_file():
            raise FileNotFoundError(
                f"PDF file not found: {self.pdf_path}"
            )

        chunks = split_pdf(self.pdf_path)

        if not chunks:
            raise ValueError(
                f"No text could be extracted from {self.pdf_path}."
            )

        print(f"Split the PDF into {len(chunks)} chunks.")

        vector_store = create_vector_store(
            chunks,
            self.persist_directory,
        )

        self.qa_chain = create_qa_chain(
            vector_store.as_retriever()
        )

    def answer(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:

        if self.qa_chain is None:
            raise RuntimeError(
                "Initialize the RAG pipeline before asking questions."
            )

        # Include earlier turns for conversational context.
        contextual_query = query

        if history:
            transcript = "\n".join(
                f"{turn['role']}: {turn['content']}"
                for turn in history
            )

            contextual_query = (
                f"Conversation history:\n{transcript}\n\n"
                f"Latest question: {query}"
            )

        result = self.qa_chain.invoke(
            {"query": contextual_query}
        )

        answer = result.get("result")

        if not isinstance(answer, str):
            raise TypeError(
                "The QA chain did not return a text answer."
            )

        return answer


def main() -> None:
    pipeline = PDFRAGPipeline()
    pipeline.initialize()

    gr.ChatInterface(
        fn=pipeline.answer,
        title="Your Life forever - RAG Chat",
        description="Ask questions about Your Life forever PDF.",
        examples=[DEFAULT_QUERY],
    ).launch()


if __name__ == "__main__":
    main()
