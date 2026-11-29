# PDF RAG Pipeline

[rag.py](./rag.py) downloads a sample Python-functions PDF, splits it into overlapping text chunks, embeds the chunks, and stores them in Chroma. A retriever selects relevant chunks for a Groq chat model, which answers the configured question.

## Run

Install the project dependencies from [requirements.txt](../requirements.txt), then set `GROQ_API_KEY` in your environment or a `.env` file. From the project root, run:

```bash
python RAG/rag.py
```

The app downloads `python_function.pdf` and creates the `vector_db` index once in the current working directory, then opens a Gradio chat UI. Chunk size is 2,000 characters with 400 characters of overlap; the example question is set in `rag.py`.

## Flow

```mermaid
flowchart LR
    A[PDF URL] --> B[Download PDF]
    B --> C[Load and split into chunks]
    C --> D[Create embeddings]
    D --> E[(Chroma vector store)]
    E --> F[Retriever]
    G[Question] --> H[Groq QA chain]
    F --> H
    H --> I[Answer]
```

### Step descriptions

- **Download:** `download_pdf()` fetches the PDF and saves it locally.
- **Load and split:** `split_pdf()` extracts the PDF text and divides it into 2,000-character chunks with 400 characters of overlap.
- **Embed and store:** `create_vector_store()` uses Hugging Face embeddings to create vectors and stores them in Chroma's `vector_db`.
- **Retrieve:** `PDFRAGPipeline.answer()` gets a retriever from `vector_store.as_retriever()` to find chunks relevant to the question.
- **Answer:** `create_qa_chain()` configures the Groq QA chain; `PDFRAGPipeline.answer()` passes it the question and retrieved context.

`main()` initializes the pipeline and launches Gradio. Each chat turn calls `PDFRAGPipeline.answer()`, which includes previous turns as context for follow-up questions.

## Local PDF variant

[rag_1.py](./rag_1.py) uses the included `human-body-systems.pdf` instead of downloading a PDF. Run it from the project root with `python RAG/rag_1.py`; its Chroma index is stored separately in `RAG/vector_db_human_body_systems`.
