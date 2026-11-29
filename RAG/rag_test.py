# This code not modularized yet, but it demonstrates how to use the Groq LLM with LangChain to perform question answering on a PDF document. It downloads a PDF, splits it into chunks, embeds those chunks, and then uses a Groq model to answer questions based on the content of the PDF.
import os
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
import os
import requests
from dotenv import load_dotenv

# Load environment variables, including the Groq API key, from the .env file.
load_dotenv()
groq_api_key=os.getenv("GROQ_API_KEY")


# Download the source PDF so the document loader can process it locally.
url = "https://web.stanford.edu/class/archive/cs/cs106ap/cs106ap.1198/lectures/6-PythonFunctions/6-Python_Functions.pdf"
response = requests.get(url) 

with open("python_function.pdf","wb") as f:
    f.write(response.content)

# Load the PDF and divide its contents into overlapping chunks for retrieval.
loader  =  UnstructuredFileLoader("python_function.pdf")

documents = loader.load()
# print(f"Loaded {len(documents)} documents.")

text_splitter = CharacterTextSplitter(chunk_size= 2000,chunk_overlap=400)

texts = text_splitter.split_documents(documents)
print(len(texts))


# Embed each chunk and store the vectors in Chroma for similarity search.
persist_directory = 'vector_db'


embeddings = HuggingFaceEmbeddings()

vectordb = Chroma.from_documents(
    documents=texts,
    embedding=embeddings,
    persist_directory=persist_directory
)


# Expose the vector store as a retriever for the question-answering chain.
retriver = vectordb.as_retriever()


# Configure the Groq language model and connect it to the retriever.
llm = ChatGroq(model="qwen/qwen3.8-27b",
               temperature=1)

qa_chain = RetrievalQA.from_chain_type(llm=llm,
                                       chain_type="stuff",
                                       retriever=retriver,
                                       return_source_documents=True)


# Ask a question; RetrievalQA uses relevant PDF chunks as model context.
query = "can you summarize topic from the pdf"
response = qa_chain.invoke({"query":query})     
print(response["result"])


