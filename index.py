from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings


load_dotenv()

pdf_path = Path(__file__).parent / "nodejs.pdf"#take pdf path

#Load file to python program
loader = PyPDFLoader(file_path=pdf_path)
docs =loader.load()

#Chunking the docs into smaller chunks
#overlap helps to understand the context of previous chunk

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=400
)

chunks =text_splitter.split_documents(documents=docs)

#Vector Embeddings
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


#store it into the vector_db
vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    url ="http://localhost:6333",
    collection_name = "learning_rag"
)

print("Indexing of documents done.....")