# rag_setup.py
import os
from dotenv import load_dotenv

load_dotenv()

from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
from langchain.vectorstores import Milvus
from langchain.document_loaders import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ----------------------------
# Config from .env
# ----------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
USE_OPENAI_LLM = os.getenv("USE_OPENAI_LLM", "false").lower() == "true"
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_collection")

# ----------------------------
# Connect to Milvus
# ----------------------------
connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)

DIM = 384  # default for all-MiniLM-L6-v2

# Drop old collection if exists
if COLLECTION_NAME in utility.list_collections():
    Collection(COLLECTION_NAME).drop()

# Schema with text field
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=DIM),
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535)
]
schema = CollectionSchema(fields, description="RAG embeddings")
collection = Collection(name=COLLECTION_NAME, schema=schema)

# Create index & load
index_params = {
    "index_type": "IVF_FLAT",
    "params": {"nlist": 128},
    "metric_type": "L2"
}
collection.create_index(field_name="vector", index_params=index_params)
collection.load()

# ----------------------------
# Load CSV documents and split
# ----------------------------
def load_rag_documents(filepath):
    loader = CSVLoader(file_path=filepath, encoding="utf-8")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return text_splitter.split_documents(docs)

# ----------------------------
# Initialize embeddings
# ----------------------------
try:
    if EMBEDDING_MODEL == "openai":
        from langchain.embeddings import OpenAIEmbeddings
        embeddings = OpenAIEmbeddings()
        print("✅ Using OpenAI embeddings")
    else:
        from langchain.embeddings import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        print(f"✅ Using HuggingFace embeddings: {EMBEDDING_MODEL}")
except Exception as e:
    raise RuntimeError(f"❌ Failed to initialize embeddings: {e}")

vectorstore = Milvus(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    #connection_args={"alias": "default"}
)

# ----------------------------
# Add documents with external IDs
# ----------------------------
def add_docs_with_ids(vectorstore: Milvus, docs, start_id: int = 1, batch_size: int = 256):
    total_docs = len(docs)
    current = start_id
    col = vectorstore.col  # direct collection handle

    for i in range(0, total_docs, batch_size):
        batch = docs[i:i+batch_size]
        ids = [int(x) for x in range(current, current + len(batch))]
        texts = [d.page_content if hasattr(d, "page_content") else str(d) for d in batch]
        embs = vectorstore.embedding_func.embed_documents(texts)

        insert_data = [ids, embs, texts]  # match schema
        col.insert(insert_data)
        current += len(batch)

# ----------------------------
# LLM setup for QA
# ----------------------------
if USE_OPENAI_LLM:
    from langchain.chat_models import ChatOpenAI
    from langchain.chains import RetrievalQA
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    print("✅ Using OpenAI LLM for QA")
else:
    from transformers import pipeline
    from langchain.llms import HuggingFacePipeline
    from langchain.chains import RetrievalQA

    model_id = "declare-lab/flan-alpaca-large"  # pick a small model for quick testing
    pipe = pipeline("text-generation", model=model_id, max_new_tokens=256, device=0)
    llm = HuggingFacePipeline(pipeline=pipe)
    print(f"✅ Using local HuggingFace model for QA: {model_id}")

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever()
)
