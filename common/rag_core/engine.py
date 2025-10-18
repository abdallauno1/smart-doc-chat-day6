
# (same engine as Day 4) - trimmed for brevity in this file
# Full version included previously in Day 4/5; functions used by services are identical.
import os, io
from typing import List, Tuple
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from pypdf import PdfReader

DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
DEFAULT_CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
PERSIST_DIR = os.getenv("PERSIST_DIR", "/data/chroma")

def get_embeddings(provider: str):
    provider = (provider or "openai").lower()
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is not set; set it or use provider='local'.")
        return OpenAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL)
    if provider == "local":
        model_name = os.getenv("HF_EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        return HuggingFaceEmbeddings(model_name=model_name)
    raise ValueError(f"Unknown embeddings provider: {provider}")

def get_llm(provider: str):
    if (provider or "openai").lower() == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is not set; set it or use provider='local'.")
        return ChatOpenAI(model=DEFAULT_CHAT_MODEL, temperature=0)
    return None

def get_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", " ", ""]
    )

PROMPT = PromptTemplate.from_template(
    """You are a helpful software assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say you don't know.
Be concise and factual.

Question: {question}

Context:
{context}

Answer:"""
)

def vs(namespace: str, provider: str) -> Chroma:
    os.makedirs(PERSIST_DIR, exist_ok=True)
    return Chroma(collection_name=namespace, embedding_function=get_embeddings(provider), persist_directory=PERSIST_DIR)

def split_texts(texts: List[str]) -> List[Document]:
    docs = [Document(page_content=t) for t in texts if t and t.strip()]
    return get_splitter().split_documents(docs) if docs else []

def ingest_texts(namespace: str, texts: List[str], provider: str = "openai") -> int:
    chunks = split_texts(texts)
    if not chunks: return 0
    store = vs(namespace, provider)
    store.add_documents(chunks); store.persist()
    return len(chunks)

def ingest_file(namespace: str, file_bytes: bytes, filename: str, provider: str = "openai") -> int:
    if not file_bytes: raise ValueError("Empty file.")
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        pdf = PdfReader(io.BytesIO(file_bytes))
        texts = [(p.extract_text() or "") for p in pdf.pages]
    elif name.endswith(".txt") or not name:
        texts = [file_bytes.decode("utf-8", errors="ignore")]
    else:
        raise ValueError("Unsupported file; only PDF/TXT allowed.")
    return ingest_texts(namespace, texts, provider)

def retrieve(namespace: str, question: str, top_k: int, provider: str = "openai"):
    store = vs(namespace, provider)
    try: return store.similarity_search(question, k=max(1, top_k))
    except Exception: return []

def answer(namespace: str, question: str, top_k: int = 4, provider: str = "openai") -> Tuple[str, list]:
    docs = retrieve(namespace, question, top_k, provider)
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    llm = get_llm(provider)
    if llm is None:
        best = docs[0].page_content if docs else "No relevant context found."
        return best, [d.page_content[:280] for d in docs]
    try:
        chain = PROMPT | llm | StrOutputParser()
        out = chain.invoke({"question": question, "context": context})
        return out, [d.page_content[:280] for d in docs]
    except Exception:
        best = docs[0].page_content if docs else "No relevant context found."
        return best, [d.page_content[:280] for d in docs]

def count(namespace: str, provider: str = "openai") -> int:
    try: return vs(namespace, provider)._collection.count()
    except Exception: return 0
