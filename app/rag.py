# app/rag.py
import os
import json
import requests
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from app.config import (
    CHROMA_HOST, CHROMA_PORT, CHROMA_DB_PATH,
    EMBEDDING_MODEL, TOP_K_RESULTS
)

# ── Embedding model (runs locally, no API needed) ─────────────────────────
embedder = SentenceTransformer(EMBEDDING_MODEL)


def get_chroma_client():
    """Connect to ChromaDB — Docker mode (HTTP) or local mode (file)."""
    try:
        client = chromadb.HttpClient(
            host=CHROMA_HOST,
            port=CHROMA_PORT,
            settings=Settings(anonymized_telemetry=False)
        )
        client.heartbeat()
        print("[RAG] Connected to ChromaDB via HTTP (Docker mode)")
        return client
    except Exception:
        print("[RAG] Falling back to local ChromaDB")
        return chromadb.PersistentClient(path=CHROMA_DB_PATH)


def get_collection(client):
    """Get or create the medical knowledge collection."""
    return client.get_or_create_collection(
        name="medical_knowledge",
        metadata={"hnsw:space": "cosine"}
    )


def fetch_pubmed_abstracts(query: str, max_results: int = 20) -> list[dict]:
    """
    Fetch real abstracts from PubMed for a given medical query.
    Uses the free NCBI E-utilities API — no key needed for basic use.
    """
    print(f"[RAG] Fetching PubMed abstracts for: '{query}'")

    # Step 1: Search for IDs
    search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    search_params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance"
    }
    search_resp = requests.get(search_url, params=search_params, timeout=10)
    ids = search_resp.json().get("esearchresult", {}).get("idlist", [])

    if not ids:
        print("[RAG] No PubMed results found.")
        return []

    # Step 2: Fetch abstracts for those IDs
    fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    fetch_params = {
        "db": "pubmed",
        "id": ",".join(ids),
        "rettype": "abstract",
        "retmode": "text"
    }
    fetch_resp = requests.get(fetch_url, params=fetch_params, timeout=15)
    raw_text = fetch_resp.text

    # Step 3: Split into individual abstracts
    abstracts = []
    chunks = raw_text.strip().split("\n\n\n")
    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        if len(chunk) > 100:
            abstracts.append({
                "id": f"pubmed_{ids[i] if i < len(ids) else i}",
                "text": chunk[:2000],
                "source": f"PubMed:{ids[i] if i < len(ids) else 'unknown'}"
            })

    print(f"[RAG] Fetched {len(abstracts)} abstracts from PubMed")
    return abstracts


def index_medical_knowledge(topics: list[str] = None):
    """
    Index PubMed abstracts for a list of medical topics into ChromaDB.
    Call this once to populate the knowledge base.
    """
    if topics is None:
        topics = [
            "pneumonia diagnosis symptoms treatment",
            "heart failure clinical presentation",
            "diabetes mellitus type 2 diagnosis",
            "pulmonary embolism symptoms diagnosis",
            "sepsis criteria treatment guidelines",
            "acute myocardial infarction diagnosis",
            "stroke symptoms differential diagnosis",
            "kidney failure acute chronic symptoms",
            "liver disease hepatitis diagnosis",
            "hypertension management guidelines"
        ]

    client = get_chroma_client()
    collection = get_collection(client)

    existing = collection.count()
    if existing > 0:
        print(f"[RAG] Knowledge base already has {existing} documents. Skipping indexing.")
        return

    all_docs = []
    for topic in topics:
        abstracts = fetch_pubmed_abstracts(topic, max_results=15)
        all_docs.extend(abstracts)

    if not all_docs:
        print("[RAG] No documents to index.")
        return

    # Deduplicate by ID
    seen_ids = set()
    unique_docs = []
    for doc in all_docs:
        if doc["id"] not in seen_ids:
            seen_ids.add(doc["id"])
            unique_docs.append(doc)

    print(f"[RAG] Embedding {len(unique_docs)} documents...")
    texts = [d["text"] for d in unique_docs]
    embeddings = embedder.encode(texts, show_progress_bar=True).tolist()

    # Batch insert into ChromaDB
    batch_size = 50
    for i in range(0, len(unique_docs), batch_size):
        batch = unique_docs[i:i + batch_size]
        collection.add(
            ids=[d["id"] for d in batch],
            embeddings=embeddings[i:i + batch_size],
            documents=[d["text"] for d in batch],
            metadatas=[{"source": d["source"]} for d in batch]
        )

    print(f"[RAG] Successfully indexed {len(unique_docs)} documents into ChromaDB")


def retrieve_evidence(query: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
    """
    Given a patient case query, retrieve the most relevant
    medical abstracts from ChromaDB using semantic search.
    """
    client = get_chroma_client()
    collection = get_collection(client)

    if collection.count() == 0:
        print("[RAG] Knowledge base is empty — running indexing first...")
        index_medical_knowledge()

    # Embed the query
    query_embedding = embedder.encode([query]).tolist()

    # Semantic search
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    evidence = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, distances):
        relevance_score = round(1 - dist, 3)  # cosine distance → similarity
        evidence.append({
            "text": doc[:500],   # trim for LLM context window
            "source": meta.get("source", "Unknown"),
            "relevance": relevance_score
        })

    print(f"[RAG] Retrieved {len(evidence)} relevant documents")
    return evidence