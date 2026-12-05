# Part D task 4: chunking, the ChromaDB vector store and retrieval over the policy files
# Used by src/d4_rag.py and by copilot.py

import glob
import os
import chromadb
from chromadb.utils import embedding_functions

POLICY_FOLDER = "data/policies"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"      # SentenceTransformerEmbeddingFunction (not the ONNX one)

_embedder = None
_client = None
_collections = {}


def chunk_text(text, size=400, overlap=60):
    """Cut text into chunks of at most size characters that overlap by overlap characters.

    Chunks start at 0, size - overlap, 2 * (size - overlap), ... and a start position
    is used only while start + overlap < len(text), so no chunk is made only of text
    the previous chunk already covered.
    """
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start = start + size - overlap
    return chunks


def read_policies():
    """Read the five policy files and return a dict of file name -> text."""
    policies = {}
    for path in sorted(glob.glob(os.path.join(POLICY_FOLDER, "*.txt"))):
        with open(path) as f:
            policies[os.path.basename(path)] = f.read()
    return policies


def build_collection(size=400, overlap=60):
    """Chunk the policies, embed them and store them in an in-memory Chroma collection.

    The collection uses cosine distance. Returns (collection, chunks_per_file).
    The result is kept, so asking again for the same size and overlap is instant.
    """
    global _embedder, _client
    key = (size, overlap)
    if key in _collections:
        return _collections[key]

    if _embedder is None:
        _embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
        _client = chromadb.Client()

    name = "policies_" + str(size) + "_" + str(overlap)
    collection = _client.create_collection(
        name=name,
        embedding_function=_embedder,
        configuration={"hnsw": {"space": "cosine"}},
    )

    ids = []
    documents = []
    metadatas = []
    chunks_per_file = {}
    for file_name, text in read_policies().items():
        chunks = chunk_text(text, size, overlap)
        chunks_per_file[file_name] = len(chunks)
        for i in range(len(chunks)):
            ids.append(file_name + "_" + str(i))
            documents.append(chunks[i])
            metadatas.append({"source": file_name, "chunk": i})
    collection.add(ids=ids, documents=documents, metadatas=metadatas)

    _collections[key] = (collection, chunks_per_file)
    return _collections[key]


def retrieve(query, k=3, size=400, overlap=60):
    """Return the k chunks closest to the query as a list of dicts: source, similarity, text.

    similarity is 1 - cosine distance.
    """
    collection, _ = build_collection(size, overlap)
    result = collection.query(query_texts=[query], n_results=k)
    hits = []
    for i in range(len(result["ids"][0])):
        hits.append({
            "source": result["metadatas"][0][i]["source"],
            "similarity": 1 - result["distances"][0][i],
            "text": result["documents"][0][i],
        })
    return hits
