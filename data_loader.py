from google import genai
from google.genai.types import EmbedContentConfig
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter

client = genai.Client(
    api_key = ''
)

EMBED_MODEL = "models/gemini-embedding-001"
EMBED_DIM = 3072

splitter = SentenceSplitter.from_defaults(chunk_size=1000, chunk_overlap=200)

def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks

def embed_texts(texts: list[str]) -> list[list[float]]:
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents= texts,
        config=EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
    )
    return [emb.values for emb in result.embeddings]