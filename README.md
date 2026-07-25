# Rag_pipline_assessment
Edxso Voice Agent — RAG Pipeline (Task 2)

This repository contains a Retrieval-Augmented Generation (RAG) pipeline that acts as the "brain" of Edxso's Voice AI Agent. It takes a transcribed student query, retrieves the most relevant FAQ content, and constructs a grounded prompt for an LLM to answer from.

Files
File	Description
rag_pipeline.py	Core RAG pipeline: document loading, chunking, embedding, FAISS indexing, retrieval, prompt construction, and (mocked) LLM call
edxso_faq.txt	Auto-generated sample FAQ document used for the demo run (created at runtime)
Requirements
pip install sentence-transformers faiss-cpu

Python 3.9+ recommended.

How to Run
python rag_pipeline.py

This will:

Write a small sample FAQ file (edxso_faq.txt) to disk
Build the vector index from it
Run one sample query end-to-end and print the retrieved sources and generated response

To use it with your own FAQ document, replace the file path passed to build_index().

Working Flow

The pipeline follows six stages, mapping directly to the RAGPipeline class methods:

1. Load Document — load_document()

Reads the raw FAQ text file from disk. Validates that the file exists and is not empty, raising a clear error early instead of failing deep inside the embedding step.

2. Chunk Text — chunk_text()

The raw text is normalized (extra whitespace collapsed) and split into overlapping, fixed-size word chunks (default: 300 words per chunk, 50-word overlap). Overlap ensures an answer that spans a chunk boundary isn't cut in half and lost during retrieval.

3. Build Index — build_index()

Each chunk is passed through a Hugging Face sentence-transformers model (all-MiniLM-L6-v2 by default) to produce a dense vector embedding. All embeddings are loaded into a FAISS IndexFlatL2 index for fast similarity search. The chunk texts are kept in memory (self.chunks) so index positions can be mapped back to their source text.

4. Retrieve — retrieve()

At query time, the user's transcribed question is embedded with the same model, and FAISS returns the top_k nearest chunks by L2 distance, each with a relevance score.

5. Build Prompt — build_prompt()

The retrieved chunks are formatted into a numbered context block and wrapped in an instruction telling the LLM to answer only from that context, and to say it isn't sure if the answer isn't present — this is the main defense against hallucination.

6. Generate Response — call_llm() / answer_query()

The prompt is sent to an LLM. In this script the call is mocked (_mock_llm_call) so the pipeline can be tested with no API key or network access — swap this method for a real call to OpenAI, Anthropic, or a self-hosted vLLM endpoint without touching any retrieval code. answer_query() ties all five stages together behind a single function and wraps everything in a try/except so a bad query or a failed LLM call degrades to a safe error message instead of crashing the voice pipeline.

End-to-End Flow Diagram
User speech
   │
   ▼
ASR transcript (from Task 1 pipeline)
   │
   ▼
answer_query(query)
   │
   ├─► retrieve(query)          → embed query → FAISS search → top-k chunks
   │
   ├─► build_prompt(query, chunks) → grounded prompt with context + instructions
   │
   └─► call_llm(prompt)         → LLM response (mocked here, real API in production)
   │
   ▼
Response text ──► TTS (Task 1 pipeline) ──► spoken answer to student
Swapping in a Real LLM

Replace _mock_llm_call with an actual API call, for example:

python
from anthropic import Anthropic

client = Anthropic()

def _mock_llm_call(self, prompt):
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text

No other part of the pipeline needs to change — retrieval, chunking, and prompt construction are fully decoupled from the generation step.

Error Handling Summary
Missing FAQ file → FileNotFoundError
Empty FAQ file → ValueError
Retrieval called before build_index() → RuntimeError
Empty query string → ValueError
LLM call failure → caught and returned as a safe fallback message instead of raising
Extending This for Production
Swap IndexFlatL2 for IndexIVFFlat or a managed store (ChromaDB/Pinecone) as the FAQ corpus grows beyond a few thousand chunks
Add metadata (course ID, category) to each chunk for filtered retrieval
Add a faithfulness/groundedness check on the response before sending it to TTS (see Task 4 of the assignment for the monitoring strategy)
