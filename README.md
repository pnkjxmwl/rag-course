# RAG Course Project

This repository is a phase-based implementation of a Retrieval-Augmented Generation (RAG) pipeline. It is designed as a learning project, showing how document loading, chunking, embeddings, vector storage, retrieval, prompt building, and LLM generation can be wired together.

## Project Structure

- `phase1_chunking/`
  - `document_loader.py` — load text and PDF documents.
  - `chunker.py` — split documents into chunks with overlap.
  - `test_docs/` — sample input files for testing.

- `phase2_embeddings/`
  - `embedder.py` — local and OpenAI embedding implementations.
  - `similarity_demo.py` — quick similarity search example.

- `phase3_vectordb/`
  - `vector_store.py` — vector database wrapper.
  - `main.py` — entry point for vector storage experiments.
  - `chroma_db/` — persisted Chroma database files.

- `phase4_retrieval/`
  - `retrieval_pipeline.py` — retrieval logic using embeddings and vector search.
  - `main.py` — demo for retrieval pipeline.

- `phase5_prompts/`
  - `prompt_builder.py` — builds prompts for the LLM.
  - `main.py` — prompt-related examples.

- `phase6_llm/`
  - `llm_client.py` — LLM client wrappers for Hugging Face and other backends.
  - `main.py` — LLM invocation examples.

- `rag_pipeline/`
  - `pipeline.py` — orchestrates ingestion and question answering.
  - `config.py` — central configuration.
  - `main.py` — CLI entry point for the full RAG pipeline.

## How it works

1. Documents are loaded from disk.
2. Text is split into chunks.
3. Chunks are embedded.
4. Embeddings are stored in a vector database.
5. A query retrieves the most relevant chunks.
6. The retrieved text is formatted into a prompt.
7. The prompt is sent to an LLM for generation.

## Running the pipeline

From the repository root:

```powershell
cd "c:\Projects\rag course\rag_pipeline"
python main.py
```

The CLI will ingest a sample document and then ask for questions interactively.

## Configuration

The project is configured in `rag_pipeline/config.py`. The most common settings are:

- `embedding_backend`: `local` or `openai`
- `llm_backend`: `huggingface` or `openai`
- `llm_model`: model name used for the LLM
- `chunk_size` and `chunk_overlap`
- `vector_db_path`

You can also set environment variables to override the defaults.

## Dependencies

The repository does not have a single top-level dependency file. The main phase one requirements file is:

```powershell
python -m pip install -r "phase1_chunking/requirements.txt"
```

Depending on the LLM backend and vector store, additional packages may be required.

## Notes

- This is a learning-oriented project, not a production system.
- The code is organized by phase to make each stage easier to understand.
- Adjust the `rag_pipeline/main.py` configuration and model choices before using external APIs.
