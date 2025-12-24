from RAG_layer.data_ingestion import load_all_data
from RAG_layer.embeddings import EmbeddingPipeline
from RAG_layer.vectordb import FaissVectorStore


DATA_DIR="./RAG_layer/data"


if __name__ == "__main__":
    print("Starting main ingestion pipeline...")

    # Ingest data from various sources
    all_documents=load_all_data(DATA_DIR)
    
#     # Split documents into chunks
#     embedding_pipeline = EmbeddingPipeline()
#     chunks=embedding_pipeline.chunk_documents(all_documents)

#     ### Convert the text to embeddings
#     embeddings=embedding_pipeline.generate_embeddings(chunks)
    
    store = FaissVectorStore("faiss_store")
    store.build_from_documents(all_documents)
    store.load()
    print(store.query("What is the address of the property", top_k=3))




