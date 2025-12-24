from typing import List
from RAG_layer.vectordb import FaissVectorStore
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity

from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv


# class RAGRetriever:
#     """Handles query-based retrieval from the vector store"""
    
#     def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
#         """
#         Initialize the retriever
        
#         Args:
#             vector_store: Vector store containing document embeddings
#             embedding_manager: Manager for generating query embeddings
#         """
#         self.vector_store = vector_store
#         self.embedding_manager = embedding_manager

#     def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
#         """
#         Retrieve relevant documents for a query
        
#         Args:
#             query: The search query
#             top_k: Number of top results to return
#             score_threshold: Minimum similarity score threshold
            
#         Returns:
#             List of dictionaries containing retrieved documents and metadata
#         """
#         print(f"Retrieving documents for query: '{query}'")
#         print(f"Top K: {top_k}, Score threshold: {score_threshold}")
        
#         # Generate query embedding
#         query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        
#         # Search in vector store
#         try:
#             results = self.vector_store.collection.query(
#                 query_embeddings=[query_embedding.tolist()],
#                 n_results=top_k
#             )
            
#             # Process results
#             retrieved_docs = []
            
#             if results['documents'] and results['documents'][0]:
#                 documents = results['documents'][0]
#                 metadatas = results['metadatas'][0]
#                 distances = results['distances'][0]
#                 ids = results['ids'][0]
                
#                 for i, (doc_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances)):
#                     # Convert distance to similarity score (ChromaDB uses cosine distance)
#                     similarity_score = 1 - distance
                    
#                     if similarity_score >= score_threshold:
#                         retrieved_docs.append({
#                             'id': doc_id,
#                             'content': document,
#                             'metadata': metadata,
#                             'similarity_score': similarity_score,
#                             'distance': distance,
#                             'rank': i + 1
#                         })
                
#                 print(f"Retrieved {len(retrieved_docs)} documents (after filtering)")
#             else:
#                 print("No documents found")
            
#             return retrieved_docs
            
#         except Exception as e:
#             print(f"Error during retrieval: {e}")
#             return []



### Simple RAG pipeline with Groq LLM
load_dotenv()

### Initialize the Groq LLM (set your GROQ_API_KEY in environment)
groq_api_key = os.getenv("GROQ_API_KEY")

# llm=ChatGroq(groq_api_key=groq_api_key,model_name="llama-3.1-8b-instant",temperature=0.1,max_tokens=1024)

# ## 2. Simple RAG function: retrieve context + generate response
# def rag_simple(query,llm,top_k=3):
#     ## retriever the context
#     store=FaissVectorStore("faiss_store")
#     store.load()
#     results=store.query(query,top_k=top_k)
#     context="\n\n".join([doc['content'] for doc in results]) if results else ""
#     if not context:
#         return "No relevant context found to answer the question."
    
#     ## generate the answwer using GROQ LLM
#     prompt=f"""Use the following context to answer the question concisely.
#         Context:
#         {context}

#         Question: {query}

#         Answer:"""
    
#     response=llm.invoke([prompt.format(context=context,query=query)])
#     return response.content





# vectorstore=VectorStore()
# embedding_manager=EmbeddingManager()
# rag_retriever=RAGRetriever(vectorstore,embedding_manager)
# # rag_retriever.retrieve("Kakad")
# # print(rag_retriever.retrieve("address of Rustomjee Summit"))
# answer=rag_simple("address of Rustomjee Summit " ,rag_retriever,llm)
# print(answer)


class RAGSearch:
    def __init__(self,data_path,persist_dir="./RAG_layer/data/faiss_store",embedding_model="all-mpnet-base-v2",llm_model="llama-3.1-8b-instant"):
        self.store=FaissVectorStore(persist_dir,embedding_model)
        faiss_path=os.path.join(persist_dir, "faiss.index")
        meta_path=os.path.join(persist_dir, "metadata.pkl")
        if not os.path.exists(faiss_path) or not os.path.exists(meta_path):
            from RAG_layer.data_ingestion import load_all_data
            all_documents=load_all_data(data_path)
            self.store.build_from_documents(all_documents)
        else:    
            self.store.load()
        groq_api_key = os.getenv("GROQ_API_KEY")
        self.llm=ChatGroq(groq_api_key=groq_api_key,model_name=llm_model,temperature=0.1,max_tokens=1024)
        print(f"Groq LLM initialized: {llm_model}")

    def search_results(self,query,top_k=5):
        results=self.store.query(query,top_k=top_k)  
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."
        prompt = f""" You are an investment reasoning assistant.

                Rules:
                1. Use ONLY the retrieved documents provided.
                2. Do NOT use prior knowledge or assumptions not stated explicitly.
                3. If information is missing, explicitly say "Information not available in retrieved documents."
                4. Separate facts from interpretation.
                5. Cite evidence implicitly by referring to document type (RERA, News, Reviews). 
                Answer the query based on the context below and be breif and precise.
                '{query}'\n\n
                Context:\n{context}\n\n
                Summary:"""
        response = self.llm.invoke([prompt])
        return response.content  
    

# if __name__ == "__main__":
#     rag_search = RAGSearch()
#     query = "Is there any issues with security in Rustomjee Summit?"
#     summary = rag_search.search_results(query, top_k=5)
#     print("Summary:", summary)    