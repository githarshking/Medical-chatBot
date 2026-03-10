import sys
import os

# Ensure Python can find our custom modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.vector_store import get_vector_store

def run_retrieval_xray():
    print("🔍 Connecting to Supabase Vector Store...")
    
    try:
        vector_store = get_vector_store()
        # Fetch the top 4 chunks, just like our main agent does
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        
        # We will use the exact concept the AI was complaining about
        test_question = "What does the document say about NON-MODIFIABLE RISK FACTORS?"
        
        print(f"\n❓ Querying Database for: '{test_question}'\n")
        
        # This is the exact function the LangChain pipeline runs under the hood
        retrieved_chunks = retriever.invoke(test_question)
        
        if not retrieved_chunks:
            print("❌ FAILURE: Supabase returned an empty list. No matching vectors found.")
            return
            
        print(f"✅ SUCCESS: Supabase found {len(retrieved_chunks)} relevant chunks. Here is exactly what the LLM is reading:\n")
        
        for i, chunk in enumerate(retrieved_chunks, 1):
            print(f"--- CHUNK {i} ---")
            print(chunk.page_content)
            print("-" * 40 + "\n")
            
    except Exception as e:
        print(f"❌ Connection Error: {e}")

if __name__ == "__main__":
    run_retrieval_xray()