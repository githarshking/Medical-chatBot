from langchain_text_splitters import RecursiveCharacterTextSplitter
from database.vector_store import get_vector_store

def build_retriever_and_store_data(docs):
    """
    Takes parsed documents, applies memory-optimized chunking, 
    and stores them in Supabase.
    """
    print("\n--- Initializing Memory-Optimized Chunking Pipeline ---")
    
    # 1. Connect to our Supabase Vector Store
    vector_store = get_vector_store()
    
    # 2. Define a standard text splitter
    # This reads through the document gracefully without overloading RAM
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150
    )
    
    # 3. Process the documents
    print(f"Splitting {len(docs)} large documents into optimized chunks...")
    chunks = text_splitter.split_documents(docs)
    
    # 4. Execute the upload!
    print(f"Uploading {len(chunks)} chunks to Supabase cloud...")
    vector_store.add_documents(chunks)
    
    print("Success! Medical data has been chunked and stored in the cloud.")
    
    # Return a standard retriever for the chatbot to use later
    return vector_store.as_retriever()