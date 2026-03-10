import os
from dotenv import load_dotenv
from langchain_postgres.vectorstores import PGVector
from langchain_huggingface import HuggingFaceEmbeddings

# Load variables from .env
load_dotenv()

def get_vector_store():
    """
    Connects to the cloud Supabase PostgreSQL instance and sets up the vector store
    for the Practical Stack.
    """
    print("Initializing Supabase pgvector connection...")
    
    # Get the database URI from the .env file
    connection_uri = os.getenv("SUPABASE_DB_URI")
    
    if not connection_uri:
        raise ValueError("SUPABASE_DB_URI is missing from the .env file.")

    # Initialize the local embedding model
    # We use a lightweight BAAI model which is highly optimized for semantic search
    # and runs easily on limited hardware.
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    # Initialize the Postgres Vector Store
    vector_store = PGVector(
        embeddings=embeddings,
        collection_name="medical_knowledge",
        connection=connection_uri,
        use_jsonb=True, # Stores metadata efficiently
    )
    
    return vector_store

# Quick test to ensure the connection works
if __name__ == "__main__":
    try:
        store = get_vector_store()
        print("Successfully connected to Supabase and initialized PGVector!")
    except Exception as e:
        print(f"Connection failed: {e}")