import sys
import os

# Ensure Python can find our custom modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.doc_parser import parse_and_chunk_document
from ingestion.chunking import build_retriever_and_store_data

def main():
    # 1. Define the path to your medical document
    pdf_path = "sample.pdf"
    
    try:
        print("Starting the Ingestion Pipeline...")
        
        # 2. Extract the text and layout using Docling
        docs = parse_and_chunk_document(pdf_path)
        
        if not docs:
            print("No documents were extracted. Exiting.")
            return

        # 3. Apply the Parent Document Retriever logic and upload to Supabase
        print("\nPipeline Stage 2: Chunking and Uploading to Supabase...")
        retriever = build_retriever_and_store_data(docs)
        
        print("\n✅ Knowledge Base successfully built!")
        print("Your vector database is now populated and ready for the Chatbot.")

    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")

if __name__ == "__main__":
    main()