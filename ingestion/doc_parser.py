import os
from langchain_docling import DoclingLoader

def parse_and_chunk_document(file_path: str):
    """
    Parses a complex medical PDF using Docling.
    It automatically preserves tables and splits the text into semantic chunks.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find the file: {file_path}")
        
    print(f"Analyzing and parsing medical PDF: {file_path}")
    print("Docling is reading the layout and extracting tables...")
    
    # DoclingLoader handles the heavy lifting. 
    # By default, it exports the document already chunked semantically,
    # meaning it tries to keep paragraphs and table rows together.
    loader = DoclingLoader(file_path=file_path)
    
    # Note: The very first time this runs, Docling will download a small 
    # layout-analysis model to your machine. 
    chunks = loader.load()
    
    print(f"Success! Extracted {len(chunks)} semantic chunks.")
    return chunks

# Quick test to ensure the parser works
if __name__ == "__main__":
    # Point this to any PDF you have on your computer right now
    sample_pdf_path = "sample.pdf" 
    
    try:
        docs = parse_and_chunk_document(sample_pdf_path)
        
        # Print the content of the very first chunk to verify
        print("\n--- First Chunk Preview ---")
        print(docs[0].page_content[:500] + "...\n")
        print("Metadata attached to this chunk:")
        print(docs[0].metadata)
        
    except FileNotFoundError as e:
        print(e)
        print("Please place a test PDF in your folder and update 'sample_pdf_path' to test!")