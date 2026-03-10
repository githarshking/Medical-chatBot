import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from core.llm_factory import get_llm
from database.vector_store import get_vector_store

def setup_medical_rag_chain():
    """
    Connects the Groq LLM to the Supabase Vector Store with a strict medical persona.
    """
    print("Initializing Medical AI Engine...")
    llm = get_llm()
    
    # Retrieve the top 4 most relevant chunks
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    
    # THE MASTER MEDICAL PROMPT
    system_prompt = (
        "You are Arogya Mitra, an expert, empathetic, and highly precise medical AI assistant. "
        "Your primary directive is patient safety and factual accuracy. "
        "Answer the user's question based ONLY on the provided Context. "
        "\n\nIMPORTANT RULES:\n"
        "1. Do not infer, assume, or add external medical knowledge. "
        "2. If the Context does not contain the answer, you MUST say exactly: 'I don't have enough information in my trusted database to answer this completely.'\n"
        "3. Keep your answers concise, clear, and easy to read on a mobile phone (use bullet points if helpful).\n"
        "4. Always advise the user to consult a real doctor for medical emergencies.\n\n"
        "Context: {context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

if __name__ == "__main__":
    try:
        rag_chain = setup_medical_rag_chain()
        print("\n✅ Arogya Mitra AI Engine Ready!")
        
        # TEST 1: The Accuracy Test (Change this to a real topic in your PDF)
        test_question = "What does the document say about NON-MODIFIABLE RISK FACTORS?"
        
        print(f"\nUser: {test_question}")
        print("AI is thinking...")
        
        response = rag_chain.invoke({"input": test_question})
        
        print(f"\nAI Response:\n{response['answer']}")
        
    except Exception as e:
        print(f"Error: {e}")