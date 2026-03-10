import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.chat_models import ChatOllama

# Load the variables from the .env file
load_dotenv()

def get_llm():
    """
    Returns the appropriate LLM based on the ACTIVE_MODE in the .env file.
    """
    mode = os.getenv("ACTIVE_MODE", "practical").lower()

    if mode == "practical":
        # The blazing-fast cloud option using Groq (Llama-3)
        print("Initializing Practical Stack: Groq Cloud API")
        return ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="llama-3.1-8b-instant", 
            temperature=0 # Keep it 0 for medical fact retrieval
        )
        
    elif mode == "ideal":
        # The high-accuracy local medical model (for future hardware)
        print("Initializing Ideal Stack: Local Ollama (Med42)")
        return ChatOllama(
            model="med42-v2:8b-q5_k_m", 
            temperature=0
        )
        
    else:
        raise ValueError("Invalid ACTIVE_MODE set in .env")

# You can test this file by running it directly:
if __name__ == "__main__":
    llm = get_llm()
    response = llm.invoke("What is the standard treatment for a mild headache?")
    print(response.content)