import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.chat_models import ChatOllama

# Load the variables from the .env file
load_dotenv()

def get_fast_llm():
    """
    AGENT 1: The Sprinter. 
    Used strictly for lightning-fast JSON classification and routing.
    """
    mode = os.getenv("ACTIVE_MODE", "practical").lower()
    if mode == "practical":
        print("⚡ Initializing Fast Classifier: Groq Llama-3.1-8B")
        return ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="llama-3.1-8b-instant", 
            temperature=0 # Zero creativity, strict rule-following
        )
    elif mode == "ideal":
        return ChatOllama(model="llama3:8b", temperature=0)
    else:
        raise ValueError("Invalid ACTIVE_MODE set in .env")

def get_reasoning_llm():
    """
    AGENT 2: The Deep Thinker. 
    Used for complex clinical reasoning and empathetic responses.
    """
    mode = os.getenv("ACTIVE_MODE", "practical").lower()
    if mode == "practical":
        print("🧠 Initializing Deep Reasoner: Groq Llama-3.3-70B")
        return ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="llama-3.3-70b-versatile", # Much larger, smarter model
            temperature=0.1 # Slight temperature for empathetic nuance
        )
    elif mode == "ideal":
        print("Initializing Ideal Stack: Local Ollama (Med42)")
        return ChatOllama(model="med42-v2:8b-q5_k_m", temperature=0.1)
    else:
        raise ValueError("Invalid ACTIVE_MODE set in .env")

def get_llm():
    """
    Fallback for backwards compatibility with existing nodes.
    Defaults to the Deep Thinker.
    """
    return get_reasoning_llm()

if __name__ == "__main__":
    llm = get_fast_llm()
    response = llm.invoke("Test connection")
    print(response.content)