from typing import Annotated, TypedDict, List, Optional
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

# 1. Define the Patient's Medical Memory
# This is what we will eventually save and retrieve from Supabase
class PatientProfile(TypedDict, total=False):
    age: Optional[str]
    gender: Optional[str]
    known_conditions: List[str]
    current_medications: List[str]

# 2. Define the Master Agent State
# This is the "clipboard" that gets passed between all our AI nodes
class AgentState(TypedDict):
    # 'add_messages' ensures new messages are appended to the history, not overwritten
    messages: Annotated[list[BaseMessage], add_messages]
    
    # The user's WhatsApp Number (This acts as their unique database ID)
    user_id: str
    
    # The personalized medical data we extracted from their chat history
    patient_profile: PatientProfile
    
    # The routing decision (e.g., "rag_search", "update_profile", "general_chat")
    route: str
    
    # The context retrieved from Supabase (Dr. R.P. Sain's PDF data)
    retrieved_context: str