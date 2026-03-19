from typing import Annotated, TypedDict, List, Optional, Dict, Any
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

# 1. Define the Patient's Medical Memory
class PatientProfile(TypedDict, total=False):
    name: Optional[str]
    age: Optional[int]
    gender: Optional[str]
    weight: Optional[str]
    height: Optional[str]
    known_conditions: List[str]
    current_medications: List[str]

# 2. Define the Master Agent State
class AgentState(TypedDict):
    # 'add_messages' ensures new messages are appended to the history, not overwritten
    messages: Annotated[list[BaseMessage], add_messages]
    
    # The user's WhatsApp Number
    user_id: str
    
    # The personalized medical data
    patient_profile: PatientProfile
    
    # NEW: The mathematical output from Agent 1 (Classifier)
    triage_classification: Dict[str, Any]
    
    # The context retrieved from Supabase
    retrieved_context: str
    
    # NEW: Store the user's spoken or typed language
    detected_language: str
    
    # NEW: Store GPS coordinates if the user drops a pin
    location_data: dict 
    
    # NEW: Carries the notification string if long-term memory is updated
    memory_update_msg: str