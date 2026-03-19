from langchain_core.messages import SystemMessage, AIMessage
from pydantic import BaseModel, Field
from typing import List, Literal
from core.llm_factory import get_llm, get_fast_llm, get_reasoning_llm
from database.vector_store import get_vector_store
from chatBot.state import AgentState
import json
from langdetect import detect
from chatBot.tools import fetch_nearby_hospitals

# We define a strict Pydantic model to force Groq to output clean JSON
class ProfileExtraction(BaseModel):
    known_conditions: List[str] = Field(
        default_factory=list, 
        description="A list of any medical conditions or diseases the user explicitly mentions having."
    )
    current_medications: List[str] = Field(
        default_factory=list, 
        description="A list of any medications the user explicitly mentions taking."
    )

def extract_medical_profile(state: AgentState):
    """
    NODE 1: The Memory Extractor.
    Listens to the user's message and updates their medical profile.
    """
    print("--- NODE: Updating Patient Memory ---")
    llm = get_llm()
    last_message = state["messages"][-1].content
    
    # We bind the strict Pydantic schema to the LLM
    extractor_llm = llm.with_structured_output(ProfileExtraction)
    
    extraction_prompt = f"""
    Analyze the user's message. If they state they have a medical condition, disease, 
    or are taking medication, extract it. If not, return empty lists.
    User Message: {last_message}
    """
    
    # Extract new data using the Pydantic schema
    try:
        new_profile_data = extractor_llm.invoke(extraction_prompt)
    except Exception as e:
        print(f"Extraction skipped due to parsing error: {e}")
        new_profile_data = None
    
    # Merge new data with existing data on the clipboard
    current_profile = state.get("patient_profile", {"known_conditions": [], "current_medications": []})
    
    if new_profile_data:
        # Pydantic returns objects, so we access them with dot notation
        if new_profile_data.known_conditions:
            current_profile["known_conditions"].extend(new_profile_data.known_conditions)
        if new_profile_data.current_medications:
            current_profile["current_medications"].extend(new_profile_data.current_medications)
            
    # Clean up duplicates
    current_profile["known_conditions"] = list(set(current_profile.get("known_conditions", [])))
    current_profile["current_medications"] = list(set(current_profile.get("current_medications", [])))
    
    return {"patient_profile": current_profile}

def retrieve_clinical_data(state: AgentState):
    """
    NODE 2: The RAG Engine.
    Searches Supabase for medical guidelines related to the user's question.
    """
    print("--- NODE: Retrieving from Supabase ---")
    last_message = state["messages"][-1].content
    vector_store = get_vector_store()
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(last_message)
    
    context = "\n\n".join([doc.page_content for doc in docs])
    
    return {"retrieved_context": context}

def generate_whatsapp_response(state: AgentState):
    """
    NODE 3: The Personalized Generator.
    """
    print("--- NODE: Generating WhatsApp Response ---")
    llm = get_reasoning_llm()
    
    context = state.get("retrieved_context", "")
    profile = state.get("patient_profile", {})
    user_lang = state.get("detected_language", "en") # Grab the language!
    
    system_prompt = f"""You are Arogya Mitra, an expert and empathetic medical AI assistant.
    
    PATIENT MEDICAL PROFILE:
    Known Conditions: {profile.get('known_conditions', 'None reported')}
    Current Medications: {profile.get('current_medications', 'None reported')}
    
    TRUSTED CLINICAL GUIDELINES:
    {context}
    
    INSTRUCTIONS:
    1. Answer the user's question based ONLY on the Trusted Clinical Guidelines.
    2. Tailor your advice specifically to the Patient Medical Profile.
    3. Keep the answer concise, friendly, and formatted for a mobile screen.
    4. If the answer is not in the guidelines, explicitly state that you do not have enough information.
    5. Always end by reminding them to consult a human doctor.
    
    CRITICAL LANGUAGE INSTRUCTION:
    The user is communicating in the ISO language code: '{user_lang}'.
    You MUST write your entire final response natively in '{user_lang}'. 
    If '{user_lang}' is 'en', reply in English. If it is 'hi', reply in Hindi, etc.
    """
    recent_messages = state["messages"][-6:]
    
    messages = [SystemMessage(content=system_prompt)] + recent_messages
    response = llm.invoke(messages)
    
    return {"messages": [response]}

# --- NEW: TRIAGE SCHEMAS & NODES ---

class TriageClassification(BaseModel):
    is_triage_request: bool
    esi_level: int = Field(description="1 to 5, where 1 is immediate life-threatening emergency")
    critical_red_flags: List[str] = Field(default_factory=list)
    route: Literal["EMERGENCY", "TRIAGE", "GENERAL"] = Field(description="Strict routing instruction")
    chief_complaint: str

def triage_classifier_node(state: AgentState):
    """
    AGENT 1: Fast Triage Classifier. 
    Single LLM call to detect emergencies and determine the route.
    """
    print("--- NODE: Triage Classifier (Agent 1) ---")
    llm = get_fast_llm() # <--- CHANGED THIS LINE!
    structured_llm = llm.with_structured_output(TriageClassification)
    
    last_message = state["messages"][-1].content
    
    # --- DETECT LANGUAGE INSTANTLY ---
    try:
        # If it's a very short greeting, default to English
        if len(last_message.split()) < 3 and last_message.lower() in ["hi", "hello", "hey", "help"]:
            lang_code = "en"
        else:
            lang_code = detect(last_message)
    except Exception:
        lang_code = "en" # Fallback to English
        
    print(f"🌍 Detected Language Code: {lang_code}")
    # --------------------------------------
    
    prompt = f"""You are a medical triage classifier. Analyze the user's message.
    STEP 1: Check for critical red flags (chest pain, stroke signs, severe bleeding, anaphylaxis).
    STEP 2: Classify ESI Level (1-Resuscitation, 2-Emergent, 3-Urgent, 4-Less Urgent, 5-Non-Urgent).
    STEP 3: Determine Route: 
    - "EMERGENCY": ONLY if ESI 1 or critical red flags are present.
    - "TRIAGE": If the user is reporting ANY of their own symptoms or how they feel (ESI 2-5).
    - "GENERAL": ONLY if the user is asking factual questions about diseases, drugs, or general health without reporting their own symptoms.
    
    CRITICAL JSON INSTRUCTIONS:
    - `esi_level` MUST be a raw integer (e.g., 5), NOT a string (e.g., "5").
    - `is_triage_request` MUST be a raw boolean (true/false), NOT a string.
    - `critical_red_flags` MUST be a proper JSON array.
    
    User Message: {last_message}
    """

    
    try:
        classification = structured_llm.invoke(prompt)
        classification_dict = classification.dict()
    except Exception as e:
        print(f"Classifier error, defaulting to GENERAL: {e}")
        classification_dict = {"route": "GENERAL", "esi_level": 5, "chief_complaint": "Unknown"}
        
    print(f"🩺 Triage Decision: {classification_dict['route']} (ESI: {classification_dict['esi_level']})")
    # Make sure to return the detected_language so it saves to the state!
    return {"triage_classification": classification_dict, "detected_language": lang_code}

def emergency_response_node(state: AgentState):
    """
    Immediate bypass node for critical emergencies. No slow reasoning allowed.
    """
    print("--- NODE: Emergency Response Triggered! ---")
    flags = state.get("triage_classification", {}).get("critical_red_flags", ["critical symptoms"])
    
    msg = (
        "🚨 *MEDICAL EMERGENCY DETECTED* 🚨\n\n"
        f"You mentioned: {', '.join(flags)}.\n"
        "This requires immediate medical attention. Please call local emergency services (112 or 108) "
        "or go to the nearest hospital emergency room immediately. Do not wait."
    )
    return {"messages": [AIMessage(content=msg)]}

def triage_reasoner_node(state: AgentState):
    """
    AGENT 2: Triage Reasoner.
    (Future state: We will hook this into the Infermedica API).
    """
    print("--- NODE: Triage Reasoner (Agent 2) ---")
    llm = get_llm()
    classification = state.get("triage_classification", {})
    
    prompt = f"""You are an expert emergency triage nurse.
    Chief Complaint: {classification.get('chief_complaint')}
    Calculated ESI Level: {classification.get('esi_level')}
    
    Provide a clinical assessment and recommend next steps. Always err on the side of caution.
    Do not diagnose. Advise them on the urgency of seeing a doctor.
    """
    
    response = llm.invoke([SystemMessage(content=prompt)])
    return {"messages": [AIMessage(content=response.content)]}

def clinic_finder_node(state: AgentState):
    """
    Bypasses the LLM entirely. Fetches clinics and formats a hardcoded response.
    """
    print("--- NODE: Clinic Finder Triggered ---")
    loc = state.get("location_data")
    
    if not loc or "lat" not in loc or "lon" not in loc:
        return {"messages": [AIMessage(content="I couldn't read your location pin. Please try sharing it again.")]}

    hospitals = fetch_nearby_hospitals(loc["lat"], loc["lon"])
    
    if not hospitals:
        return {"messages": [AIMessage(content="I couldn't find any clinics or hospitals within 5km of your location on the open map.")]}

    msg = "🏥 *Here are the nearest healthcare facilities:* \n\n"
    for h in hospitals:
        msg += f"*{h['name']}*\n📍 Distance: {h['distance_km']} km\n🗺️ Map: {h['google_maps_link']}\n\n"

    return {"messages": [AIMessage(content=msg)]}