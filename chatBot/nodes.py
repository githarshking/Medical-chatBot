from langchain_core.messages import SystemMessage, AIMessage, RemoveMessage
from pydantic import BaseModel, Field
from typing import List, Literal, Optional
from core.llm_factory import get_llm, get_fast_llm, get_reasoning_llm
from database.vector_store import get_vector_store
from chatBot.state import AgentState
import json
from langdetect import detect
from collections import Counter
from chatBot.tools import fetch_nearby_hospitals
import os
from dotenv import load_dotenv
load_dotenv()

from supabase import create_client, Client

def detect_language_robust(text: str) -> str:
    """
    Custom language detector: Votes on the first 10 words.
    Requires 5+ votes for a non-English language to win.
    """
    clean_text = text.strip().lower()
    words = clean_text.split()
    
    # 🛡️ SAFETY NET: If the message is 3 words or less (e.g., "taken", "yes I did"), 
    # it is impossible to get 5 votes. Instantly default to English.
    if len(words) < 4:
        return "en"
        
    # Grab up to the first 10 words for the election
    target_words = words[:10]
    detected_langs = []
    
    # Let each word cast a vote
    for word in target_words:
        # Ignore tiny words like "a" or "is" which confuse the detector
        if len(word) > 2:
            try:
                lang = detect(word)
                detected_langs.append(lang)
            except Exception:
                continue
                
    # Count the votes
    if not detected_langs:
        return "en"
        
    vote_counts = Counter(detected_langs)
    top_lang, top_count = vote_counts.most_common(1)[0]
    
    # 🏆 THE WINNING CONDITION: 
    # The top language must get at least 5 votes to override English.
    if top_count >= 5:
        return top_lang
        
    return "en"

# 1. THE UPGRADED SCHEMA
class ProfileExtraction(BaseModel):
    name: Optional[str] = Field(default=None, description="The user's preferred name.")
    age: Optional[int] = Field(default=None, description="The user's age in years.")
    gender: Optional[str] = Field(default=None, description="The user's gender.")
    weight: Optional[str] = Field(default=None, description="The user's weight, including units (e.g., '70kg' or '150lbs').")
    height: Optional[str] = Field(default=None, description="The user's height, including units (e.g., '5ft 10in' or '175cm').")
    known_conditions: List[str] = Field(default_factory=list, description="Medical conditions or diseases.")
    current_medications: List[str] = Field(default_factory=list, description="Current medications.")

# 2. THE UPGRADED EXTRACTOR
def extract_medical_profile(state: AgentState):
    print("--- NODE: Updating Patient Memory ---")
    llm = get_llm()
    last_message = state["messages"][-1].content
    user_phone = state.get("user_id")
    
    # --- FIX: INITIALIZE SUPABASE JUS-IN-TIME ---
    supabase_url = os.environ.get("SUPABASE_URL")
    supabase_key = os.environ.get("SUPABASE_SERVICE_KEY")
    supabase_client = None
    
    if supabase_url and supabase_key:
        try:
            supabase_client = create_client(supabase_url, supabase_key)
        except Exception as e:
            print(f"❌ Supabase Connection Error: {e}")
    else:
        print("⚠️ Environment variables SUPABASE_URL or SUPABASE_SERVICE_KEY are still missing!")
    # --------------------------------------------
    
    extractor_llm = llm.with_structured_output(ProfileExtraction)
    
    extraction_prompt = f"""
    Analyze the user's message. Extract their name, age, gender, weight, height, 
    medical conditions, or medications if explicitly stated. If not stated, leave null/empty.
    User Message: {last_message}
    """
    
    try:
        new_profile_data = extractor_llm.invoke(extraction_prompt)
    except Exception as e:
        print(f"Extraction skipped due to parsing error: {e}")
        new_profile_data = None
    
    current_profile = state.get("patient_profile", {"known_conditions": [], "current_medications": []})
    update_notices = []
    
    if new_profile_data:
        # Update demographics if newly provided
        if new_profile_data.name and new_profile_data.name != current_profile.get("name"):
            current_profile["name"] = new_profile_data.name
            update_notices.append(f"name ({new_profile_data.name})")
        if new_profile_data.age and new_profile_data.age != current_profile.get("age"):
            current_profile["age"] = new_profile_data.age
            update_notices.append(f"age ({new_profile_data.age})")
        if new_profile_data.gender and new_profile_data.gender != current_profile.get("gender"):
            current_profile["gender"] = new_profile_data.gender
            update_notices.append(f"gender ({new_profile_data.gender})")
        if new_profile_data.weight and new_profile_data.weight != current_profile.get("weight"):
            current_profile["weight"] = new_profile_data.weight
            update_notices.append(f"weight ({new_profile_data.weight})")
        if new_profile_data.height and new_profile_data.height != current_profile.get("height"):
            current_profile["height"] = new_profile_data.height
            update_notices.append(f"height ({new_profile_data.height})")

        # Update conditions and medications
        new_conditions = [c for c in new_profile_data.known_conditions if c.lower() not in [ext.lower() for ext in current_profile.get("known_conditions", [])]]
        new_medications = [m for m in new_profile_data.current_medications if m.lower() not in [ext.lower() for ext in current_profile.get("current_medications", [])]]
        
        if new_conditions:
            current_profile["known_conditions"].extend(new_conditions)
            update_notices.append(f"conditions ({', '.join(new_conditions)})")
        if new_medications:
            current_profile["current_medications"].extend(new_medications)
            update_notices.append(f"medications ({', '.join(new_medications)})")
            
    # Permanently Save to Supabase
    if update_notices and user_phone:
        if supabase_client:
            try:
                print("💾 Writing demographics and conditions to Supabase...")
                supabase_client.table("patients").upsert({
                    "phone_number": user_phone,
                    "name": current_profile.get("name"),
                    "age": current_profile.get("age"),
                    "gender": current_profile.get("gender"),
                    "weight": current_profile.get("weight"),
                    "height": current_profile.get("height"),
                    "known_conditions": current_profile["known_conditions"],
                    "current_medications": current_profile["current_medications"]
                }).execute()
            except Exception as db_error:
                print(f"❌ Supabase DB Error: {db_error}")
        else:
            print("⚠️ Supabase Client is None. Cannot save to DB.")

    memory_update_msg = ""
    if update_notices:
        if supabase_client:
            memory_update_msg = f"\n\n*(Note: I have permanently saved your {', '.join(update_notices)} to your secure medical file.)*"
            print(f"✅ NEW MEMORY SECURED: {memory_update_msg}")
        else:
            memory_update_msg = f"\n\n*(Note: I noted your {', '.join(update_notices)} for this chat, but my database is currently offline so it is not permanently saved yet.)*"
            print("⚠️ MEMORY SAVED LOCALLY ONLY (DB OFFLINE)")

    return {"patient_profile": current_profile, "memory_update_msg": memory_update_msg}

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

# 3. THE UPGRADED GENERATOR
def generate_whatsapp_response(state: AgentState):
    print("--- NODE: Generating WhatsApp Response ---")
    llm = get_reasoning_llm()
    
    context = state.get("retrieved_context", "")
    profile = state.get("patient_profile", {})
    user_lang = state.get("detected_language", "en")
    memory_notification = state.get("memory_update_msg", "")
    
    # Only add the instruction if there is actually a notification to append
    mem_instruction = f"6. You MUST append this exact text to the very end of your response: {memory_notification}" if memory_notification else "6. Do not append any memory notices."
    
    system_prompt = f"""You are Arogya Mitra, an expert and empathetic medical AI assistant.
    
    PATIENT MEDICAL PROFILE:
    Name: {profile.get('name', 'Unknown')}
    Age: {profile.get('age', 'Unknown')}
    Gender: {profile.get('gender', 'Unknown')}
    Height: {profile.get('height', 'Unknown')}
    Weight: {profile.get('weight', 'Unknown')}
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
    {mem_instruction}
    
    CRITICAL LANGUAGE INSTRUCTION:
    The user is communicating in the ISO language code: '{user_lang}'.
    You MUST write your entire final response natively in '{user_lang}'.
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
    route: Literal["EMERGENCY", "TRIAGE", "GENERAL", "REMINDER"] = Field(description="Strict routing instruction")
    chief_complaint: str

def triage_classifier_node(state: AgentState):
    """
    AGENT 1: Fast Triage Classifier. 
    """
    print("--- NODE: Triage Classifier (Agent 1) ---")
    
    messages = state.get("messages", [])
    last_message = messages[-1].content
    
    # 1. Detect Language
    lang_code = detect_language_robust(last_message)
    print(f"🌍 Voted Language Code: {lang_code}")
    
    # =================================================================
    # 🚀 THE HARD BYPASS: Skip the LLM completely for Reminder Commands!
    # =================================================================
    clean_msg = last_message.lower()
    reminder_keywords = ["remind", "reminder", "taken", "missed", "done", "update", "change", "cancel", "stop", "set"]
    
    if any(word in clean_msg for word in reminder_keywords):
        print("🛡️ HARD BYPASS: Keyword detected! Routing straight to Reminder Agent.")
        return {
            "triage_classification": {
                "route": "REMINDER",
                "esi_level": 5,
                "chief_complaint": "Medication Management",
                "is_triage_request": False,
                "critical_red_flags": []
            },
            "detected_language": lang_code
        }
    # =================================================================

    # 2. If no keywords are found, let the LLM handle Triage vs General
    llm = get_fast_llm() 
    structured_llm = llm.with_structured_output(TriageClassification)
    
    recent_history = messages[-3:]
    history_text = ""
    for m in recent_history:
        role = "Patient" if m.type == "human" else "AI"
        history_text += f"{role}: {m.content}\n"
    
    prompt = f"""You are a strict medical routing system. Read the LATEST message below.
    
    RECENT CHAT HISTORY:
    {history_text}
    
    RULE 1: IF the message contains severe medical symptoms (chest pain, stroke, bleeding) -> YOU MUST OUTPUT route="EMERGENCY" and esi_level=1.
    RULE 2: IF the message contains any other medical symptoms (headache, fever, etc) -> YOU MUST OUTPUT route="TRIAGE".
    RULE 3: IF it is a greeting ("hi"), a general question, or anything else -> YOU MUST OUTPUT route="GENERAL".
    
    LATEST MESSAGE: "{last_message}"
    """
    
    try:
        classification = structured_llm.invoke(prompt)
        classification_dict = classification.model_dump()
    except Exception as e:
        print(f"Classifier error: {e}")
        classification_dict = {"route": "GENERAL", "esi_level": 5, "chief_complaint": "Unknown", "is_triage_request": False, "critical_red_flags": []}
        
    print(f"🩺 Triage Decision: {classification_dict['route']} (ESI: {classification_dict['esi_level']})")
    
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
    llm = get_reasoning_llm()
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


def memory_manager_node(state: AgentState):
    """
    NODE: The Garbage Collector.
    Prevents the LLM Context Window from exploding.
    Keeps only the last 6 messages (Short-Term Memory).
    """
    messages = state.get("messages", [])
    
    if len(messages) > 6:
        print("🧹 Cleaning up old short-term memory...")
        messages_to_delete = messages[:-6]
        return {"messages": [RemoveMessage(id=m.id) for m in messages_to_delete]}
        
    return {"messages": []}

class ReminderDetails(BaseModel):
    intent: Literal["SET", "CANCEL", "INCOMPLETE", "LOG_MEDICATION", "GENERAL_CHAT"] = Field(description="The user's core intent regarding medications.")
    medicine_name: Optional[str] = Field(default="Unknown Medication", description="The name of the medicine.")
    time_24h: Optional[str] = Field(default=None, description="The daily reminder time in strict 24-hour HH:MM format (e.g., '20:00' for 8 PM).")
    log_status: Optional[str] = Field(default=None, description="'Taken' or 'Missed' if the user is logging their medication.")
    reply_to_user: str = Field(description="The conversational reply to send to the user.")

from datetime import datetime
import pytz  # Make sure 'pytz' is in your requirements.txt!

def reminder_agent_node(state: AgentState):
    """
    AGENT 3: The Reminder & Logging Specialist.
    Now handles setting daily reminders AND logging patient adherence!
    """
    print("--- NODE: Reminder Agent (Agent 3) ---")
    llm = get_fast_llm()
    structured_llm = llm.with_structured_output(ReminderDetails)
    
    messages = state.get("messages", [])
    last_message = messages[-1].content
    user_phone = state.get("user_id")
    
    ist_timezone = pytz.timezone('Asia/Kolkata')
    current_time = datetime.now(ist_timezone)
    current_time_str = current_time.strftime("%I:%M %p")
    
    # Mini-transcript for context
    recent_history = messages[-3:]
    history_text = "\n".join([f"{'Patient' if m.type == 'human' else 'AI'}: {m.content}" for m in recent_history])
    
    prompt = f"""You are the Arogya Mitra Reminder Specialist.
    Your job is to set daily medication reminders OR log when a patient takes/misses their medicine.
    
    CURRENT CLOCK TIME (IST): {current_time_str}
    
    RECENT CHAT CONTEXT:
    {history_text}
    
    RULES:
    1. To SET a reminder, you MUST have the 'medicine_name' and convert the time into 'time_24h' (HH:MM). Set intent to "SET".
    2. LOGGING: If the user says "taken", "yes", or "missed":
       - You MUST set intent to "LOG_MEDICATION".
       - You MUST look at the CHAT CONTEXT to find the medicine name and put it in 'medicine_name'.
       - Set 'log_status' to "Taken" or "Missed".
    3. If they are just chatting generally about reminders, or if you CANNOT figure out the medicine name from the context, set intent to "INCOMPLETE".
    4. CANCELLING: If the user wants to cancel, stop, or deactivate a reminder, set intent to "CANCEL" and extract the 'medicine_name'.
    """
    details = structured_llm.invoke(prompt)
    
    # 📝 THE WHATSAPP TEMPLATE
    help_template = """🔔 *Arogya Mitra Reminder Assistant* 🔔

I can help you manage your daily medications! Just talk to me naturally. 

*1️⃣ Set a New Reminder*
🗣️ *"Remind me to take Paracetamol every day at 8 PM"*

*2️⃣ Check Your Reminders*
🗣️ *"What are my active reminders?"*

*3️⃣ Log Your Medicine*
🗣️ *"I just took my Paracetamol"*

*4️⃣ Cancel a Reminder*
🗣️ *"Cancel my Aspirin reminder"*

What would you like to do? 🤔"""
    
    supabase_url = os.environ.get("SUPABASE_URL")
    supabase_key = os.environ.get("SUPABASE_SERVICE_KEY")
    
    if supabase_url and supabase_key:
        supabase_client = create_client(supabase_url, supabase_key)
        
        # --- TOOL 1: SETTING REMINDERS ---
        if details.intent == "SET" and details.time_24h:
            print(f"🛠️ TOOL CALL: Creating Reminder | Med: {details.medicine_name} | 24H: {details.time_24h}")
            try:
                supabase_client.table("reminders").insert({
                    "patient_id": user_phone,
                    "item_name": details.medicine_name,
                    "reminder_type": "pill",
                    "cron_expression": details.time_24h,
                    "is_active": True
                }).execute()
            except Exception as e:
                print(f"❌ DB Error: {e}")
                
        # --- TOOL 2: LOGGING ADHERENCE ---
        elif details.intent == "LOG_MEDICATION" and details.log_status:
            print(f"🛠️ TOOL CALL: Logging Adherence | Med: {details.medicine_name} | Status: {details.log_status}")
            try:
                supabase_client.table("medication_logs").insert({
                    "patient_id": user_phone,
                    "medication_name": details.medicine_name,
                    "status": details.log_status
                }).execute()
            except Exception as e:
                print(f"❌ DB Error: {e}")

        # --- TOOL 3: CANCELLING REMINDERS ---
        elif details.intent == "CANCEL" and details.medicine_name:
            print(f"🛠️ TOOL CALL: Deactivating Reminder | Med: {details.medicine_name}")
            try:
                # We use .ilike() for case-insensitive matching just in case the AI capitalizes it differently
                supabase_client.table("reminders").update({"is_active": False}) \
                    .eq("patient_id", user_phone) \
                    .ilike("item_name", f"%{details.medicine_name}%") \
                    .execute()
                print(f"✅ Successfully deactivated {details.medicine_name} in DB.")
            except Exception as e:
                print(f"❌ DB Error during cancellation: {e}")

    # --- 🛡️ THE TEMPLATE TRIGGER ---
    if details.intent in ["GENERAL_CHAT", "INCOMPLETE"]:
        # If they just said "reminders" or didn't give enough info, 
        # override the AI's generated reply with our perfect template!
        if not details.medicine_name or not details.time_24h:
             details.reply_to_user = help_template

    return {"messages": [AIMessage(content=details.reply_to_user)]}