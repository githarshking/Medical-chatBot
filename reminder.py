import os
from datetime import datetime
from supabase import create_client, Client

# --- SUPABASE SETUP ---
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_KEY")

def fetch_due_reminders():
    """
    Connects to Supabase and fetches reminders that are due right now.
    Returns a list of reminder dictionaries.
    """
    if not SUPABASE_URL or not SUPABASE_KEY:
        print("⚠️ Supabase keys missing. Cannot check reminders.")
        return []
        
    supabase_client: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    
    try:
        # In a real production app, you'd use a Supabase RPC function to match exact times.
        # For now, we fetch active ones to test the pipeline.
        active_reminders = supabase_client.table("reminders").select("*").eq("is_active", True).execute()
        return active_reminders.data or []
    except Exception as e:
        print(f"❌ DB Fetch Error in reminder module: {e}")
        return []

def format_reminder_message(medication: str) -> str:
    """
    Standardizes the text format for all pill reminders.
    """
    return f"⏰ *AROGYA MITRA REMINDER:*\n\nIt is time to take your medication: *{medication}*.\n\nPlease reply with 'Taken' or 'Missed'."
