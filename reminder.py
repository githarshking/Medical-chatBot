import os
from datetime import datetime
import pytz
from supabase import create_client, Client

# --- SUPABASE SETUP ---
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_KEY")

def fetch_due_reminders():
    """
    Fetches reminders whose strict HH:MM time matches the current clock,
    and updates 'last_sent_date' so they only fire once per day.
    """
    if not SUPABASE_URL or not SUPABASE_KEY:
        print("⚠️ Supabase keys missing. Cannot check reminders.")
        return []
        
    supabase_client: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    
    # Grab exact current time in India
    ist_timezone = pytz.timezone('Asia/Kolkata')
    now_ist = datetime.now(ist_timezone)
    current_time_str = now_ist.strftime("%H:%M") # e.g., "20:00"
    today_str = now_ist.strftime("%Y-%m-%d")     # e.g., "2026-03-22"
    
    try:
        # 1. Fetch active reminders that match EXACTLY this minute
        response = supabase_client.table("reminders").select("*").eq("is_active", True).eq("cron_expression", current_time_str).execute()
        all_due = response.data or []
        
        # 2. Filter out any that were already sent today (The Daily Anti-Spam Lock)
        valid_reminders = [r for r in all_due if r.get("last_sent_date") != today_str]
        
        if valid_reminders:
            reminder_ids = [r["id"] for r in valid_reminders]
            
            # 3. Update last_sent_date to today! (Tomorrow, they will fire again!)
            supabase_client.table("reminders").update({"last_sent_date": today_str}).in_("id", reminder_ids).execute()
            print(f"🔒 Daily Lock engaged: Marked {len(reminder_ids)} reminders as sent for today.")
            
        return valid_reminders
        
    except Exception as e:
        print(f"❌ DB Fetch Error in reminder module: {e}")
        return []

def format_reminder_message(medication: str) -> str:
    """
    Standardizes the text format for all pill reminders.
    """
    return f"⏰ *AROGYA MITRA REMINDER:*\n\nIt is time to take your medication: *{medication}*.\n\nPlease reply with 'Taken' or 'Missed'."
