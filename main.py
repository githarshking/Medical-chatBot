import os
import json
import redis
from fastapi import FastAPI, Request, Response, HTTPException, Header
import uvicorn
from bullmq import Queue
from supabase import create_client, Client

# 1. Initialize the FastAPI Server
app = FastAPI(title="Arogya Mitra Webhook Server")

from dotenv import load_dotenv
import os

load_dotenv() 

REDIS_URL = os.getenv("UPSTASH_REDIS_URL")

print(f"DEBUG: Loading Redis URL -> {REDIS_URL}")
if not REDIS_URL:
    print("❌ ERROR: UPSTASH_REDIS_URL not found in .env file!")
    # Fallback to local if env is missing
    REDIS_URL = "redis://localhost:6379"

redis_client = redis.from_url(REDIS_URL)

@app.get("/")
async def root():
    return {"status": "🟢 Arogya Mitra Webhook is Live and Listening"}

# --- META VERIFICATION ENDPOINT ---
@app.get("/webhook")
async def verify_webhook(request: Request):
    """
    When you first connect Meta to this URL, Meta sends a GET request with a challenge code.
    We must echo it back to prove we own the server.
    """
    params = request.query_params
    verify_token = os.getenv("META_VERIFY_TOKEN", "arogya_mitra_secure_123") 
    
    mode = params.get("hub.mode")
    token = params.get("hub.verify_token")
    challenge = params.get("hub.challenge")
    
    if mode == "subscribe" and token == verify_token:
        print("✅ Meta Webhook Verified Successfully!")
        # Meta requires a plain text response of just the challenge string
        return Response(content=challenge, status_code=200)
        
    print("❌ Webhook Verification Failed.")
    raise HTTPException(status_code=403, detail="Forbidden")

# --- THE MESSAGE RECEIVER ---
@app.post("/webhook")
async def handle_whatsapp_message(request: Request):
    """
    The main endpoint. It receives the message, drops it in the queue, and immediately returns 200 OK.
    """
    try:
        # Parse the incoming JSON payload from Meta
        payload = await request.json()
        
        # We push the raw JSON payload straight into the Redis queue (FIFO sequence)
        # Using lpush (Left Push) means the worker can brpop (Right Pop) the oldest messages first.
        redis_client.lpush("whatsapp_queue", json.dumps(payload))
        
        print("📥 Incoming message secured in queue.")
        
    except Exception as e:
        # Even if our code fails to parse it, we MUST return 200 OK, 
        # otherwise Meta will think our server is dead and spam us.
        print(f"⚠️ Error pushing to queue: {e}")
        
    # IMMEDIATE ACKNOWLEDGMENT: This single line prevents Meta's retry spam
    return Response(content="Received", status_code=200)

# =================================================================
# PHASE 4: PROACTIVE SCHEDULER ENGINE (PIGGYBACK PATTERN)
# =================================================================
from reminder import fetch_due_reminders

@app.post("/webhooks/cron/reminders")
async def process_reminders(authorization: str = Header(None)):
    """
    Supabase pings this endpoint every minute. 
    It fetches due alarms and injects them into the MAIN whatsapp_queue.
    """
    CRON_SECRET = os.environ.get("CRON_SECRET")
    
    # 1. Security Check
    if authorization != f"Bearer {CRON_SECRET}":
        raise HTTPException(status_code=401, detail="Unauthorized Cron Trigger")
    
    # 1. FIRST, define the variable by fetching from the database
    due_reminders = fetch_due_reminders()
    queued_count = 0
    
    # 2. SECOND, check if the variable has anything in it
    if due_reminders:
        print(f"⏰ CRON: Found {len(due_reminders)} medical reminders to send right now!")
        
        # 3. THIRD, push them to the Redis queue
        for reminder in due_reminders:
            # Create a custom payload that mimics a WhatsApp message but includes our secret flag
            system_payload = {
                "is_system_reminder": True,  # <--- The secret flag!
                "patient_id": reminder["patient_id"],
                "medication": reminder["item_name"],
                "type": reminder["reminder_type"]
            }
            
            # Left Push into the exact same queue user messages go into
            redis_client.lpush("urgent_reminders", json.dumps(system_payload))
            queued_count += 1
            print(f"📥 Piggybacked {reminder['reminder_type']} reminder for {reminder['patient_id']} into main queue.")
            
    return {"status": "success", "queued": queued_count}

if __name__ == "__main__":
    # Get port from environment variable (default to 7860 for Hugging Face)
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)