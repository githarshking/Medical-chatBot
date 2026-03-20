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
# PHASE 4: PROACTIVE SCHEDULER ENGINE (ISOLATED TRACK)
# =================================================================

# Initialize the BullMQ Queue using your existing Upstash Redis
UPSTASH_REDIS_URL = os.environ.get("UPSTASH_REDIS_URL")
reminder_queue = Queue("reminders", UPSTASH_REDIS_URL)

@app.post("/webhooks/cron/reminders")
async def process_reminders(authorization: str = Header(None)):
    """
    Supabase pings this endpoint every minute. 
    It finds due alarms and pushes them to BullMQ.
    """
    CRON_SECRET = os.environ.get("CRON_SECRET")
    
    # 1. Security Check: Reject unauthorized pings
    if authorization != f"Bearer {CRON_SECRET}":
        raise HTTPException(status_code=401, detail="Unauthorized Cron Trigger")
    
    print("⏰ CRON TRIGGERED: Checking for due medical reminders...")
    
    # 2. Connect to Supabase
    supabase_url = os.environ.get("SUPABASE_URL")
    supabase_key = os.environ.get("SUPABASE_SERVICE_KEY")
    
    if not supabase_url or not supabase_key:
        print("⚠️ Supabase keys missing. Cannot check reminders.")
        return {"status": "error", "message": "DB keys missing"}
        
    supabase_client: Client = create_client(supabase_url, supabase_key)
    
    # 3. Fetch active reminders (For now, we fetch all active ones to test the pipeline)
    # In a full production setup, we would parse the exact cron_expression time here
    try:
        active_reminders = supabase_client.table("reminders").select("*").eq("is_active", True).execute()
        reminders_list = active_reminders.data or []
    except Exception as e:
        print(f"❌ DB Fetch Error: {e}")
        return {"status": "error"}

    queued_count = 0
    
    # 4. Push them into the BullMQ Redis Queue
    for reminder in reminders_list:
        await reminder_queue.add(
            f"reminder_{reminder['id']}",
            {
                "patient_id": reminder["patient_id"],
                "reminder_id": reminder["id"],
                "medication": reminder["item_name"],
                "type": reminder["reminder_type"]
            },
            {
                "delay": 0,  
                "attempts": 3,
                "backoff": {"type": "exponential", "delay": 60000}
            }
        )
        queued_count += 1
        print(f"📥 Queued {reminder['reminder_type']} reminder for {reminder['patient_id']}")
    
    return {"status": "success", "queued": queued_count}

if __name__ == "__main__":
    # Get port from environment variable (default to 7860 for Hugging Face)
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)