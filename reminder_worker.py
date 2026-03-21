import asyncio
import os
import requests
import traceback
from bullmq import Worker, Job

UPSTASH_REDIS_URL = os.environ.get("UPSTASH_REDIS_URL")

async def process_reminder(job: Job, token: str):
    """Processes a scheduled reminder and relays it to FastAPI via localhost."""
    data = job.data
    if not data:
        print("❌ ERROR: Job data is empty!")
        return

    phone_number = data.get("patient_id", "UNKNOWN")
    medication = data.get("medication", "UNKNOWN")

    print(f"🚀 Processing reminder for {phone_number}: {medication}")

    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": phone_number,
        "type": "text",
        "text": {
            "body": f"⏰ *AROGYA MITRA REMINDER:*\n\nIt is time to take your medication: *{medication}*.\n\nPlease reply with 'Taken' or 'Missed'."
        }
    }

    # 🛡️ THE LOCALHOST BYPASS
    # Bypasses the Hugging Face Docker DNS bug entirely
    local_relay_url = "http://127.0.0.1:7860/internal/send_whatsapp"
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Send the payload locally. Zero DNS lookup required!
            response = await asyncio.to_thread(
                requests.post, local_relay_url, json=payload, timeout=15.0
            )
            
            if response.status_code == 200:
                print(f"✅ WhatsApp Reminder relayed successfully via FastAPI on attempt {attempt + 1}!")
                return  
            else:
                print(f"❌ Relay failed. FastAPI responded with: {response.text}")
                return  
                
        except Exception as e:
            print(f"⚠️ Localhost glitch on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(3)
            else:
                print("🔥 FATAL WORKER CRASH: Could not reach localhost relay.")

async def main():
    print("👷 Reminder Worker started. Listening to 'reminders' queue...")
    
    worker = Worker("reminders", process_reminder, {"connection": UPSTASH_REDIS_URL})
    
    # Keep the error catchers active just in case!
    worker.on("failed", lambda job, error: print(f"❌ Job Failed: {error}\n{traceback.format_exc()}"))
    worker.on("error", lambda error: print(f"🔥 Worker Error: {error}"))
    
    try:
        while True:
            await asyncio.sleep(5)
    except asyncio.CancelledError:
        print("🛑 Worker shutting down...")
        await worker.close()

if __name__ == "__main__":
    asyncio.run(main())
