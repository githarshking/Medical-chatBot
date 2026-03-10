import os
import json
import time
import redis
import sys

# Ensure Python can find our custom folders
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from chatBot.graph import build_arogya_mitra_graph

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

# Initialize the Arogya Mitra Brain once
print("Initializing Arogya Mitra Engine...")
arogya_mitra = build_arogya_mitra_graph()

def process_whatsapp_message(payload):
    """
    Unpacks the WhatsApp JSON, runs the AI, and gets the reply.
    """
    try:
        # 1. Meta's WhatsApp payloads are deeply nested. We have to dig to find the text.
        entry = payload['entry'][0]
        changes = entry['changes'][0]['value']

        # Ensure this is an actual text message, not just a "message read" receipt
        if 'messages' in changes:
            msg_data = changes['messages'][0]
            user_phone = msg_data['from']  # Their WhatsApp Number
            user_text = msg_data['text']['body'] # What they typed

            print(f"\n📩 Processing message from {user_phone}: '{user_text}'")

            # 2. Run the LangGraph Brain
            config = {"configurable": {"thread_id": user_phone}}
            final_reply = ""
            
            for output in arogya_mitra.stream(
                {"messages": [("user", user_text)], "user_id": user_phone},
                config=config,
                stream_mode="values"
            ):
                if "messages" in output:
                    last_msg = output["messages"][-1]
                    if hasattr(last_msg, "content") and last_msg.type == "ai":
                        final_reply = last_msg.content

            print(f"\n✅ AI Reply Ready for {user_phone}:\n{final_reply}")
            
            # 3. TODO: Push this reply back to Meta API using requests
            # send_whatsapp_reply(user_phone, final_reply)
            
    except KeyError as e:
        print(f"⚠️ Ignored non-text payload or missing key: {e}")
    except Exception as e:
        print(f"❌ Error processing message: {e}")

def start_worker():
    """
    The infinite loop that listens to the Redis queue.
    """
    print("\n👷 Arogya Mitra Worker started. Listening to 'whatsapp_queue'...")
    while True:
        try:
            # brpop is brilliant: It "Blocks" (pauses) the script until a message arrives.
            # This means it uses absolutely 0% CPU while waiting for someone to text you!
            queue_name, message_data = redis_client.brpop("whatsapp_queue", timeout=0)
            
            # Decode the JSON string back into a Python dictionary
            payload = json.loads(message_data.decode("utf-8"))
            
            process_whatsapp_message(payload)
            
        except Exception as e:
            print(f"❌ Worker Connection Error: {e}")
            time.sleep(2) # Pause briefly before retrying so we don't spam errors

if __name__ == "__main__":
    start_worker()