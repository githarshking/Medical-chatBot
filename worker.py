import os
import json
import time
import concurrent.futures
import redis
import sys
import requests
import socket
from pydub import AudioSegment
import io
from dotenv import load_dotenv

load_dotenv() 

from groq import Groq

# Initialize Groq client securely
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# --- 🚨 HUGGING FACE DNS BYPASS 🚨 ---
# Hugging Face blocks Meta domains. We force Python to ask Google for the IP instead.
_orig_getaddrinfo = socket.getaddrinfo

def custom_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if host == 'graph.facebook.com':
        try:
            # Ask Google's DNS for Facebook's real IP address
            resp = requests.get("https://dns.google/resolve?name=graph.facebook.com&type=A")
            answers = resp.json().get('Answer', [])
            for record in answers:
                if record.get('type') == 1:  # Type 1 is an actual IP address
                    ip = record['data']
                    # Connect directly to the IP to bypass the Hugging Face block!
                    return _orig_getaddrinfo(ip, port, family, type, proto, flags)
        except Exception as e:
            print(f"⚠️ DNS Bypass failed: {e}")
    return _orig_getaddrinfo(host, port, family, type, proto, flags)

# Overwrite Python's default network resolver with our custom one
socket.getaddrinfo = custom_getaddrinfo
# --------------------------------------

# Ensure Python can find our custom folders
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from chatBot.graph import build_arogya_mitra_graph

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


def send_whatsapp_reply(phone_number, text_message):
    """
    Sends the AI's response back to the user via Meta's Cloud API.
    """
    # 1. Grab your secure Meta tokens from the environment
    access_token = os.getenv("META_ACCESS_TOKEN")
    phone_id = os.getenv("META_PHONE_ID")

    if not access_token or not phone_id:
        print("❌ Error: Missing Meta Access Token or Phone ID.")
        return

    # 2. Build the exact URL Meta expects (using v18.0 or whichever version they gave you)
    url = f"https://graph.facebook.com/v18.0/{phone_id}/messages"
    
    # 3. Create the secure headers
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json"
    }
    
    # 4. Construct the JSON payload Meta requires
    payload = {
        "messaging_product": "whatsapp",
        "to": phone_number,
        "type": "text",
        "text": {"body": text_message}
    }
    
    # 5. Fire it off!
    response = requests.post(url, headers=headers, json=payload)
    
    if response.status_code == 200:
        print(f"🟢 Successfully delivered message to {phone_number}!")
    else:
        print(f"🔴 Failed to send message: {response.text}")


def process_voice_note(media_id):
    """
    Downloads the audio from Meta, tries to transcribe it with Groq, 
    and automatically converts to MP3 if Groq rejects the OGG format.
    """
    access_token = os.getenv("META_ACCESS_TOKEN")
    
    # 1. Ask Meta for the actual media URL using the media_id
    url_req = requests.get(
        f"https://graph.facebook.com/v18.0/{media_id}",
        headers={"Authorization": f"Bearer {access_token}"}
    )
    media_url = url_req.json().get("url")
    
    if not media_url:
        print("❌ Failed to get media URL from Meta.")
        return None

    # 2. Download the actual audio bytes
    audio_req = requests.get(
        media_url, 
        headers={"Authorization": f"Bearer {access_token}"}
    )
    audio_bytes = audio_req.content

    # 3. Try transcribing the raw OGG file first (Fastest path)
    try:
        print("🎙️ Attempting transcription with raw WhatsApp audio...")
        transcription = groq_client.audio.transcriptions.create(
            model="whisper-large-v3-turbo",
            file=("audio.ogg", audio_bytes),
            response_format="text"
        )
        return transcription

    # 4. The Self-Healing Fallback (If Groq rejects OGG, convert to MP3)
    except Exception as e:
        print(f"⚠️ Groq rejected the OGG file: {e}. Converting to MP3 on the fly...")
        try:
            # Convert in memory (no slow saving to disk)
            ogg_io = io.BytesIO(audio_bytes)
            audio = AudioSegment.from_file(ogg_io, format="ogg")
            
            mp3_io = io.BytesIO()
            audio.export(mp3_io, format="mp3")
            mp3_bytes = mp3_io.getvalue()
            
            print("🎙️ Attempting transcription with converted MP3...")
            transcription = groq_client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=("audio.mp3", mp3_bytes),
                response_format="text"
            )
            return transcription
            
        except Exception as conversion_error:
            print(f"❌ Utter failure during audio conversion/transcription: {conversion_error}")
            return None


from reminder import format_reminder_message

def process_whatsapp_message(payload):
    """
    Unpacks the JSON, checks if it's a user message or a system reminder, 
    and processes it accordingly.
    """
    try:
        # ---------------------------------------------------------
        # NEW LOGIC: Intercept System Reminders!
        # ---------------------------------------------------------
        if payload.get("is_system_reminder"):
            phone_number = payload.get("patient_id")
            medication = payload.get("medication")
            print(f"\n⏰ Main Worker intercepted a system reminder for {phone_number}: {medication}")
            
            # Format and send using the existing healthy function
            message_body = format_reminder_message(medication)
            send_whatsapp_reply(phone_number, message_body)
            return  # Stop here! Do not send this to LangGraph!
        # ---------------------------------------------------------

        # If it's not a reminder, process it as a normal Meta payload
        entry = payload['entry'][0]
        changes = entry['changes'][0]['value']

        # Ensure this is an actual text message, not just a "message read" receipt
        if 'messages' in changes:
            msg_data = changes['messages'][0]
            user_phone = msg_data['from']  # Their WhatsApp Number
            
            location_dict = None # Initialize empty

            # --- ROUTING THE INCOMING MESSAGE TYPE ---
            if msg_data.get('type') == 'text':
                user_text = msg_data['text']['body']
                
            elif msg_data.get('type') == 'audio':
                media_id = msg_data['audio']['id']
                user_text = process_voice_note(media_id)
                if not user_text:
                    send_whatsapp_reply(user_phone, "Sorry, I couldn't understand that voice note.")
                    return
                    
            elif msg_data.get('type') == 'location':
                # Catch the live location pin!
                lat = msg_data['location']['latitude']
                lon = msg_data['location']['longitude']
                location_dict = {"lat": lat, "lon": lon}
                user_text = f"User shared GPS coordinates: {lat}, {lon}"
                print(f"📍 Location Pin Received: {lat}, {lon}")
                
            else:
                print("⚠️ Ignored unsupported message type.")
                return
            # -----------------------------------------

            print(f"\n📩 Processing message from {user_phone}: '{user_text}'")

            # 2. Run the LangGraph Brain
            config = {"configurable": {"thread_id": user_phone}}
            final_reply = ""
            
            for output in arogya_mitra.stream(
                {
                    "messages": [("user", user_text)], 
                    "user_id": user_phone,
                    "location_data": location_dict # <-- Inject the coordinates!
                },
                config=config,
                stream_mode="values"
            ):
                if "messages" in output:
                    last_msg = output["messages"][-1]
                    if hasattr(last_msg, "content") and last_msg.type == "ai":
                        final_reply = last_msg.content

            print(f"\n✅ AI Reply Ready for {user_phone}:\n{final_reply}")
            
            # 3. Push this reply back to Meta API using requests
            try:
                send_whatsapp_reply(user_phone, final_reply)
            except Exception as network_error:
                print(f"⚠️ Meta API failed! Throwing message back into queue for retry...")
                # Lpush puts it at the FRONT of the queue to try again immediately
                redis_client.lpush("whatsapp_queue", json.dumps(payload))
            
    except KeyError as e:
        print(f"⚠️ Ignored non-text payload or missing key: {e}")
    except Exception as e:
        print(f"❌ Error processing message: {e}")

def start_worker():
    """
    The infinite loop that listens to the Redis queue.
    Now upgraded with Threaded Concurrency to prevent freezing!
    """
    print("\n👷 Arogya Mitra Worker started. Listening to 'whatsapp_queue'...")
    
    # 2. Create a pool of 20 background workers. 
    # This means you can process 20 WhatsApp messages at the exact same time!
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=20)
    
    while True:
        try:
            # Change timeout from 0 (infinite block) to 5 seconds.
            # Upstash sometimes charges heavily for long-lived blocking connections.
            result = redis_client.brpop(["urgent_reminders", "whatsapp_queue"], timeout=5)
            
            if result:
                queue_name, message_data = result
                payload = json.loads(message_data.decode("utf-8"))
                
                # 🚀 FIRE AND FORGET!
                # Instead of waiting for process_whatsapp_message to finish, 
                # we throw it to a background thread and immediately loop again!
                executor.submit(process_whatsapp_message, payload)
                
        except Exception as e:
            print(f"🔥 Worker Connection Error: {e}")
            # THE FIX: If Upstash throws an error, force the worker to wait 5 seconds!
            # This prevents it from retrying 1,000 times a second and burning your quota.
            time.sleep(5)

if __name__ == "__main__":
    start_worker()