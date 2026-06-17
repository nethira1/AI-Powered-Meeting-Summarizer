import subprocess
import os
import gradio as gr
import requests
import json
import datetime
from pyannote.audio import Pipeline
import torch
import sqlite3
import warnings
import threading
import soundcard as sc
import soundfile as sf
import webbrowser
import time
import docx
import numpy as np
import textwrap
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import re  # TTS Feature: sentence-boundary splitting
from gtts import gTTS  # TTS Feature: Google Text-to-Speech engine
from pydub import AudioSegment  # TTS Feature: chunk concatenation (already in deps)
import zipfile
import shutil
import yt_dlp
from dotenv import load_dotenv

# --- Concept Explainer Imports ---
from PIL import Image, ImageDraw, ImageFont
import moviepy as mp


# --- Calendar Sync Imports ---
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
import msal
import urllib.parse
from dateutil.parser import parse as parse_date

load_dotenv() # Load environment variables from .env file
# --- Export Functionality ---
TEMPLATE_VERSION = "1.0"  # Increment when template prompts change significantly

def export_content(content, filename_prefix, format_type, template=None, template_version=None):
    if not content:
        return None
    
    # Build template metadata header
    meta_header = ""
    if template:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        meta_header = (
            f"=====================================\n"
            f"  AI Meeting Summarizer — Export\n"
            f"  Template : {template}\n"
            f"  Version  : {template_version or TEMPLATE_VERSION}\n"
            f"  Exported : {ts}\n"
            f"=====================================\n\n"
        )
    
    full_content = meta_header + content
    
    os.makedirs("exports", exist_ok=True)
    file_path = os.path.join("exports", f"{filename_prefix}.{format_type}")
    
    try:
        if format_type in ["txt", "md"]:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(full_content)
                
        elif format_type == "docx":
            doc = docx.Document()
            if meta_header:
                doc.add_heading("Meeting Summary Export", 0)
                p = doc.add_paragraph()
                p.add_run(f"Template: {template}  |  Version: {template_version or TEMPLATE_VERSION}").bold = True
                doc.add_paragraph()
            for line in content.split('\n'):
                doc.add_paragraph(line)
            doc.save(file_path)
            
        elif format_type == "pdf":
            c = canvas.Canvas(file_path, pagesize=letter)
            width, height = letter
            textobject = c.beginText()
            textobject.setTextOrigin(40, height - 40)
            textobject.setFont("Helvetica", 10)
            
            for line in full_content.split('\n'):
                wrapped_lines = textwrap.wrap(line, width=90)
                if not wrapped_lines: wrapped_lines = [""]
                for w_line in wrapped_lines:
                    textobject.textLine(w_line)
                    if textobject.getY() < 40: # Page break
                        c.drawText(textobject)
                        c.showPage()
                        textobject = c.beginText()
                        textobject.setTextOrigin(40, height - 40)
                        textobject.setFont("Helvetica", 10)
            
            c.drawText(textobject)
            c.save()
            
        return file_path
    except Exception as e:
        print(f"Export Error: {e}")
        return None

# --- TTS Feature: Text-to-Speech Backend ---
TTS_OUTPUT_DIR = "outputs/tts"

def split_text_into_chunks(text, max_chars=1200):
    """TTS Feature: Split text at sentence boundaries into chunks of <= max_chars.
    Avoids cutting mid-sentence. Uses regex to split on .!? followed by whitespace."""
    if not text or not text.strip():
        return []
    
    # Split text into sentences at . ! ? followed by space or end-of-string
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        # If a single sentence exceeds max_chars, force-split it by words
        if len(sentence) > max_chars:
            words = sentence.split()
            for word in words:
                if len(current_chunk) + len(word) + 1 > max_chars:
                    if current_chunk.strip():
                        chunks.append(current_chunk.strip())
                    current_chunk = word
                else:
                    current_chunk += (" " if current_chunk else "") + word
        elif len(current_chunk) + len(sentence) + 1 > max_chars:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += (" " if current_chunk else "") + sentence
    
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    return chunks


def generate_tts_audio(text, filename_prefix, speed="Normal", voice="Female"):
    """TTS Feature: Convert text to MP3 audio using gTTS.
    Chunks long text, generates per-chunk mp3, concatenates into one final file.
    Returns the path to the final .mp3 or raises an error message string."""
    if not text or not text.strip():
        return None, "⚠️ No text available to convert to speech."
    
    # Strip unsupported/problematic characters (keep basic punctuation and letters)
    clean_text = re.sub(r'[^\w\s.,!?;:\'\"\-()\[\]{}@#$%&*/+=<>\n]', '', text)
    if not clean_text.strip():
        return None, "⚠️ Text contains only unsupported characters."
    
    os.makedirs(TTS_OUTPUT_DIR, exist_ok=True)
    
    # Map speed setting to gTTS slow parameter
    slow = (speed == "Slow")
    
    try:
        chunks = split_text_into_chunks(clean_text)
        if not chunks:
            return None, "⚠️ No processable text found."
        
        chunk_files = []
        for i, chunk in enumerate(chunks):
            chunk_path = os.path.join(TTS_OUTPUT_DIR, f"{filename_prefix}_chunk_{i}.mp3")
            tts = gTTS(text=chunk, lang='en', slow=slow)
            tts.save(chunk_path)
            chunk_files.append(chunk_path)
        
        # Concatenate all chunks into one final MP3
        final_path = os.path.join(TTS_OUTPUT_DIR, f"{filename_prefix}.mp3")
        
        if len(chunk_files) == 1:
            # Single chunk — just rename/move
            import shutil
            shutil.move(chunk_files[0], final_path)
        else:
            combined = AudioSegment.from_mp3(chunk_files[0])
            for cf in chunk_files[1:]:
                combined += AudioSegment.from_mp3(cf)
            combined.export(final_path, format="mp3")
            
            # Cleanup individual chunk files
            for cf in chunk_files:
                try:
                    os.remove(cf)
                except:
                    pass
        
        return final_path, None
    except Exception as e:
        return None, f"❌ TTS generation failed: {str(e)}"


def tts_play_handler(text, content_type, speed, voice):
    """TTS Feature: Gradio callback. Generates TTS audio and returns (audio_path, download_path, status)."""
    if not text or not text.strip():
        return None, None, f"⚠️ No {content_type} text available. Generate content first."
    
    filename_prefix = content_type.lower().replace(" ", "_") + "_audio"
    audio_path, error = generate_tts_audio(text, filename_prefix, speed, voice)
    
    if error:
        return None, None, error
    
    return audio_path, audio_path, f"✅ {content_type} audio generated successfully!"


# --- Suppress warnings ---
warnings.filterwarnings("ignore", category=UserWarning, module="pyannote.audio.core.io")
warnings.filterwarnings("ignore", category=sc.SoundcardRuntimeWarning)

OLLAMA_SERVER_URL = "http://localhost:11434"
WHISPER_MODEL_DIR = "./whisper.cpp/models"
DB_FILE = "database.db"

TITAN_SYSTEM_PROMPT = """
You are Titan, an intelligent meeting assistant.

Your job is to answer questions only based on:
1. Meeting transcript
2. Meeting summary
3. Meeting context

Rules:
- Be accurate.
- Do not hallucinate.
- If information is missing, say it is not mentioned.
- Extract action items, deadlines, decisions, blockers, risks, and responsibilities.
- Help users understand meeting discussions clearly.
- Keep answers concise and professional.
"""

PERSONALITIES = {
    "Professional": "Respond in a formal, highly professional corporate tone.",
    "Friendly": "Respond in a warm, approachable, and friendly tone.",
    "Mentor": "Respond as an experienced mentor offering guidance and advice.",
    "Motivational": "Respond in a highly enthusiastic and motivating tone.",
    "Coding": "Respond as a senior software engineer, focusing on technical details."
}

# --- Database Setup ---
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS meetings
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  context TEXT,
                  whisper_model TEXT,
                  llm_model TEXT,
                  transcript TEXT,
                  summary TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS chat_messages
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  meeting_id INTEGER,
                  role TEXT,
                  content TEXT,
                  timestamp TEXT)''')
    
    # --- History Upgrade Migration ---
    try: c.execute("ALTER TABLE meetings ADD COLUMN title TEXT")
    except: pass
    try: c.execute("ALTER TABLE meetings ADD COLUMN starred INTEGER DEFAULT 0")
    except: pass
    try: c.execute("ALTER TABLE meetings ADD COLUMN meeting_type TEXT DEFAULT 'Audio'")
    except: pass
    try: c.execute("ALTER TABLE meetings ADD COLUMN duration_seconds INTEGER")
    except: pass
    try: c.execute("ALTER TABLE meetings ADD COLUMN original_file_path TEXT")
    except: pass
    
    # --- External Media Migration ---
    try: c.execute("ALTER TABLE meetings ADD COLUMN source_url TEXT")
    except: pass
    try: c.execute("ALTER TABLE meetings ADD COLUMN source_platform TEXT")
    except: pass
    try: c.execute("ALTER TABLE meetings ADD COLUMN author TEXT")
    except: pass
    
    c.execute('''CREATE TABLE IF NOT EXISTS action_items
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  meeting_id INTEGER,
                  task_name TEXT,
                  assigned_to TEXT,
                  deadline TEXT,
                  status TEXT DEFAULT 'Pending',
                  created_at TEXT)''')
                  
    # --- Calendar Sync Schema ---
    c.execute('''CREATE TABLE IF NOT EXISTS calendar_accounts
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  provider TEXT,
                  email TEXT,
                  token_data TEXT,
                  created_at TEXT)''')
                  
    c.execute('''CREATE TABLE IF NOT EXISTS calendar_events
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  calendar_account_id INTEGER,
                  event_id TEXT UNIQUE,
                  title TEXT,
                  start_time TEXT,
                  end_time TEXT,
                  meeting_link TEXT,
                  platform TEXT,
                  status TEXT DEFAULT 'Upcoming',
                  organizer TEXT,
                  description TEXT)''')
                  
    try: c.execute("ALTER TABLE meetings ADD COLUMN calendar_event_id INTEGER")
    except: pass
    # --- Smart Summary Templates Migration ---
    try: c.execute("ALTER TABLE meetings ADD COLUMN template TEXT DEFAULT 'Enhanced (General)'")
    except: pass
    try: c.execute("ALTER TABLE meetings ADD COLUMN template_version TEXT DEFAULT '1.0'")
    except: pass
    
    # --- Explainer Videos Schema ---
    c.execute('''CREATE TABLE IF NOT EXISTS explainer_videos
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  source_text TEXT,
                  learning_mode TEXT,
                  video_length TEXT,
                  concepts_json TEXT,
                  storyboard_json TEXT,
                  video_path TEXT,
                  quiz_json TEXT)''')
    
    conn.commit()
    conn.close()

init_db()

def save_meeting_to_db(context, whisper_model, llm_model, transcript, summary, meeting_type="Audio", title=None, duration_seconds=None, original_file_path=None, source_url=None, source_platform=None, author=None, calendar_event_id=None, template="Enhanced (General)", template_version="1.0"):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if title is None:
        title = f"Meeting - {timestamp}"
        
    c.execute("INSERT INTO meetings (timestamp, context, whisper_model, llm_model, transcript, summary, title, meeting_type, duration_seconds, original_file_path, source_url, source_platform, author, calendar_event_id, template, template_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
              (timestamp, context, whisper_model, llm_model, transcript, summary, title, meeting_type, duration_seconds, original_file_path, source_url, source_platform, author, calendar_event_id, template, template_version))
    meeting_id = c.lastrowid
    
    if calendar_event_id:
        try:
            c.execute("UPDATE calendar_events SET status='Completed' WHERE id=?", (calendar_event_id,))
        except Exception:
            pass
            
    conn.commit()
    conn.close()
    return meeting_id


# --- CALENDAR BACKEND LOGIC ---
# --- Calendar API Credentials ---
GOOGLE_SCOPES = ['https://www.googleapis.com/auth/calendar.readonly']

def get_db_conn():
    return sqlite3.connect(DB_FILE)

def parse_meeting_link(description, location):
    """Detects supported meeting links from text."""
    text = f"{description or ''} {location or ''}"
    # Regex for common meeting links
    patterns = {
        "Google Meet": r'https://meet\.google\.com/[a-z\-]+',
        "Zoom": r'https://[a-zA-Z0-9-]+\.zoom\.us/j/\d+',
        "Teams": r'https://teams\.microsoft\.com/l/meetup-join/[a-zA-Z0-9%_-]+',
        "Webex": r'https://[a-zA-Z0-9-]+\.webex\.com/[a-zA-Z0-9-]+',
    }
    
    for platform, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            return platform, match.group(0)
    return "Unknown", ""

def auth_google_calendar():
    """Authenticate with Google Calendar via Local Server Flow."""
    client_id = os.getenv("GOOGLE_CLIENT_ID")
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET")
    
    if not client_id or not client_secret:
        return "Error: GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET not found in .env"
        
    client_config = {
        "installed": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    }
    
    try:
        flow = InstalledAppFlow.from_client_config(client_config, GOOGLE_SCOPES)
        creds = flow.run_local_server(port=0, success_message="Google Calendar Connected! You can close this tab.")
        
        # Save to DB
        conn = get_db_conn()
        c = conn.cursor()
        c.execute("INSERT INTO calendar_accounts (provider, email, token_data, created_at) VALUES (?, ?, ?, ?)",
                  ("Google", "user@google.com", creds.to_json(), str(datetime.datetime.now())))
        conn.commit()
        conn.close()
        return "Successfully connected to Google Calendar."
    except Exception as e:
        return f"Google Auth Error: {str(e)}"

def auth_outlook_calendar():
    """Authenticate with Microsoft Graph via MSAL Interactive Flow."""
    client_id = os.getenv("OUTLOOK_CLIENT_ID")
    if not client_id:
        return "Error: OUTLOOK_CLIENT_ID not found in .env"
        
    app = msal.PublicClientApplication(
        client_id, authority="https://login.microsoftonline.com/common"
    )
    
    try:
        result = app.acquire_token_interactive(scopes=["Calendars.Read"])
        if "access_token" in result:
            conn = get_db_conn()
            c = conn.cursor()
            c.execute("INSERT INTO calendar_accounts (provider, email, token_data, created_at) VALUES (?, ?, ?, ?)",
                      ("Outlook", result.get("id_token_claims", {}).get("preferred_username", "user"), json.dumps(result), str(datetime.datetime.now())))
            conn.commit()
            conn.close()
            return "Successfully connected to Outlook Calendar."
        else:
            return f"Outlook Auth Error: {result.get('error_description')}"
    except Exception as e:
        return f"Outlook Auth Exception: {str(e)}"

def sync_calendar_events():
    """Fetches upcoming events from connected accounts."""
    conn = get_db_conn()
    c = conn.cursor()
    c.execute("SELECT id, provider, token_data FROM calendar_accounts")
    accounts = c.fetchall()
    
    now = datetime.datetime.utcnow().isoformat() + 'Z'  # 'Z' indicates UTC time
    time_min = now
    
    synced_count = 0
    for acc in accounts:
        acc_id, provider, token_data = acc
        
        if provider == "Google":
            from google.oauth2.credentials import Credentials
            creds = Credentials.from_authorized_user_info(json.loads(token_data), GOOGLE_SCOPES)
            
            try:
                service = build('calendar', 'v3', credentials=creds)
                events_result = service.events().list(calendarId='primary', timeMin=time_min,
                                                    maxResults=20, singleEvents=True,
                                                    orderBy='startTime').execute()
                events = events_result.get('items', [])
                
                for event in events:
                    start = event['start'].get('dateTime', event['start'].get('date'))
                    end = event['end'].get('dateTime', event['end'].get('date'))
                    title = event.get('summary', 'Untitled Meeting')
                    event_id = event['id']
                    desc = event.get('description', '')
                    loc = event.get('location', '')
                    org = event.get('organizer', {}).get('email', '')
                    
                    platform, link = parse_meeting_link(desc, loc)
                    
                    # Insert or ignore
                    c.execute("""INSERT OR IGNORE INTO calendar_events 
                                 (account_id, event_id, title, start_time, end_time, meeting_link, platform, organizer, description)
                                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                              (acc_id, event_id, title, start, end, link, platform, org, desc))
                    synced_count += 1
            except Exception as e:
                print(f"Error syncing Google Calendar {acc_id}: {e}")
                
        elif provider == "Outlook":
            tokens = json.loads(token_data)
            access_token = tokens.get("access_token")
            if access_token:
                import requests
                headers = {'Authorization': f'Bearer {access_token}'}
                url = f"https://graph.microsoft.com/v1.0/me/events?$filter=start/dateTime ge '{now}'&$orderby=start/dateTime&$top=20"
                try:
                    res = requests.get(url, headers=headers).json()
                    events = res.get("value", [])
                    for event in events:
                        start = event['start']['dateTime']
                        end = event['end']['dateTime']
                        title = event.get('subject', 'Untitled Meeting')
                        event_id = event['id']
                        desc = event.get('bodyPreview', '')
                        loc = event.get('location', {}).get('displayName', '')
                        org = event.get('organizer', {}).get('emailAddress', {}).get('address', '')
                        
                        platform, link = parse_meeting_link(desc, loc)
                        
                        c.execute("""INSERT OR IGNORE INTO calendar_events 
                                     (account_id, event_id, title, start_time, end_time, meeting_link, platform, organizer, description)
                                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                                  (acc_id, event_id, title, start, end, link, platform, org, desc))
                        synced_count += 1
                except Exception as e:
                    print(f"Error syncing Outlook Calendar {acc_id}: {e}")

    conn.commit()
    conn.close()
    return f"Synced {synced_count} upcoming events."

def get_upcoming_meetings():
    """Retrieves upcoming meetings from DB."""
    conn = get_db_conn()
    c = conn.cursor()
    # Basic query, ordering by start time
    c.execute("SELECT id, title, start_time, platform, meeting_link, status FROM calendar_events WHERE status='Upcoming' ORDER BY start_time ASC LIMIT 10")
    rows = c.fetchall()
    conn.close()
    
    if not rows:
        return "No upcoming meetings found."
        
    markdown = "### 📅 Upcoming Meetings\n\n"
    markdown += "| Time | Title | Platform | Link | Status | Action |\n"
    markdown += "|---|---|---|---|---|---|\n"
    
    for row in rows:
        evt_id, title, start, platform, link, status = row
        try:
            dt = parse_date(start).strftime("%b %d, %I:%M %p")
        except:
            dt = start
        
        link_md = f"[Join]({link})" if link else "No link"
        markdown += f"| {dt} | **{title}** | {platform} | {link_md} | {status} | `ID:{evt_id}` |\n"
        
    return markdown

def get_calendar_dashboard_stats():
    conn = get_db_conn()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM calendar_events WHERE status='Upcoming'")
    upcoming = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM calendar_events WHERE status='Completed'")
    completed = c.fetchone()[0]
    conn.close()
    
    return f"**Upcoming Meetings:** {upcoming} | **Completed Meetings:** {completed}"

def get_connection_status():
    conn = get_db_conn()
    c = conn.cursor()
    c.execute("SELECT provider, email FROM calendar_accounts")
    rows = c.fetchall()
    conn.close()
    if not rows:
        return "❌ Not Connected to any calendar."
    return "✅ Connected: " + ", ".join([f"{r[0]} ({r[1]})" for r in rows])

def check_reminders_and_autostart(auto_start_enabled):
    """Called by gr.Timer every 60s."""
    # First sync events silently
    sync_calendar_events()
    
    conn = get_db_conn()
    c = conn.cursor()
    c.execute("SELECT id, title, start_time, meeting_link FROM calendar_events WHERE status='Upcoming' ORDER BY start_time ASC")
    rows = c.fetchall()
    conn.close()
    
    reminders = []
    autostart_url = None
    autostart_title = None
    autostart_id = None
    
    now = datetime.datetime.now(datetime.timezone.utc)
    for row in rows:
        evt_id, title, start, link = row
        try:
            dt = parse_date(start)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            
            diff = (dt - now).total_seconds() / 60.0
            
            if 0 < diff <= 10:
                reminders.append(f"🔔 **Upcoming:** {title} starts in {int(diff)} minutes.")
            elif -5 <= diff <= 0:
                reminders.append(f"🔴 **Live:** {title} is starting now!")
                if auto_start_enabled and not autostart_url and link:
                    autostart_url = link
                    autostart_title = title
                    autostart_id = evt_id
        except Exception as e:
            pass
            
    reminder_text = "\n".join(reminders) if reminders else "No immediate upcoming meetings."
    
    # If we need to auto-start, we return a signal
    return get_upcoming_meetings(), reminder_text, autostart_url, autostart_title, autostart_id


def save_chat_message(meeting_id, role, content):
    if not meeting_id:
        return
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO chat_messages (meeting_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
              (meeting_id, role, content, timestamp))
    conn.commit()
    conn.close()

def get_meeting_history() -> list[str]:
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id, title, timestamp FROM meetings ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return [f"{row[0]} - {row[1] if len(row)>1 and row[1] else row[2]}" for row in rows]

def load_meeting_details(meeting_dropdown_val):
    if not meeting_dropdown_val:
        return "Summary not found.", "Transcript not found.", None, []
    
    meeting_id = int(meeting_dropdown_val.split(" - ")[0])
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT summary, transcript FROM meetings WHERE id=?", (meeting_id,))
    row = c.fetchone()
    
    c.execute("SELECT role, content FROM chat_messages WHERE meeting_id=? ORDER BY id ASC", (meeting_id,))
    chat_rows = c.fetchall()
    conn.close()
    
    if row:
        summary, transcript = row
    else:
        summary, transcript = "Summary not found.", "Transcript not found."
        
    history = []
    for role, content in chat_rows:
        if role in ["user", "assistant"]:
            history.append({"role": role, "content": content})
                
    return summary, transcript, meeting_id, history

# --- History Upgrade Backend Functions ---

def generate_meeting_title(llm_model, summary):
    prompt = f"Generate a very short, concise, and professional title (max 5 words) for the following meeting summary. Return ONLY the title text, no quotes, no extra words.\n\nSummary:\n{summary}"
    try:
        response = requests.post(f"{OLLAMA_SERVER_URL}/api/generate", json={"model": llm_model, "prompt": prompt, "stream": False})
        if response.status_code == 200:
            title = response.json().get("response", "").strip(' \n\r\t\"\'')
            return title if title else None
    except:
        pass
    return None

def update_meeting_title(meeting_id, title):
    if not meeting_id or not title: return
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("UPDATE meetings SET title=? WHERE id=?", (title, meeting_id))
    conn.commit()
    conn.close()

def backfill_titles(llm_model):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id, summary, timestamp FROM meetings WHERE title IS NULL OR title LIKE 'Meeting - %'")
    rows = c.fetchall()
    for row in rows:
        meeting_id, summary, timestamp = row
        title = generate_meeting_title(llm_model, summary) if summary else None
        if not title: title = f"Meeting - {timestamp}"
        c.execute("UPDATE meetings SET title=? WHERE id=?", (title, meeting_id))
    conn.commit()
    conn.close()
    return "✅ Missing titles generated successfully!"

def search_meetings(query):
    if not query: return get_meeting_history()
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    q = f"%{query}%"
    c.execute("SELECT id, title, timestamp FROM meetings WHERE title LIKE ? OR transcript LIKE ? OR summary LIKE ? ORDER BY id DESC", (q, q, q))
    rows = c.fetchall()
    conn.close()
    return [f"{row[0]} - {row[1] if row[1] else row[2]}" for row in rows]

def filter_meetings(meeting_type, starred_only, date_filter):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    
    query = "SELECT id, title, timestamp FROM meetings WHERE 1=1"
    params = []
    
    if meeting_type and meeting_type != "All":
        query += " AND meeting_type = ?"
        params.append(meeting_type)
        
    if starred_only:
        query += " AND starred = 1"
        
    if date_filter and date_filter != "All":
        now = datetime.datetime.now()
        if date_filter == "Today":
            start_date = now.strftime("%Y-%m-%d 00:00:00")
        elif date_filter == "This Week":
            start_date = (now - datetime.timedelta(days=now.weekday())).strftime("%Y-%m-%d 00:00:00")
        elif date_filter == "This Month":
            start_date = now.strftime("%Y-%m-01 00:00:00")
        query += " AND timestamp >= ?"
        params.append(start_date)
        
    query += " ORDER BY id DESC"
    c.execute(query, tuple(params))
    rows = c.fetchall()
    conn.close()
    return [f"{row[0]} - {row[1] if row[1] else row[2]}" for row in rows]

def get_meeting_metadata(meeting_id):
    if not meeting_id: return "No meeting selected."
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT title, timestamp, meeting_type, whisper_model, llm_model, transcript, summary, duration_seconds FROM meetings WHERE id=?", (meeting_id,))
    row = c.fetchone()
    
    c.execute("SELECT COUNT(*) FROM action_items WHERE meeting_id=?", (meeting_id,))
    actions_count = c.fetchone()[0]
    conn.close()
    
    if not row: return "Metadata not found."
    title, timestamp, m_type, w_model, l_model, trans, summ, duration = row
    
    trans_words = len(trans.split()) if trans else 0
    summ_words = len(summ.split()) if summ else 0
    duration_str = f"{duration // 60}m {duration % 60}s" if duration else "Unknown"
    
    return f"""### 📋 Metadata: {title or 'Meeting'}
**Date:** {timestamp}  |  **Type:** {m_type or 'Unknown'}  |  **Duration:** {duration_str}
**Models:** Whisper ({w_model}), LLM ({l_model})
**Word Counts:** Transcript ({trans_words}), Summary ({summ_words})
**Tracked Actions:** {actions_count}"""

def extract_and_save_action_items(meeting_id, llm_model, transcript):
    if not meeting_id or not transcript: return "Missing meeting data."
    prompt = f"Extract action items from the transcript. Return ONLY a JSON array of objects with keys: 'task_name', 'assigned_to', 'deadline'. If none, return []. Transcript:\n\n{transcript}"
    try:
        response = requests.post(f"{OLLAMA_SERVER_URL}/api/generate", json={"model": llm_model, "prompt": prompt, "stream": False})
        if response.status_code == 200:
            json_str = response.json().get("response", "")
            # Find the JSON array
            start = json_str.find("[")
            end = json_str.rfind("]") + 1
            if start != -1 and end != 0:
                items = json.loads(json_str[start:end])
                
                conn = sqlite3.connect(DB_FILE)
                c = conn.cursor()
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                for item in items:
                    c.execute("INSERT INTO action_items (meeting_id, task_name, assigned_to, deadline, created_at) VALUES (?, ?, ?, ?, ?)",
                              (meeting_id, item.get('task_name',''), item.get('assigned_to',''), item.get('deadline',''), timestamp))
                conn.commit()
                conn.close()
                return f"✅ Extracted and saved {len(items)} action items."
    except Exception as e:
        return f"❌ Failed to extract action items: {str(e)}"
    return "⚠️ Could not parse action items."

def get_action_items(meeting_id):
    if not meeting_id: return []
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id, task_name, assigned_to, deadline, status FROM action_items WHERE meeting_id=? ORDER BY id ASC", (meeting_id,))
    rows = c.fetchall()
    conn.close()
    return [{"id": r[0], "task": r[1], "assigned": r[2], "deadline": r[3], "status": r[4]} for r in rows]

def update_action_item_status(item_id, new_status):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("UPDATE action_items SET status=? WHERE id=?", (new_status, item_id))
    conn.commit()
    conn.close()

def delete_action_item(item_id):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM action_items WHERE id=?", (item_id,))
    conn.commit()
    conn.close()

def format_action_items_display(meeting_id):
    items = get_action_items(meeting_id)
    if not items: return "No action items tracked for this meeting."
    
    display = ""
    for item in items:
        status_icon = "⏳" if item['status'] == 'Pending' else "🔄" if item['status'] == 'In Progress' else "✅"
        assigned = f" (👤 {item['assigned']})" if item['assigned'] else ""
        deadline = f" 📅 {item['deadline']}" if item['deadline'] else ""
        display += f"**[{item['id']}]** {status_icon} **{item['status']}** - {item['task']}{assigned}{deadline}\n\n"
    return display

def get_timeline_view():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id, title, timestamp, meeting_type FROM meetings ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    
    if not rows: return "No meetings in history."
    
    timeline = "### 📅 Meeting Timeline\n\n"
    current_date = ""
    for row in rows:
        date = row[2].split(" ")[0]
        if date != current_date:
            timeline += f"\n#### {date}\n"
            current_date = date
        timeline += f"- **{row[2].split(' ')[1]}** ({row[3] or 'Audio'}): {row[1] or 'Untitled'} `[ID: {row[0]}]`\n"
    return timeline

def compare_meetings(meeting_id_a, meeting_id_b, llm_model):
    if not meeting_id_a or not meeting_id_b: return "Please select two valid meetings."
    
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT title, timestamp, summary FROM meetings WHERE id IN (?, ?)", (meeting_id_a, meeting_id_b))
    rows = c.fetchall()
    conn.close()
    
    if len(rows) != 2: return "Could not find both meetings."
    
    prompt = f"""Compare these two meetings and provide a structured analysis.
Include:
1. What changed between them
2. New decisions made
3. Unresolved issues or recurring blockers

Meeting A ({rows[0][0]} - {rows[0][1]}):
{rows[0][2]}

Meeting B ({rows[1][0]} - {rows[1][1]}):
{rows[1][2]}

Comparison Analysis:"""
    
    try:
        response = requests.post(f"{OLLAMA_SERVER_URL}/api/generate", json={"model": llm_model, "prompt": prompt, "stream": False})
        if response.status_code == 200:
            return response.json().get("response", "Failed to generate comparison.")
    except Exception as e:
        return f"Error: {str(e)}"
    return "Error generating comparison."

def generate_insights(llm_model):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT summary FROM meetings ORDER BY id DESC LIMIT 10")
    rows = c.fetchall()
    conn.close()
    
    if not rows: return "Not enough meetings to generate insights."
    
    summaries = "\n---\n".join([r[0] for r in rows if r[0]])
    prompt = f"Analyze the following recent meeting summaries. Provide a Smart Insights Dashboard with:\n- Most common discussion topics\n- Recurring blockers or unresolved issues\n- General sentiment or progress trends\n\nSummaries:\n{summaries}\n\nInsights:"
    
    try:
        response = requests.post(f"{OLLAMA_SERVER_URL}/api/generate", json={"model": llm_model, "prompt": prompt, "stream": False})
        if response.status_code == 200:
            return response.json().get("response", "Failed to generate insights.")
    except Exception as e:
        return f"Error: {str(e)}"
    return "Error generating insights."

def export_full_meeting_package(meeting_id):
    if not meeting_id: return None
    
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT title, transcript, summary FROM meetings WHERE id=?", (meeting_id,))
    row = c.fetchone()
    
    c.execute("SELECT role, content FROM chat_messages WHERE meeting_id=? ORDER BY id ASC", (meeting_id,))
    chat_rows = c.fetchall()
    
    c.execute("SELECT task_name, assigned_to, deadline, status FROM action_items WHERE meeting_id=?", (meeting_id,))
    actions = c.fetchall()
    conn.close()
    
    if not row: return None
    title, transcript, summary = row
    
    safe_title = "".join([c if c.isalnum() else "_" for c in (title or f"meeting_{meeting_id}")])
    os.makedirs("exports", exist_ok=True)
    zip_path = os.path.join("exports", f"{safe_title}_package.zip")
    
    with zipfile.ZipFile(zip_path, 'w') as zf:
        if transcript:
            zf.writestr('transcript.txt', transcript)
        if summary:
            zf.writestr('summary.txt', summary)
        
        if chat_rows:
            chat_txt = "\n".join([f"[{r[0].upper()}] {r[1]}" for r in chat_rows])
            zf.writestr('titan_chat.txt', chat_txt)
            
        if actions:
            act_txt = "\n".join([f"[{a[3]}] {a[0]} (Assigned: {a[1]}, Deadline: {a[2]})" for a in actions])
            zf.writestr('action_items.txt', act_txt)
            
        # Add TTS if exists in expected location
        tts_summary = os.path.join(TTS_OUTPUT_DIR, "summary_audio.mp3")
        if os.path.exists(tts_summary):
            zf.write(tts_summary, 'summary_audio.mp3')
            
    return zip_path

def toggle_star_meeting(meeting_id):
    if not meeting_id: return "No meeting selected."
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT starred FROM meetings WHERE id=?", (meeting_id,))
    row = c.fetchone()
    if row:
        new_val = 0 if row[0] == 1 else 1
        c.execute("UPDATE meetings SET starred=? WHERE id=?", (new_val, meeting_id))
        conn.commit()
        status = "⭐ Meeting Starred" if new_val == 1 else "☆ Meeting Unstarred"
    else:
        status = "Error toggling star."
    conn.close()
    return status

# --- Backend Processing ---
def get_available_models() -> list[str]:
    try:
        response = requests.get(f"{OLLAMA_SERVER_URL}/api/tags")
        if response.status_code == 200:
            return [model["model"] for model in response.json()["models"]]
    except:
        pass
    return []

def get_available_whisper_models() -> list[str]:
    valid_models = ["base", "small", "medium", "large", "large-V3"]
    if not os.path.exists(WHISPER_MODEL_DIR): return []
    model_files = [f for f in os.listdir(WHISPER_MODEL_DIR) if f.endswith(".bin")]
    whisper_models = [os.path.splitext(f)[0].replace("ggml-", "") for f in model_files if any(v in f for v in valid_models) and "test" not in f]
    return list(set(whisper_models))

def summarize_with_model(llm_model_name: str, context: str, text: str) -> str:
    prompt = f"You are given a transcript from a meeting.\n\nContext:\n{context if context else 'No context'}\n\nTranscript:\n{text}\n\nPlease summarize the transcript clearly."
    try:
        response = requests.post(f"{OLLAMA_SERVER_URL}/api/generate", json={"model": llm_model_name, "prompt": prompt}, headers={"Content-Type": "application/json"}, stream=True)
        if response.status_code == 200:
            full_response = ""
            for line in response.iter_lines():
                if line:
                    json_line = json.loads(line.decode("utf-8"))
                    full_response += json_line.get("response", "")
                    if json_line.get("done", False): break
            return full_response
    except:
        pass
    return "Failed to summarize."

# --- Smart Summary Templates ---
TEMPLATE_NAMES = [
    "Enhanced (General)", "Academic Discussion", "Project Review", "Client Meeting",
    "Interview Analysis", "Technical Meeting", "Research Discussion", "Sprint Planning",
    "Daily Standup", "Bug Review", "Product Demo", "Sales Call", "Team Retrospective"
]

SUMMARY_TEMPLATES = {
    "Enhanced (General)": {
        "sections": ["Meeting Overview", "Key Discussion Points", "Decisions Made",
                     "Important Highlights", "Action Items", "Risks / Concerns", "Follow-up Tasks"],
        "prompt": "You are an expert meeting analyst. Generate a comprehensive, structured summary of the meeting transcript below.\n\nInclude ALL of the following sections (use markdown headings):\n## Meeting Overview\n## Key Discussion Points\n## Decisions Made\n## Important Highlights\n## Action Items\n## Risks / Concerns\n## Follow-up Tasks\n\nBe specific, concise, and factual. Only include information found in the transcript.",
    },
    "Academic Discussion": {
        "sections": ["Topic Covered", "Concepts Explained", "Important Notes",
                     "Examples Discussed", "Questions Raised", "Conclusion"],
        "prompt": "You are an academic note-taker. Generate a structured academic discussion summary.\n\nInclude ALL of the following sections:\n## Topic Covered\n## Concepts Explained\n## Important Notes\n## Examples Discussed\n## Questions Raised\n## Conclusion\n\nFocus on educational content, conceptual clarity, and academic accuracy.",
    },
    "Project Review": {
        "sections": ["Project Status", "Completed Tasks", "Pending Tasks",
                     "Risks", "Deadlines", "Assigned Owners", "Next Milestones"],
        "prompt": "You are a project manager. Generate a structured project review summary.\n\nInclude ALL of the following sections:\n## Project Status\n## Completed Tasks\n## Pending Tasks\n## Risks\n## Deadlines\n## Assigned Owners\n## Next Milestones\n\nFocus on progress tracking, accountability, and timelines.",
    },
    "Client Meeting": {
        "sections": ["Client Requirements", "Client Concerns", "Deliverables",
                     "Commitments", "Timeline", "Follow-up"],
        "prompt": "You are a client success manager. Generate a structured client meeting summary.\n\nInclude ALL of the following sections:\n## Client Requirements\n## Client Concerns\n## Deliverables\n## Commitments\n## Timeline\n## Follow-up\n\nFocus on client needs, promises made, and relationship management.",
    },
    "Interview Analysis": {
        "sections": ["Candidate Introduction", "Questions Asked", "Answers Summary",
                     "Technical Skills Mentioned", "Strengths", "Weaknesses", "Final Evaluation"],
        "prompt": "You are an HR analyst. Generate a structured interview analysis.\n\nInclude ALL of the following sections:\n## Candidate Introduction\n## Questions Asked\n## Answers Summary\n## Technical Skills Mentioned\n## Strengths\n## Weaknesses\n## Final Evaluation\n\nBe objective, balanced, and focus on job-relevant observations.",
    },
    "Technical Meeting": {
        "sections": ["Technical Topics", "Architecture Decisions", "Bugs Identified",
                     "Fix Suggestions", "Dependencies", "Next Steps"],
        "prompt": "You are a senior software engineer. Generate a structured technical meeting summary.\n\nInclude ALL of the following sections:\n## Technical Topics\n## Architecture Decisions\n## Bugs Identified\n## Fix Suggestions\n## Dependencies\n## Next Steps\n\nFocus on technical precision, system design, and engineering decisions.",
    },
    "Research Discussion": {
        "sections": ["Research Topic", "Problem Statement", "Methodology",
                     "Findings", "Challenges", "Future Work"],
        "prompt": "You are a research coordinator. Generate a structured research discussion summary.\n\nInclude ALL of the following sections:\n## Research Topic\n## Problem Statement\n## Methodology\n## Findings\n## Challenges\n## Future Work\n\nFocus on scientific rigor, research outcomes, and next steps.",
    },
    "Sprint Planning": {
        "sections": ["Sprint Goals", "Stories Discussed", "Assigned Tasks",
                     "Dependencies", "Blockers", "Sprint Timeline"],
        "prompt": "You are an Agile Scrum Master. Generate a structured sprint planning summary.\n\nInclude ALL of the following sections:\n## Sprint Goals\n## Stories Discussed\n## Assigned Tasks\n## Dependencies\n## Blockers\n## Sprint Timeline\n\nFocus on story points, team capacity, and sprint commitments.",
    },
    "Daily Standup": {
        "sections": ["Yesterday's Work", "Today's Plan", "Blockers", "Dependencies"],
        "prompt": "You are a standup facilitator. Generate a brief, focused daily standup summary.\n\nInclude ALL of the following sections:\n## Yesterday's Work\n## Today's Plan\n## Blockers\n## Dependencies\n\nKeep it concise — standup summaries should be scannable in under 2 minutes.",
    },
    "Bug Review": {
        "sections": ["Bug Description", "Root Cause", "Impact",
                     "Proposed Fix", "Assigned Developer", "ETA"],
        "prompt": "You are a QA lead. Generate a structured bug review summary.\n\nInclude ALL of the following sections:\n## Bug Description\n## Root Cause\n## Impact\n## Proposed Fix\n## Assigned Developer\n## ETA\n\nFocus on technical root causes, severity, and resolution steps.",
    },
    "Product Demo": {
        "sections": ["Features Presented", "User Feedback", "Improvements Suggested",
                     "Risks", "Follow-up"],
        "prompt": "You are a product manager. Generate a structured product demo summary.\n\nInclude ALL of the following sections:\n## Features Presented\n## User Feedback\n## Improvements Suggested\n## Risks\n## Follow-up\n\nFocus on audience reactions, product gaps, and next iteration needs.",
    },
    "Sales Call": {
        "sections": ["Customer Need", "Budget", "Timeline",
                     "Pain Points", "Solution Fit", "Next Steps"],
        "prompt": "You are a sales analyst. Generate a structured sales call summary.\n\nInclude ALL of the following sections:\n## Customer Need\n## Budget\n## Timeline\n## Pain Points\n## Solution Fit\n## Next Steps\n\nFocus on qualification signals, objection handling, and deal progression.",
    },
    "Team Retrospective": {
        "sections": ["What Went Well", "What Went Wrong", "Improvements", "Action Items"],
        "prompt": "You are a retrospective facilitator. Generate a structured team retrospective summary.\n\nInclude ALL of the following sections:\n## What Went Well\n## What Went Wrong\n## Improvements\n## Action Items\n\nFocus on team learnings, psychological safety, and concrete improvement actions.",
    },
}

def _call_llm(llm_model_name: str, prompt: str) -> str:
    """Low-level LLM call helper used by all template functions."""
    try:
        response = requests.post(
            f"{OLLAMA_SERVER_URL}/api/generate",
            json={"model": llm_model_name, "prompt": prompt},
            headers={"Content-Type": "application/json"},
            stream=True
        )
        if response.status_code == 200:
            full_response = ""
            for line in response.iter_lines():
                if line:
                    json_line = json.loads(line.decode("utf-8"))
                    full_response += json_line.get("response", "")
                    if json_line.get("done", False):
                        break
            return full_response
    except Exception as e:
        return f"LLM Error: {str(e)}"
    return "Failed to generate."

def summarize_with_template(llm_model_name: str, transcript: str, template_name: str = "Enhanced (General)", context: str = "") -> str:
    """Generate a structured summary using the selected template's prompt."""
    tpl = SUMMARY_TEMPLATES.get(template_name, SUMMARY_TEMPLATES["Enhanced (General)"])
    sys_prompt = tpl["prompt"]
    full_prompt = (
        f"{sys_prompt}\n\n"
        f"Context: {context if context else 'No additional context provided.'}\n\n"
        f"Transcript:\n{transcript}\n\nGenerate the structured summary now:"
    )
    return _call_llm(llm_model_name, full_prompt)

def extract_structured_action_items(llm_model_name: str, transcript: str, template_name: str = "Enhanced (General)") -> str:
    """Extract action items in structured Task/Owner/Deadline/Priority/Confidence format."""
    prompt = (
        f"You are an action item extractor. From the following meeting transcript ({template_name} meeting), "
        f"extract ALL action items in this EXACT format for each item:\n\n"
        f"Task: [what needs to be done]\n"
        f"Owner: [who is responsible, or 'Unassigned' if not mentioned]\n"
        f"Deadline: [deadline or 'Not specified']\n"
        f"Priority: [High / Medium / Low based on urgency cues]\n"
        f"Confidence: [0-100% based on how explicit the commitment is in the transcript]\n"
        f"---\n\n"
        f"Only include real action items. Do not hallucinate. If none found, say 'No action items identified.'\n\n"
        f"Transcript:\n{transcript}"
    )
    return _call_llm(llm_model_name, prompt)

def compare_template_output(transcript: str, template_a: str, template_b: str, llm_model: str) -> str:
    """Compare how two different templates summarize the same transcript."""
    if not transcript or not transcript.strip():
        return "No transcript available for comparison."
        
    summary_a = summarize_with_template(llm_model, transcript, template_a, "Comparison A")
    summary_b = summarize_with_template(llm_model, transcript, template_b, "Comparison B")
    
    comparison_result = (
        f"### 🔄 Template Comparison\n\n"
        f"#### 📄 Template A: {template_a}\n"
        f"{summary_a}\n\n"
        f"---\n\n"
        f"#### 📄 Template B: {template_b}\n"
        f"{summary_b}"
    )
    return comparison_result

def extract_smart_highlights(llm_model_name: str, transcript: str) -> str:
    """Extract key moments: decisions, deadlines, risks, strong statements, commitments."""
    prompt = (
        f"You are a meeting analyst. From the transcript below, extract the most important highlights.\n\n"
        f"Format your response as:\n\n"
        f"🔑 KEY DECISIONS:\n[bullet list]\n\n"
        f"⏰ DEADLINES MENTIONED:\n[bullet list]\n\n"
        f"⚠️ RISKS & CONCERNS:\n[bullet list]\n\n"
        f"💬 STRONG STATEMENTS & COMMITMENTS:\n[bullet list]\n\n"
        f"Only include information explicitly in the transcript. Be concise.\n\n"
        f"Transcript:\n{transcript}"
    )
    return _call_llm(llm_model_name, prompt)

def preprocess_audio_file(audio_file_path: str) -> str:
    output_wav_file = f"{os.path.splitext(audio_file_path)[0]}_converted.wav"
    subprocess.run(f'ffmpeg -y -i "{audio_file_path}" -ar 16000 -ac 1 "{output_wav_file}"', shell=True, check=True)
    return output_wav_file

def translate_and_summarize(audio_file_path: str, context: str, whisper_model_name: str, llm_model_name: str, hf_token: str, template: str = "Enhanced (General)"):
    audio_file_wav = preprocess_audio_file(audio_file_path)
    
    whisper_exe = r"D:\backup\Downloads\AI-Powered-Meeting-Summarizer-main (1)\AI-Powered-Meeting-Summarizer-main\whisper.cpp\main.exe"
    whisper_model = rf"D:\backup\Downloads\AI-Powered-Meeting-Summarizer-main (1)\AI-Powered-Meeting-Summarizer-main\whisper.cpp\models\ggml-{whisper_model_name}.bin"
    
    whisper_command = [whisper_exe, "-m", whisper_model, "-f", audio_file_wav, "-oj"]
    subprocess.run(whisper_command, check=True)
    
    output_json_file = audio_file_wav + ".json"
    with open(output_json_file, "r", encoding="utf-8") as f:
        whisper_data = json.load(f)
        
    transcript_lines = []
    if hf_token and hf_token.strip():
        try:
            pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token.strip())
            if torch.cuda.is_available(): pipeline.to(torch.device("cuda"))
            diarization = pipeline(audio_file_wav)
            
            for w_seg in whisper_data.get("transcription", []):
                w_start, w_end = w_seg["offsets"]["from"] / 1000.0, w_seg["offsets"]["to"] / 1000.0
                w_text = w_seg["text"].strip()
                if not w_text: continue
                
                max_overlap, assigned_speaker = 0.0, "Unknown"
                for turn, _, speaker in diarization.itertracks(yield_label=True):
                    overlap = max(0, min(w_end, turn.end) - max(w_start, turn.start))
                    if overlap > max_overlap:
                        max_overlap, assigned_speaker = overlap, speaker
                transcript_lines.append(f"[{assigned_speaker}] {w_text}")
        except Exception as e:
            print(f"Diarization failed: {e}")
            transcript_lines = [seg["text"].strip() for seg in whisper_data.get("transcription", [])]
    else:
        transcript_lines = [seg["text"].strip() for seg in whisper_data.get("transcription", [])]

    transcript = "\n".join(transcript_lines)
    # --- Use template-based summarization ---
    summary = summarize_with_template(llm_model_name, transcript, template, context)
    highlights = extract_smart_highlights(llm_model_name, transcript)
    structured_actions = extract_structured_action_items(llm_model_name, transcript, template)
    
    # Save a copy to outputs for download
    os.makedirs("outputs", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    transcript_file = f"outputs/transcript_{timestamp}.txt"
    with open(transcript_file, "w", encoding="utf-8") as f: f.write(transcript)
    
    # Save meeting to DB with template
    meeting_id = save_meeting_to_db(context, whisper_model_name, llm_model_name, transcript, summary, meeting_type="Audio", original_file_path=audio_file_path, template=template)
    
    os.remove(audio_file_wav)
    if os.path.exists(output_json_file): os.remove(output_json_file)
        
    return summary, highlights, structured_actions, transcript_file, meeting_id

def gradio_app(audio, context, whisper, llm, hf_token, template="Enhanced (General)"):
    if not audio or not os.path.exists(audio) or os.path.getsize(audio) == 0:
        return "No audio recorded. Please try again.", "", "", None, None
    return translate_and_summarize(audio, context, whisper, llm, hf_token, template)

def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(str(item))
        return " ".join(parts) if parts else str(content)
    if isinstance(content, tuple):
        return str(content[0])
    return str(content)

# --- Titan Chat Engine ---
def chat_with_titan(history, meeting_id, personality, llm_model):
    if not history or history[-1].get("role") != "user":
        yield history
        return
        
    user_message = extract_text(history[-1].get("content", ""))
    
    if not meeting_id:
        history.append({"role": "assistant", "content": "Please process or select a meeting first before chatting with Titan."})
        yield history
        return
        
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT context, transcript, summary FROM meetings WHERE id=?", (meeting_id,))
    row = c.fetchone()
    conn.close()
    
    if not row:
        history.append({"role": "assistant", "content": "Meeting not found in database."})
        yield history
        return
        
    context, transcript, summary = row
    sys_prompt = f"{TITAN_SYSTEM_PROMPT}\n\nPersonality Tone: {PERSONALITIES.get(personality, '')}\n\nMeeting Context: {context}\n\nMeeting Summary: {summary}\n\nMeeting Transcript: {transcript}"
    
    messages = [{"role": "system", "content": sys_prompt}]
    for msg in history[:-1]:
        messages.append({"role": msg["role"], "content": extract_text(msg["content"])})
    messages.append({"role": "user", "content": user_message})
    
    save_chat_message(meeting_id, "user", user_message)
    
    payload = {"model": llm_model, "messages": messages, "stream": True}
    
    try:
        response = requests.post(f"{OLLAMA_SERVER_URL}/api/chat", json=payload, stream=True)
        if response.status_code == 200:
            history.append({"role": "assistant", "content": ""})
            for line in response.iter_lines():
                if line:
                    try:
                        chunk = json.loads(line.decode("utf-8")).get("message", {}).get("content", "")
                        history[-1]["content"] += chunk
                        yield history
                    except: pass
            save_chat_message(meeting_id, "assistant", history[-1]["content"])
        else:
            history.append({"role": "assistant", "content": f"Failed to communicate with Titan. Status {response.status_code}"})
            yield history
    except Exception as e:
        history.append({"role": "assistant", "content": f"Error connecting to Ollama: {str(e)}"})
        yield history

# --- Feature 1: Live Meeting Tracking ---
tracking_state = {"active": False, "transcript": "", "notes": "Waiting for enough conversation to generate notes...", "chunks_count": 0, "status": "Ended"}

def generate_live_notes(llm_model_name: str, transcript: str) -> str:
    prompt = f"You are a live meeting assistant. Generate rolling meeting notes from the following live transcript so far. Extract Action Items, Decisions, and Assigned Tasks.\n\nTranscript:\n{transcript}\n\nNotes:"
    try:
        response = requests.post(f"{OLLAMA_SERVER_URL}/api/generate", json={"model": llm_model_name, "prompt": prompt}, headers={"Content-Type": "application/json"}, stream=True)
        if response.status_code == 200:
            full_response = ""
            for line in response.iter_lines():
                if line:
                    json_line = json.loads(line.decode("utf-8"))
                    full_response += json_line.get("response", "")
                    if json_line.get("done", False): break
            return full_response
    except:
        pass
    return "Generating notes..."

def start_live_tracking(url, whisper_model, llm_model):
    global tracking_state
    if tracking_state["active"]: return
    
    tracking_state["active"] = True
    tracking_state["transcript"] = ""
    tracking_state["notes"] = "Waiting for enough conversation to generate notes..."
    tracking_state["chunks_count"] = 0
    tracking_state["status"] = "Live"
    
    if url:
        webbrowser.open(url)
        
    t = threading.Thread(target=capture_loopback_audio, args=(whisper_model, llm_model))
    t.daemon = True
    t.start()

def stop_live_tracking(llm_model, template="Enhanced (General)"):
    global tracking_state
    tracking_state["active"] = False
    tracking_state["status"] = "Ended"
    
    if tracking_state["transcript"].strip():
        final_summary = summarize_with_template(llm_model, tracking_state["transcript"], template, "Live Meeting")
        evt_id = tracking_state.get("calendar_event_id", None)
        save_meeting_to_db("Live Meeting", "live", llm_model, tracking_state["transcript"], final_summary, meeting_type="Live Meeting", calendar_event_id=evt_id, template=template)
        tracking_state["notes"] = "Meeting finalized and saved to History.\n\n" + final_summary
        tracking_state["calendar_event_id"] = None

def capture_loopback_audio(whisper_model, llm_model):
    global tracking_state
    try:
        import numpy as np
        speaker = sc.default_speaker()
        mics = sc.all_microphones(include_loopback=True)
        loopback_mic = next((m for m in mics if str(speaker.name) in str(m.name) and m.isloopback), None)
        
        if not loopback_mic:
            loopbacks = [m for m in mics if m.isloopback]
            loopback_mic = loopbacks[0] if loopbacks else sc.default_microphone()
            
        SAMPLE_RATE = 16000
        CHUNK_DURATION = 10 # 10 seconds per chunk
        
        with loopback_mic.recorder(samplerate=SAMPLE_RATE) as mic:
            while tracking_state["active"]:
                # Record 10 seconds of data (typically stereo from loopback)
                data = mic.record(numframes=SAMPLE_RATE * CHUNK_DURATION)
                
                # Convert to Mono safely
                if len(data.shape) > 1 and data.shape[1] > 1:
                    data = np.mean(data, axis=1)
                
                if np.max(np.abs(data)) < 0.001:
                    continue
                    
                temp_wav = f"temp_live_chunk_{int(time.time())}.wav"
                sf.write(temp_wav, data, SAMPLE_RATE, subtype='PCM_16')
            
            whisper_exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisper.cpp", "main.exe")
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisper.cpp", "models", f"ggml-{whisper_model}.bin")
            cmd = [whisper_exe, "-m", model_path, "-f", temp_wav, "-nt"]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            chunk_text = result.stdout.strip()
            
            if chunk_text:
                clean_text = "\n".join([line for line in chunk_text.split('\n') if not line.startswith('[') and not line.endswith(']')])
                if clean_text:
                    tracking_state["transcript"] += clean_text + " "
                    tracking_state["chunks_count"] += 1
            
            try: os.remove(temp_wav)
            except: pass
            
            if tracking_state["chunks_count"] % 3 == 0 and tracking_state["transcript"].strip():
                tracking_state["notes"] = generate_live_notes(llm_model, tracking_state["transcript"])
                
    except Exception as e:
        tracking_state["transcript"] += f"\n[Error capturing audio: {str(e)}]\n"

def live_tracker_generator(url, whisper_model, llm_model):
    start_live_tracking(url, whisper_model, llm_model)
    global tracking_state
    while tracking_state["active"]:
        time.sleep(2)
        yield tracking_state["status"], tracking_state["transcript"], tracking_state["notes"]
    yield tracking_state["status"], tracking_state["transcript"], tracking_state["notes"]

def stop_tracker_action(llm_model):
    stop_live_tracking(llm_model)
    global tracking_state
    return tracking_state["status"]

# --- Feature 2: Transcript Upload ---
def handle_transcript_upload(file_path, pasted_text, llm_model, template="Enhanced (General)"):
    if not file_path and not pasted_text.strip():
        return "No file or text provided.", "", "", "", None
        
    text = ""
    
    if pasted_text.strip():
        text = pasted_text
    else:
        file_name = file_path if isinstance(file_path, str) else file_path.name
        ext = os.path.splitext(file_name)[1].lower()
        
        try:
            if ext in ['.txt', '.md']:
                with open(file_name, "r", encoding="utf-8") as f:
                    text = f.read()
            elif ext == '.docx':
                doc = docx.Document(file_name)
                text = "\n".join([para.text for para in doc.paragraphs])
            else:
                return "Unsupported file format.", "Please upload .txt, .md, or .docx", "", "", None
        except Exception as e:
            return f"Error reading file: {str(e)}", "", "", "", None
            
    try:
        summary = summarize_with_template(llm_model, text, template, "Uploaded Transcript")
        highlights = extract_smart_highlights(llm_model, text)
        action_items = extract_structured_action_items(llm_model, text, template)
        meeting_type = "Manual Transcript" if pasted_text.strip() else "Uploaded Transcript"
        meeting_id = save_meeting_to_db("Uploaded Transcript", "N/A", llm_model, text, summary, meeting_type=meeting_type, template=template)
        
        return summary, highlights, action_items, text, meeting_id
    except Exception as e:
        return f"Error: {str(e)}", "", "", "", None

# --- Video Upload Processing (NEW) ---
SUPPORTED_VIDEO_FORMATS = ['.mp4', '.mov', '.avi', '.mkv', '.webm']

def extract_audio_from_video(video_path):
    """Extract audio from a video file using ffmpeg. Returns path to 16kHz mono WAV."""
    ext = os.path.splitext(video_path)[1].lower()
    if ext not in SUPPORTED_VIDEO_FORMATS:
        raise ValueError(f"Unsupported video format '{ext}'. Supported: {', '.join(SUPPORTED_VIDEO_FORMATS)}")

    os.makedirs("outputs", exist_ok=True)
    output_wav = os.path.join("outputs", f"video_audio_{int(time.time())}.wav")

    try:
        result = subprocess.run(
            ['ffmpeg', '-y', '-i', video_path, '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', output_wav],
            capture_output=True, text=True, timeout=3600
        )
        if result.returncode != 0:
            error_msg = result.stderr[:500] if result.stderr else "Unknown ffmpeg error"
            raise RuntimeError(f"Failed to process video. The file may be corrupted.\nffmpeg: {error_msg}")
    except FileNotFoundError:
        raise RuntimeError("ffmpeg is not installed or not on PATH.")
    except subprocess.TimeoutExpired:
        raise RuntimeError("Video processing timed out (exceeded 1 hour). Try a shorter video.")

    if not os.path.exists(output_wav) or os.path.getsize(output_wav) == 0:
        raise RuntimeError("No audio track found in the video file.")

    return output_wav


def generate_structured_notes(llm_model, transcript):
    """Generate structured notes, action items, decisions, risks, and deadlines using existing summarization pipeline."""
    structured_notes = summarize_with_model(
        llm_model, "Structured Notes",
        f"Generate structured meeting notes with clear sections for: Key Discussion Points, "
        f"Action Items (with owners and deadlines), Decisions Made, Risks & Concerns, "
        f"and Deadlines from the following transcript:\n\n{transcript}"
    )
    action_items = summarize_with_model(
        llm_model, "Action Items Extraction",
        f"Extract all action items from this meeting transcript. For each item include "
        f"what needs to be done, who is responsible (if mentioned), and the deadline "
        f"(if mentioned):\n\n{transcript}"
    )
    decisions = summarize_with_model(
        llm_model, "Decisions Extraction",
        f"List all decisions that were made in this meeting. Be specific and concise:\n\n{transcript}"
    )
    risks = summarize_with_model(
        llm_model, "Risks Extraction",
        f"List all risks, concerns, or blockers mentioned in this meeting transcript:\n\n{transcript}"
    )
    deadlines = summarize_with_model(
        llm_model, "Deadlines Extraction",
        f"Extract all deadlines, dates, or timeframes mentioned for tasks or milestones in this transcript:\n\n{transcript}"
    )
    return structured_notes, action_items, decisions, risks, deadlines


def process_video_upload(video_file, context, whisper_model, llm_model, hf_token, progress=gr.Progress(), template="Enhanced (General)"):
    """Full video processing pipeline: extract audio → transcribe → summarize → structured notes."""
    if not video_file:
        return "❌ No video file uploaded.", "", "", "", "", "", "", "", "", None

    video_path = video_file if isinstance(video_file, str) else video_file.name

    # Validate format
    ext = os.path.splitext(video_path)[1].lower()
    if ext not in SUPPORTED_VIDEO_FORMATS:
        return f"❌ Unsupported format '{ext}'. Supported: {', '.join(SUPPORTED_VIDEO_FORMATS)}", "", "", "", "", "", "", "", None

    try:
        # Step 1: Extract audio from video
        progress(0.1, desc="🎬 Extracting audio from video...")
        audio_wav = extract_audio_from_video(video_path)

        # Step 2: Transcribe using existing Whisper pipeline
        progress(0.3, desc="🎤 Transcribing audio with Whisper...")

        whisper_exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisper.cpp", "main.exe")
        whisper_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisper.cpp", "models", f"ggml-{whisper_model}.bin")

        whisper_command = [whisper_exe, "-m", whisper_model_path, "-f", audio_wav, "-oj"]
        whisper_result = subprocess.run(whisper_command, capture_output=True, text=True)
        if whisper_result.returncode != 0:
            raise RuntimeError(f"Transcription failed. Please check your Whisper model.\n{whisper_result.stderr[:300]}")

        output_json = audio_wav + ".json"
        if not os.path.exists(output_json):
            raise RuntimeError("Transcription output not found.")

        with open(output_json, "r", encoding="utf-8") as f:
            whisper_data = json.load(f)

        # Speaker diarization (reuse existing logic from translate_and_summarize)
        transcript_lines = []
        if hf_token and hf_token.strip():
            try:
                diar_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token.strip())
                if torch.cuda.is_available():
                    diar_pipeline.to(torch.device("cuda"))
                diarization = diar_pipeline(audio_wav)

                for w_seg in whisper_data.get("transcription", []):
                    w_start = w_seg["offsets"]["from"] / 1000.0
                    w_end = w_seg["offsets"]["to"] / 1000.0
                    w_text = w_seg["text"].strip()
                    if not w_text:
                        continue
                    max_overlap, assigned_speaker = 0.0, "Unknown"
                    for turn, _, speaker in diarization.itertracks(yield_label=True):
                        overlap = max(0, min(w_end, turn.end) - max(w_start, turn.start))
                        if overlap > max_overlap:
                            max_overlap, assigned_speaker = overlap, speaker
                    transcript_lines.append(f"[{assigned_speaker}] {w_text}")
            except Exception as e:
                print(f"Diarization failed for video: {e}")
                transcript_lines = [seg["text"].strip() for seg in whisper_data.get("transcription", [])]
        else:
            transcript_lines = [seg["text"].strip() for seg in whisper_data.get("transcription", [])]

        transcript = "\n".join(transcript_lines)

        if not transcript.strip():
            raise RuntimeError("No speech detected in the video audio.")

        progress(0.5, desc="✅ Transcription complete. Generating summary...")

        # Step 3: Summarize using template pipeline
        progress(0.6, desc="📝 Generating summary...")
        summary = summarize_with_template(llm_model, transcript, template, context or "Video Meeting")
        highlights = extract_smart_highlights(llm_model, transcript)
        structured_actions = extract_structured_action_items(llm_model, transcript, template)

        # Step 4: Generate structured notes, action items, decisions, risks, deadlines
        progress(0.8, desc="📋 Generating other notes...")
        structured_notes, action_items, decisions, risks, deadlines = generate_structured_notes(llm_model, transcript)

        # Save to DB so Titan can access this meeting
        progress(0.95, desc="💾 Saving to database...")
        meeting_id = save_meeting_to_db(context or "Video Upload", whisper_model, llm_model, transcript, summary, meeting_type="Video", original_file_path=video_path, template=template)

        # Save transcript file to outputs
        os.makedirs("outputs", exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        transcript_file = f"outputs/video_transcript_{timestamp}.txt"
        with open(transcript_file, "w", encoding="utf-8") as f:
            f.write(transcript)

        # Cleanup temp files
        # Cleanup
        try: os.remove(audio_wav)
        except: pass
        try:
            if os.path.exists(output_json): os.remove(output_json)
        except: pass

        progress(1.0, desc="✨ Processing complete!")
        return "✅ Processing Complete!", transcript, summary, highlights, structured_actions, structured_notes, action_items, decisions, risks, deadlines, meeting_id

    except Exception as e:
        return f"❌ Error: {str(e)}", "", "", "", "", "", "", "", "", "", None

# --- External Media URL Processing ---

def download_media_from_url(url):
    """Download audio from URL using yt-dlp."""
    os.makedirs("downloads", exist_ok=True)
    outtmpl = os.path.join("downloads", "%(id)s.%(ext)s")
    ydl_opts = {
        'format': 'bestaudio/best', 'outtmpl': outtmpl,
        'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'wav'}],
        'quiet': True, 'no_warnings': True, 'nocheckcertificate': True
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            audio_path = ydl.prepare_filename(info).rsplit('.', 1)[0] + '.wav'
            metadata = {
                'title': info.get('title', 'Unknown'),
                'author': info.get('uploader', 'Unknown'),
                'platform': info.get('extractor', 'Unknown'),
                'duration': info.get('duration', 0)
            }
            return audio_path, metadata, None
    except Exception as e:
        return None, None, f"Download Failed: {str(e)}"

def process_external_link(url, context, whisper_model, llm_model, hf_token, progress=gr.Progress(), template="Enhanced (General)"):
    if not url or not url.strip():
        return "❌ Invalid URL.", "", "", "", "", "", "", "", "", "", None, ""
    progress(0.1, desc="📥 Downloading...")
    audio_wav, metadata, err = download_media_from_url(url.strip())
    if err: return f"❌ {err}", "", "", "", "", "", "", "", "", "", None, ""
    try:
        progress(0.3, desc="🎤 Transcribing...")
        whisper_exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisper.cpp", "main.exe")
        whisper_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisper.cpp", "models", f"ggml-{whisper_model}.bin")
        whisper_command = [whisper_exe, "-m", whisper_model_path, "-f", audio_wav, "-oj"]
        res = subprocess.run(whisper_command, capture_output=True, text=True)
        if res.returncode != 0: raise RuntimeError("Transcription failed.")
        with open(audio_wav + ".json", "r", encoding="utf-8") as f: data = json.load(f)
        transcript = "\n".join([seg["text"].strip() for seg in data.get("transcription", [])])
        progress(0.6, desc="📝 Summarizing...")
        summary = summarize_with_template(llm_model, transcript, template, context or "External Media")
        highlights = extract_smart_highlights(llm_model, transcript)
        structured_actions = extract_structured_action_items(llm_model, transcript, template)
        notes, actions, decisions, risks, deadlines = generate_structured_notes(llm_model, transcript)
        meeting_id = save_meeting_to_db(context or "External Media", whisper_model, llm_model, transcript, summary, meeting_type="External Media", template=template)
        progress(1.0, desc="✨ Complete!")
        return "✅ Complete!", transcript, summary, highlights, structured_actions, notes, actions, decisions, risks, deadlines, meeting_id, f"### Metadata\nTitle: {metadata['title']}"
    except Exception as e:
        return f"❌ Error: {str(e)}", "", "", "", "", "", "", "", "", "", None, ""

# --- Titan Concept Explainer Video Backend ---

def generate_concept_breakdown(llm_model: str, text: str, style: str, language: str) -> dict:
    """Extract key concepts, definitions, and analogies from the text."""
    prompt = (
        f"You are an expert educator. Extract key concepts from the following text.\n"
        f"Simplify the explanations for a '{style}' audience.\n"
        f"Target language for the content is {language}.\n\n"
        f"Return ONLY a valid JSON object with the following structure:\n"
        f"{{\n"
        f"  \"concepts\": [\n"
        f"    {{\n"
        f"      \"title\": \"Concept Name\",\n"
        f"      \"definition\": \"Simple definition\",\n"
        f"      \"analogy_or_example\": \"A simple analogy or example\"\n"
        f"    }}\n"
        f"  ]\n"
        f"}}\n\n"
        f"Text to process:\n{text}"
    )
    res = _call_llm(llm_model, prompt)
    try:
        json_str = re.search(r'\{.*\}', res, re.DOTALL).group(0)
        return json.loads(json_str)
    except:
        return {"concepts": [{"title": "Extraction Failed", "definition": "Could not parse JSON", "analogy_or_example": res[:200]}]}

def generate_storyboard(llm_model: str, concepts_json: dict, target_length: str) -> dict:
    """Generate a scene-by-scene storyboard."""
    scene_count_map = {"30 sec": 3, "1 min": 5, "2 min": 10, "5 min": 25}
    target_scenes = scene_count_map.get(target_length, 5)
    
    prompt = (
        f"You are a video producer. Create a storyboard based on these concepts:\n"
        f"{json.dumps(concepts_json)}\n\n"
        f"The video needs exactly {target_scenes} scenes.\n"
        f"Return ONLY a valid JSON object with this structure:\n"
        f"{{\n"
        f"  \"scenes\": [\n"
        f"    {{\n"
        f"      \"title\": \"Scene Title\",\n"
        f"      \"bullet_points\": [\"Point 1\", \"Point 2\"],\n"
        f"      \"narration\": \"The script that the voiceover will read for this scene.\"\n"
        f"    }}\n"
        f"  ]\n"
        f"}}\n"
    )
    res = _call_llm(llm_model, prompt)
    try:
        json_str = re.search(r'\{.*\}', res, re.DOTALL).group(0)
        return json.loads(json_str)
    except:
        return {"scenes": [{"title": "Error", "bullet_points": ["Failed to generate storyboard."], "narration": "There was an error generating the storyboard."}]}

def generate_slide_image(scene: dict, output_path: str):
    """Generate a simple 1920x1080 slide image using Pillow."""
    W, H = 1920, 1080
    # Dark mode gradient background
    img = Image.new('RGB', (W, H), color=(30, 30, 36))
    draw = ImageDraw.Draw(img)
    
    # Try to load fonts, fallback to default
    try:
        title_font = ImageFont.truetype("arialbd.ttf", 90)
        bullet_font = ImageFont.truetype("arial.ttf", 60)
    except:
        title_font = ImageFont.load_default()
        bullet_font = ImageFont.load_default()
        
    title = scene.get("title", "")
    bullets = scene.get("bullet_points", [])
    
    # Draw Title (centered horizontally, near top)
    draw.text((100, 150), title, fill=(255, 200, 50), font=title_font)
    
    # Draw underline
    draw.line([(100, 270), (1820, 270)], fill=(255, 255, 255), width=5)
    
    # Draw Bullets
    y_pos = 380
    for bullet in bullets:
        # Simple word wrap for bullets
        wrapper = textwrap.TextWrapper(width=50)
        lines = wrapper.wrap(bullet)
        draw.text((150, y_pos), "•", fill=(100, 200, 255), font=bullet_font)
        for line in lines:
            draw.text((220, y_pos), line, fill=(240, 240, 240), font=bullet_font)
            y_pos += 80
        y_pos += 40 # extra space between bullets
        
    img.save(output_path)
    return output_path

def generate_scene_audio(text: str, language: str, voice_gender: str, output_path: str):
    """Generate TTS audio using gTTS (same as TTS playback feature)."""
    lang_map = {"English": "en", "Tamil": "ta", "Hindi": "hi"}
    lang_code = lang_map.get(language, "en")
    
    # gTTS doesn't support male/female selection natively, so voice_gender is a placeholder
    try:
        tts = gTTS(text=text, lang=lang_code, slow=False)
        tts.save(output_path)
        return output_path
    except Exception as e:
        print(f"TTS Error: {e}")
        return None

def generate_quiz(llm_model: str, concepts_json: dict) -> dict:
    """Generate a 5-question multiple choice quiz."""
    prompt = (
        f"Generate a 5-question multiple choice quiz based on these concepts:\n"
        f"{json.dumps(concepts_json)}\n\n"
        f"Return ONLY a valid JSON object with this structure:\n"
        f"{{\n"
        f"  \"quiz\": [\n"
        f"    {{\n"
        f"      \"question\": \"Question text\",\n"
        f"      \"options\": [\"A\", \"B\", \"C\", \"D\"],\n"
        f"      \"answer\": \"Correct option exactly as it appears in the options list\",\n"
        f"      \"explanation\": \"Why this is the correct answer\"\n"
        f"    }}\n"
        f"  ]\n"
        f"}}\n"
    )
    res = _call_llm(llm_model, prompt)
    try:
        json_str = re.search(r'\{.*\}', res, re.DOTALL).group(0)
        return json.loads(json_str)
    except:
        return {"quiz": []}

def build_explainer_video(llm_model, source_text, style, length, language, voice, progress=gr.Progress()):
    if not source_text or not source_text.strip():
        return "❌ Please provide source material.", None, None, None
        
    os.makedirs("outputs/explainer", exist_ok=True)
    temp_dir = f"outputs/explainer/{int(time.time())}"
    os.makedirs(temp_dir, exist_ok=True)
    
    try:
        # Step 1: Breakdown
        progress(0.1, desc="🧠 Analyzing concepts...")
        concepts = generate_concept_breakdown(llm_model, source_text, style, language)
        
        # Step 2: Storyboard
        progress(0.3, desc="📝 Writing storyboard...")
        storyboard = generate_storyboard(llm_model, concepts, length)
        
        # Step 3: Assets & Audio
        progress(0.5, desc="🎨 Generating slides & voiceover...")
        clips = []
        for i, scene in enumerate(storyboard.get("scenes", [])):
            img_path = os.path.join(temp_dir, f"scene_{i}.png")
            generate_slide_image(scene, img_path)
            
            audio_path = os.path.join(temp_dir, f"scene_{i}.mp3")
            narration = scene.get("narration", "")
            if not narration.strip():
                narration = scene.get("title", "Scene")
            
            generated_audio = generate_scene_audio(narration, language, voice, audio_path)
            
            if generated_audio:
                audio_clip = mp.AudioFileClip(generated_audio)
                duration = audio_clip.duration + 0.5 # 0.5s pause
                img_clip = mp.ImageClip(img_path).with_duration(duration)
                img_clip = img_clip.with_audio(audio_clip)
                clips.append(img_clip)
            else:
                # Fallback if TTS fails
                img_clip = mp.ImageClip(img_path).with_duration(5)
                clips.append(img_clip)
                
        # Step 4: Final Video Assembly
        progress(0.8, desc="🎬 Rendering final video (this may take a minute)...")
        final_video = mp.concatenate_videoclips(clips, method="compose")
        output_video_path = f"outputs/explainer_video_{int(time.time())}.mp4"
        final_video.write_videofile(output_video_path, fps=24, codec="libx264", audio_codec="aac", logger=None)
        
        # Cleanup clips memory
        for c in clips:
            c.close()
        final_video.close()
        
        # Step 5: Quiz Generation
        progress(0.9, desc="❓ Generating Quiz...")
        quiz = generate_quiz(llm_model, concepts)
        
        # Format outputs for display
        storyboard_display = json.dumps(storyboard, indent=2)
        quiz_display = json.dumps(quiz, indent=2)
        
        # Save to DB
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        c.execute("INSERT INTO explainer_videos (timestamp, source_text, learning_mode, video_length, concepts_json, storyboard_json, video_path, quiz_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                 (ts, source_text, style, length, json.dumps(concepts), json.dumps(storyboard), output_video_path, json.dumps(quiz)))
        conn.commit()
        conn.close()
        
        progress(1.0, desc="✨ Video Complete!")
        return output_video_path, storyboard_display, quiz_display, "✅ Complete!"
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, "", "", f"❌ Error: {str(e)}"
    finally:
        # Cleanup temp directory
        shutil.rmtree(temp_dir, ignore_errors=True)



# --- UI Setup ---
if __name__ == "__main__":
    ollama_models = get_available_models()
    whisper_models = get_available_whisper_models()

    with gr.Blocks(title="Meeting Summarizer", analytics_enabled=False) as demo:
        # Store state for active meeting
        meeting_state = gr.State(None)
        
        gr.Markdown("# 🎙️ AI-Powered Meeting Summarizer with Titan")
        
        with gr.Tabs():
            with gr.Tab("New Meeting"):
                with gr.Row():
                    # Left Column: Inputs
                    with gr.Column(scale=1):
                        audio_input = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Upload or Record an audio file")
                        context_input = gr.Textbox(label="Context (optional)", placeholder="Provide additional context for the summary")
                        whisper_model_input = gr.Dropdown(choices=whisper_models, label="Select Whisper model", value=whisper_models[0] if whisper_models else None)
                        llm_model_input = gr.Dropdown(choices=ollama_models, label="Select summarization model", value=ollama_models[0] if ollama_models else None)
                        hf_token_input = gr.Textbox(label="HuggingFace Token (for Diarization)", placeholder="hf_...", type="password")
                        submit_btn = gr.Button("Summarize Meeting", variant="primary")
                        transcript_output = gr.File(label="Download Transcript")
                        
                    # Right Column: Outputs & Titan
                    with gr.Column(scale=2):
                        summary_output = gr.Textbox(label="Meeting Summary", lines=6)
                        
                        with gr.Row():
                            dl_format_1 = gr.Dropdown(choices=["txt", "md", "docx", "pdf"], value="txt", label="Export Format", scale=1)
                            dl_summary_btn_1 = gr.Button("Download Summary", scale=1)
                        dl_file_1 = gr.File(label="Exported File", visible=True)
                        
                        dl_summary_btn_1.click(lambda text, fmt: export_content(text, "meeting_summary", fmt), inputs=[summary_output, dl_format_1], outputs=dl_file_1)
                        
                        # --- TTS Feature: Listen Mode for New Meeting ---
                        with gr.Accordion("🔊 Listen Mode — Text-to-Speech", open=False):
                            with gr.Row():
                                tts_speed_1 = gr.Dropdown(choices=["Slow", "Normal", "Fast"], value="Normal", label="Voice Speed", scale=1)
                                tts_voice_1 = gr.Dropdown(choices=["Female (Default)"], value="Female (Default)", label="Voice Style", info="gTTS uses a single voice per language", scale=1)
                            with gr.Row():
                                tts_play_summary_1 = gr.Button("🔊 Play Summary", variant="secondary")
                            tts_status_1 = gr.Textbox(label="TTS Status", interactive=False, lines=1)
                            tts_audio_1 = gr.Audio(label="Audio Player", type="filepath", interactive=False)
                            tts_download_1 = gr.File(label="Download Generated Speech")
                            
                            tts_play_summary_1.click(
                                fn=tts_play_handler,
                                inputs=[summary_output, gr.State("Summary"), tts_speed_1, tts_voice_1],
                                outputs=[tts_audio_1, tts_download_1, tts_status_1]
                            )
                        
                        gr.Markdown("---")
                        gr.Markdown("### 🤖 Titan AI Assistant")
                        personality_input = gr.Dropdown(choices=list(PERSONALITIES.keys()), value="Professional", label="Titan Personality")
                        
                        chatbot = gr.Chatbot(label="Chat with Titan", height=300)
                        
                        # Quick Action Buttons
                        with gr.Row():
                            btn_action_items = gr.Button("Action Items")
                            btn_deadlines = gr.Button("Deadlines")
                            btn_risks = gr.Button("Risks")
                            btn_decisions = gr.Button("Decisions")
                            btn_tasks = gr.Button("Assigned Tasks")
                            btn_mom = gr.Button("MOM Generator")
                            
                        with gr.Row():
                            msg_input = gr.Textbox(placeholder="Ask Titan about the meeting...", label="Message Titan", show_label=False, scale=4)
                            send_btn = gr.Button("Send", variant="primary", scale=1)
                
                # Handlers for New Meeting
                submit_btn.click(
                    fn=gradio_app,
                    inputs=[audio_input, context_input, whisper_model_input, llm_model_input, hf_token_input],
                    outputs=[summary_output, transcript_output, meeting_state]
                ).then(
                    fn=lambda: [], inputs=None, outputs=[chatbot]  # Clear chat on new meeting
                )
                
                # Chat Handlers
                def user_msg(msg, history): return "", (history or []) + [{"role": "user", "content": msg}]
                
                send_btn.click(user_msg, [msg_input, chatbot], [msg_input, chatbot], queue=False).then(
                    chat_with_titan, [chatbot, meeting_state, personality_input, llm_model_input], [chatbot]
                )
                msg_input.submit(user_msg, [msg_input, chatbot], [msg_input, chatbot], queue=False).then(
                    chat_with_titan, [chatbot, meeting_state, personality_input, llm_model_input], [chatbot]
                )
                
                # Quick Action Routing
                quick_actions = [
                    (btn_action_items, "What were the action items?"),
                    (btn_deadlines, "Are there any deadlines mentioned?"),
                    (btn_risks, "What are the risks discussed?"),
                    (btn_decisions, "What decisions were made?"),
                    (btn_tasks, "Who was assigned to which tasks?"),
                    (btn_mom, "Generate the Minutes of Meeting (MOM).")
                ]
                
                for btn, prompt in quick_actions:
                    btn.click(lambda h, p=prompt: ("", (h or []) + [{"role": "user", "content": p}]), inputs=[chatbot], outputs=[msg_input, chatbot], queue=False).then(
                        chat_with_titan, [chatbot, meeting_state, personality_input, llm_model_input], [chatbot]
                    )

            # Tab 2: Live Meeting Assistant
            with gr.Tab("Live Meeting Assistant"):
                with gr.Row():
                    with gr.Column(scale=1):
                        live_url_input = gr.Textbox(label="Meeting URL (Zoom, Google Meet, Teams, etc.)", placeholder="https://meet.google.com/xxx-xxxx-xxx")
                        live_whisper_model = gr.Dropdown(choices=whisper_models, label="Whisper Model", value=whisper_models[0] if whisper_models else None)
                        live_llm_model = gr.Dropdown(choices=ollama_models, label="LLM Model", value=ollama_models[0] if ollama_models else None)
                        
                        start_live_btn = gr.Button("Start Tracking", variant="primary")
                        stop_live_btn = gr.Button("Stop Tracking", variant="stop")
                        
                        live_status = gr.Textbox(label="Meeting Status", value="Ended", interactive=False)
                        
                    with gr.Column(scale=2):
                        live_transcript_panel = gr.Textbox(label="Live Transcript", lines=10, interactive=False)
                        live_notes_panel = gr.Textbox(label="Live Notes & Action Items", lines=10, interactive=False)
                        
                        with gr.Row():
                            dl_format_live = gr.Dropdown(choices=["txt", "md", "docx", "pdf"], value="txt", label="Export Format", scale=1)
                            dl_trans_btn_live = gr.Button("Download Transcript", scale=1)
                            dl_notes_btn_live = gr.Button("Download Notes", scale=1)
                        dl_file_live = gr.File(label="Exported File")
                        
                        # --- TTS Feature: Listen Mode for Live Meeting ---
                        with gr.Accordion("🔊 Listen Mode — Text-to-Speech", open=False):
                            with gr.Row():
                                tts_speed_live = gr.Dropdown(choices=["Slow", "Normal", "Fast"], value="Normal", label="Voice Speed", scale=1)
                                tts_voice_live = gr.Dropdown(choices=["Female (Default)"], value="Female (Default)", label="Voice Style", info="gTTS uses a single voice per language", scale=1)
                            with gr.Row():
                                tts_play_trans_live = gr.Button("🔊 Play Transcript", variant="secondary")
                                tts_play_notes_live = gr.Button("🔊 Play Notes", variant="secondary")
                            tts_status_live = gr.Textbox(label="TTS Status", interactive=False, lines=1)
                            tts_audio_live = gr.Audio(label="Audio Player", type="filepath", interactive=False)
                            tts_download_live = gr.File(label="Download Generated Speech")
                            
                            tts_play_trans_live.click(
                                fn=tts_play_handler,
                                inputs=[live_transcript_panel, gr.State("Transcript"), tts_speed_live, tts_voice_live],
                                outputs=[tts_audio_live, tts_download_live, tts_status_live]
                            )
                            tts_play_notes_live.click(
                                fn=tts_play_handler,
                                inputs=[live_notes_panel, gr.State("Notes"), tts_speed_live, tts_voice_live],
                                outputs=[tts_audio_live, tts_download_live, tts_status_live]
                            )
                
                start_live_btn.click(
                    fn=live_tracker_generator,
                    inputs=[live_url_input, live_whisper_model, live_llm_model],
                    outputs=[live_status, live_transcript_panel, live_notes_panel]
                )
                stop_live_btn.click(
                    fn=stop_tracker_action,
                    inputs=[live_llm_model],
                    outputs=[live_status]
                )
                dl_trans_btn_live.click(lambda text, fmt: export_content(text, "live_transcript", fmt), inputs=[live_transcript_panel, dl_format_live], outputs=dl_file_live)
                dl_notes_btn_live.click(lambda text, fmt: export_content(text, "live_notes", fmt), inputs=[live_notes_panel, dl_format_live], outputs=dl_file_live)

            # Tab 3: Upload Transcript
            with gr.Tab("Upload Transcript"):
                with gr.Row():
                    with gr.Column(scale=1):
                        upload_file = gr.File(label="Upload Transcript (.txt, .md, .docx)", file_types=[".txt", ".md", ".docx"])
                        paste_transcript_input = gr.Textbox(label="Paste Transcript Manually", placeholder="Paste your transcript here...", lines=5)
                        upload_llm_model = gr.Dropdown(choices=ollama_models, label="LLM Model", value=ollama_models[0] if ollama_models else None)
                        upload_btn = gr.Button("Process Transcript", variant="primary")
                        
                    with gr.Column(scale=2):
                        upload_summary = gr.Textbox(label="Generated Summary", lines=8)
                        upload_action_items = gr.Textbox(label="Structured Notes & Action Items", lines=8)
                        
                        with gr.Row():
                            dl_format_up = gr.Dropdown(choices=["txt", "md", "docx", "pdf"], value="txt", label="Export Format", scale=1)
                            dl_summary_btn_up = gr.Button("Download Summary", scale=1)
                            dl_actions_btn_up = gr.Button("Download Action Items", scale=1)
                        dl_file_up = gr.File(label="Exported File")
                        
                        # --- TTS Feature: Listen Mode for Upload Transcript ---
                        with gr.Accordion("🔊 Listen Mode — Text-to-Speech", open=False):
                            with gr.Row():
                                tts_speed_up = gr.Dropdown(choices=["Slow", "Normal", "Fast"], value="Normal", label="Voice Speed", scale=1)
                                tts_voice_up = gr.Dropdown(choices=["Female (Default)"], value="Female (Default)", label="Voice Style", info="gTTS uses a single voice per language", scale=1)
                            with gr.Row():
                                tts_play_summary_up = gr.Button("🔊 Play Summary", variant="secondary")
                                tts_play_actions_up = gr.Button("🔊 Play Action Items", variant="secondary")
                            tts_status_up = gr.Textbox(label="TTS Status", interactive=False, lines=1)
                            tts_audio_up = gr.Audio(label="Audio Player", type="filepath", interactive=False)
                            tts_download_up = gr.File(label="Download Generated Speech")
                            
                            tts_play_summary_up.click(
                                fn=tts_play_handler,
                                inputs=[upload_summary, gr.State("Summary"), tts_speed_up, tts_voice_up],
                                outputs=[tts_audio_up, tts_download_up, tts_status_up]
                            )
                            tts_play_actions_up.click(
                                fn=tts_play_handler,
                                inputs=[upload_action_items, gr.State("Action Items"), tts_speed_up, tts_voice_up],
                                outputs=[tts_audio_up, tts_download_up, tts_status_up]
                            )
                        
                upload_btn.click(
                    fn=handle_transcript_upload,
                    inputs=[upload_file, paste_transcript_input, upload_llm_model],
                    outputs=[upload_summary, upload_action_items, meeting_state]
                )
                dl_summary_btn_up.click(lambda text, fmt: export_content(text, "meeting_summary", fmt), inputs=[upload_summary, dl_format_up], outputs=dl_file_up)
                dl_actions_btn_up.click(lambda text, fmt: export_content(text, "action_items", fmt), inputs=[upload_action_items, dl_format_up], outputs=dl_file_up)

            # Tab 4: Upload Video (NEW — Video Upload Processing)
            with gr.Tab("Upload Video"):
                with gr.Row():
                    # Left Column: Video input controls
                    with gr.Column(scale=1):
                        video_input = gr.Video(label="Upload Video (.mp4, .mov, .avi, .mkv, .webm)", sources=["upload"])
                        video_context_input = gr.Textbox(label="Context (optional)", placeholder="Describe the meeting context...")
                        video_whisper_model = gr.Dropdown(choices=whisper_models, label="Whisper Model", value=whisper_models[0] if whisper_models else None)
                        video_llm_model = gr.Dropdown(choices=ollama_models, label="Summarization Model", value=ollama_models[0] if ollama_models else None)
                        video_hf_token = gr.Textbox(label="HuggingFace Token (for Diarization)", placeholder="hf_...", type="password")
                        video_process_btn = gr.Button("Process Video", variant="primary")
                        video_status = gr.Textbox(label="Processing Status", value="Ready", interactive=False)

                    # Right Column: Output panels
                    with gr.Column(scale=2):
                        video_transcript_output = gr.Textbox(label="Transcript", lines=10, interactive=False)
                        video_summary_output = gr.Textbox(label="Summary", lines=8, interactive=False)
                        video_notes_output = gr.Textbox(label="Structured Notes", lines=8, interactive=False)
                        video_actions_output = gr.Textbox(label="Action Items", lines=6, interactive=False)
                        video_decisions_output = gr.Textbox(label="Decisions", lines=6, interactive=False)
                        video_risks_output = gr.Textbox(label="Risks & Concerns", lines=6, interactive=False)
                        video_deadlines_output = gr.Textbox(label="Deadlines", lines=6, interactive=False)

                        with gr.Row():
                            dl_format_vid = gr.Dropdown(choices=["txt", "md", "docx", "pdf"], value="txt", label="Export Format", scale=1)
                            dl_transcript_btn_vid = gr.Button("Download Transcript", scale=1)
                            dl_summary_btn_vid = gr.Button("Download Summary", scale=1)
                            dl_notes_btn_vid = gr.Button("Download Notes", scale=1)
                            dl_actions_btn_vid = gr.Button("Download Action Items", scale=1)
                        dl_file_vid = gr.File(label="Exported File")
                        
                        # --- TTS Feature: Listen Mode for Video Upload ---
                        with gr.Accordion("🔊 Listen Mode — Text-to-Speech", open=False):
                            with gr.Row():
                                tts_speed_vid = gr.Dropdown(choices=["Slow", "Normal", "Fast"], value="Normal", label="Voice Speed", scale=1)
                                tts_voice_vid = gr.Dropdown(choices=["Female (Default)"], value="Female (Default)", label="Voice Style", info="gTTS uses a single voice per language", scale=1)
                            with gr.Row():
                                tts_play_trans_vid = gr.Button("🔊 Play Transcript", variant="secondary")
                                tts_play_summary_vid = gr.Button("🔊 Play Summary", variant="secondary")
                                tts_play_notes_vid = gr.Button("🔊 Play Notes", variant="secondary")
                            with gr.Row():
                                tts_play_actions_vid = gr.Button("🔊 Play Action Items", variant="secondary")
                                tts_play_decisions_vid = gr.Button("🔊 Play Decisions", variant="secondary")
                            with gr.Row():
                                tts_play_risks_vid = gr.Button("🔊 Play Risks", variant="secondary")
                                tts_play_deadlines_vid = gr.Button("🔊 Play Deadlines", variant="secondary")
                            tts_status_vid = gr.Textbox(label="TTS Status", interactive=False, lines=1)
                            tts_audio_vid = gr.Audio(label="Audio Player", type="filepath", interactive=False)
                            tts_download_vid = gr.File(label="Download Generated Speech")
                            
                            tts_play_trans_vid.click(
                                fn=tts_play_handler,
                                inputs=[video_transcript_output, gr.State("Transcript"), tts_speed_vid, tts_voice_vid],
                                outputs=[tts_audio_vid, tts_download_vid, tts_status_vid]
                            )
                            tts_play_summary_vid.click(
                                fn=tts_play_handler,
                                inputs=[video_summary_output, gr.State("Summary"), tts_speed_vid, tts_voice_vid],
                                outputs=[tts_audio_vid, tts_download_vid, tts_status_vid]
                            )
                            tts_play_notes_vid.click(
                                fn=tts_play_handler,
                                inputs=[video_notes_output, gr.State("Notes"), tts_speed_vid, tts_voice_vid],
                                outputs=[tts_audio_vid, tts_download_vid, tts_status_vid]
                            )
                            tts_play_actions_vid.click(
                                fn=tts_play_handler,
                                inputs=[video_actions_output, gr.State("Action Items"), tts_speed_vid, tts_voice_vid],
                                outputs=[tts_audio_vid, tts_download_vid, tts_status_vid]
                            )
                            tts_play_decisions_vid.click(
                                fn=tts_play_handler,
                                inputs=[video_decisions_output, gr.State("Decisions"), tts_speed_vid, tts_voice_vid],
                                outputs=[tts_audio_vid, tts_download_vid, tts_status_vid]
                            )
                            tts_play_risks_vid.click(
                                fn=tts_play_handler,
                                inputs=[video_risks_output, gr.State("Risks"), tts_speed_vid, tts_voice_vid],
                                outputs=[tts_audio_vid, tts_download_vid, tts_status_vid]
                            )
                            tts_play_deadlines_vid.click(
                                fn=tts_play_handler,
                                inputs=[video_deadlines_output, gr.State("Deadlines"), tts_speed_vid, tts_voice_vid],
                                outputs=[tts_audio_vid, tts_download_vid, tts_status_vid]
                            )

                # Video processing event handler
                video_process_btn.click(
                    fn=process_video_upload,
                    inputs=[video_input, video_context_input, video_whisper_model, video_llm_model, video_hf_token],
                    outputs=[video_status, video_transcript_output, video_summary_output, video_notes_output, video_actions_output, video_decisions_output, video_risks_output, video_deadlines_output, meeting_state]
                )

                # Download handlers (reuse existing export_content)
                dl_transcript_btn_vid.click(lambda text, fmt: export_content(text, "video_transcript", fmt), inputs=[video_transcript_output, dl_format_vid], outputs=dl_file_vid)
                dl_summary_btn_vid.click(lambda text, fmt: export_content(text, "video_summary", fmt), inputs=[video_summary_output, dl_format_vid], outputs=dl_file_vid)
                dl_notes_btn_vid.click(lambda text, fmt: export_content(text, "video_notes", fmt), inputs=[video_notes_output, dl_format_vid], outputs=dl_file_vid)
                dl_actions_btn_vid.click(lambda text, fmt: export_content(text, "video_action_items", fmt), inputs=[video_actions_output, dl_format_vid], outputs=dl_file_vid)

            # Tab 5: Summarize from Link (NotebookLM-like External Media)
            with gr.Tab("Summarize from Link"):
                with gr.Row():
                    # Left Column: URL input & Settings
                    with gr.Column(scale=1):
                        link_input = gr.Textbox(label="Media URL (YouTube, Instagram, X, etc.)", placeholder="https://youtube.com/watch?v=...")
                        link_context_input = gr.Textbox(label="Context (optional)", placeholder="Add context for summarization...")
                        link_whisper_model = gr.Dropdown(choices=whisper_models, label="Whisper Model", value=whisper_models[0] if whisper_models else None)
                        link_llm_model = gr.Dropdown(choices=ollama_models, label="Summarization Model", value=ollama_models[0] if ollama_models else None)
                        link_hf_token = gr.Textbox(label="HuggingFace Token (for Diarization)", placeholder="hf_...", type="password")
                        link_process_btn = gr.Button("Process Link", variant="primary")
                        link_status = gr.Textbox(label="Processing Status", value="Ready", interactive=False)
                        link_metadata = gr.Markdown("### 📊 Source Metadata\n*No media processed yet.*")

                    # Right Column: Extracted Content
                    with gr.Column(scale=2):
                        with gr.Accordion("📝 Transcript & Summary", open=True):
                            link_transcript_output = gr.Textbox(label="Transcript", lines=6, interactive=False)
                            link_summary_output = gr.Textbox(label="Summary", lines=4, interactive=False)
                        
                        with gr.Accordion("📋 Structured Output", open=False):
                            link_notes_output = gr.Textbox(label="Structured Notes", lines=4, interactive=False)
                            link_actions_output = gr.Textbox(label="Action Items", lines=3, interactive=False)
                            link_decisions_output = gr.Textbox(label="Key Decisions", lines=3, interactive=False)
                            link_risks_output = gr.Textbox(label="Risks & Concerns", lines=3, interactive=False)
                            link_deadlines_output = gr.Textbox(label="Deadlines", lines=3, interactive=False)

                        with gr.Accordion("📦 Export & Download", open=False):
                            with gr.Row():
                                dl_format_link = gr.Dropdown(choices=["txt", "md", "docx", "pdf"], value="txt", label="Export Format", scale=1)
                                dl_transcript_btn_link = gr.Button("Download Transcript", scale=1)
                                dl_summary_btn_link = gr.Button("Download Summary", scale=1)
                                dl_notes_btn_link = gr.Button("Download Notes", scale=1)
                            dl_file_link = gr.File(label="Exported File")

                        with gr.Accordion("🔊 Listen Mode — Text-to-Speech", open=False):
                            with gr.Row():
                                tts_speed_link = gr.Dropdown(choices=["Slow", "Normal", "Fast"], value="Normal", label="Voice Speed", scale=1)
                                tts_voice_link = gr.Dropdown(choices=["Female (Default)"], value="Female (Default)", label="Voice Style", scale=1)
                            with gr.Row():
                                tts_play_trans_link = gr.Button("🔊 Play Transcript", variant="secondary")
                                tts_play_summary_link = gr.Button("🔊 Play Summary", variant="secondary")
                                tts_play_notes_link = gr.Button("🔊 Play Notes", variant="secondary")
                            with gr.Row():
                                tts_play_actions_link = gr.Button("🔊 Play Actions", variant="secondary")
                                tts_play_decisions_link = gr.Button("🔊 Play Decisions", variant="secondary")
                            tts_status_link = gr.Textbox(label="TTS Status", interactive=False, lines=1)
                            tts_audio_link = gr.Audio(label="Audio Player", type="filepath", interactive=False)
                            tts_download_link = gr.File(label="Download Generated Speech")
                            
                            tts_play_trans_link.click(fn=tts_play_handler, inputs=[link_transcript_output, gr.State("Transcript"), tts_speed_link, tts_voice_link], outputs=[tts_audio_link, tts_download_link, tts_status_link])
                            tts_play_summary_link.click(fn=tts_play_handler, inputs=[link_summary_output, gr.State("Summary"), tts_speed_link, tts_voice_link], outputs=[tts_audio_link, tts_download_link, tts_status_link])
                            tts_play_notes_link.click(fn=tts_play_handler, inputs=[link_notes_output, gr.State("Notes"), tts_speed_link, tts_voice_link], outputs=[tts_audio_link, tts_download_link, tts_status_link])
                            tts_play_actions_link.click(fn=tts_play_handler, inputs=[link_actions_output, gr.State("Action Items"), tts_speed_link, tts_voice_link], outputs=[tts_audio_link, tts_download_link, tts_status_link])
                            tts_play_decisions_link.click(fn=tts_play_handler, inputs=[link_decisions_output, gr.State("Decisions"), tts_speed_link, tts_voice_link], outputs=[tts_audio_link, tts_download_link, tts_status_link])

                link_process_btn.click(
                    fn=process_external_link,
                    inputs=[link_input, link_context_input, link_whisper_model, link_llm_model, link_hf_token],
                    outputs=[link_status, link_transcript_output, link_summary_output, link_notes_output, link_actions_output, link_decisions_output, link_risks_output, link_deadlines_output, meeting_state, link_metadata]
                )
                
                dl_transcript_btn_link.click(lambda text, fmt: export_content(text, "link_transcript", fmt), inputs=[link_transcript_output, dl_format_link], outputs=dl_file_link)
                dl_summary_btn_link.click(lambda text, fmt: export_content(text, "link_summary", fmt), inputs=[link_summary_output, dl_format_link], outputs=dl_file_link)
                dl_notes_btn_link.click(lambda text, fmt: export_content(text, "link_notes", fmt), inputs=[link_notes_output, dl_format_link], outputs=dl_file_link)

            with gr.Tab("🎓 Concept Explainer"):
                gr.Markdown("### 🎓 Titan Concept Explainer Video\nConvert your meeting notes or learning content into short educational videos.")
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### Step 1: Provide Content")
                        explainer_source_text = gr.Textbox(label="Paste Content (Transcript, Notes, Article)", lines=10, placeholder="Paste the text you want to convert into a video here...")
                        
                        gr.Markdown("#### Step 2: Settings")
                        explainer_llm_model = gr.Dropdown(choices=ollama_models, label="LLM Model", value=ollama_models[0] if ollama_models else None)
                        explainer_style = gr.Dropdown(choices=["Beginner", "Student Friendly", "Technical", "Academic", "Interview Prep"], value="Beginner", label="Explanation Style")
                        explainer_length = gr.Dropdown(choices=["30 sec", "1 min", "2 min", "5 min"], value="1 min", label="Video Length")
                        explainer_lang = gr.Dropdown(choices=["English", "Tamil", "Hindi"], value="English", label="Language")
                        explainer_voice = gr.Dropdown(choices=["Female (Default)"], value="Female (Default)", label="Voice")
                        
                        explainer_generate_btn = gr.Button("🎬 Generate Explainer Video", variant="primary")
                        explainer_status = gr.Textbox(label="Status", interactive=False)
                        
                    with gr.Column(scale=2):
                        explainer_video_out = gr.Video(label="Generated Video Preview")
                        
                        with gr.Accordion("📝 Storyboard & Script", open=False):
                            explainer_storyboard_out = gr.Code(label="Storyboard JSON", language="json", interactive=False)
                            
                        with gr.Accordion("❓ Generated Quiz", open=False):
                            explainer_quiz_out = gr.Code(label="Quiz JSON", language="json", interactive=False)
                            
                        with gr.Accordion("🤖 Ask Titan About This Concept", open=False):
                            explainer_chatbot = gr.Chatbot(label="Titan Assistant", height=300)
                            explainer_chat_input = gr.Textbox(label="Ask Titan a question...", placeholder="E.g., Can you explain the second point again?")
                            
                            def explainer_chat(user_msg, history, source_text, llm_model):
                                if not source_text:
                                    history.append({"role": "assistant", "content": "No content provided."})
                                    return "", history
                                prompt = f"You are Titan, an AI tutor. Answer the user's question based ONLY on this text:\n\n{source_text}\n\nQuestion: {user_msg}"
                                res = _call_llm(llm_model, prompt)
                                return "", (history or []) + [{"role": "user", "content": user_msg}, {"role": "assistant", "content": res}]
                                
                            explainer_chat_input.submit(explainer_chat, inputs=[explainer_chat_input, explainer_chatbot, explainer_source_text, explainer_llm_model], outputs=[explainer_chat_input, explainer_chatbot])

                explainer_generate_btn.click(
                    fn=build_explainer_video,
                    inputs=[explainer_llm_model, explainer_source_text, explainer_style, explainer_length, explainer_lang, explainer_voice],
                    outputs=[explainer_video_out, explainer_storyboard_out, explainer_quiz_out, explainer_status]
                )


            with gr.Tab("Calendar Sync"):
                gr.Markdown("### 📅 Smart Calendar Sync + Auto Meeting Detection")
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### Connect Calendar")
                        connect_google_btn = gr.Button("🔗 Connect Google Calendar", variant="primary")
                        connect_outlook_btn = gr.Button("🔗 Connect Outlook Calendar", variant="primary")
                        conn_status_txt = gr.Textbox(label="Connection Status", value="Checking...", interactive=False)
                        
                        gr.Markdown("#### Settings")
                        auto_start_toggle = gr.Checkbox(label="Auto-start on meeting time", value=True)
                        reminders_output = gr.Textbox(label="Upcoming Reminders", lines=3, interactive=False)
                        
                    with gr.Column(scale=2):
                        gr.Markdown("#### Calendar Dashboard")
                        dashboard_stats = gr.Markdown("**Upcoming Meetings:** 0 | **Completed Meetings:** 0")
                        
                        gr.Markdown("#### Upcoming Meetings")
                        upcoming_md = gr.Markdown("Fetching...")
                        
                        gr.Markdown("#### Start Linked Meeting")
                        with gr.Row():
                            linked_meeting_id = gr.Textbox(label="Enter Meeting ID (from table)", scale=1)
                            start_linked_btn = gr.Button("Start Live Summary", variant="primary", scale=1)
                            
                # Auto-refresh timer
                timer = gr.Timer(value=60, active=True)
                
                # Handlers for Calendar Sync
                def handle_google_auth():
                    return auth_google_calendar()
                def handle_outlook_auth():
                    return auth_outlook_calendar()
                    
                connect_google_btn.click(fn=handle_google_auth, outputs=[conn_status_txt])
                connect_outlook_btn.click(fn=handle_outlook_auth, outputs=[conn_status_txt])
                
                def timer_tick(auto_start):
                    # returns upcoming_md, reminders, autostart_url, autostart_title, autostart_id
                    up_md, rem, url, title, evt_id = check_reminders_and_autostart(auto_start)
                    stats = get_calendar_dashboard_stats()
                    status = get_connection_status()
                    
                    return up_md, rem, stats, status
                    
                # Need to use whisper_model and llm_model from scope!
                # Wait, whisper_model and llm_model are inputs in the Gradio app!
                # But timer.tick can only read state if passed as inputs.
                timer.tick(fn=timer_tick, inputs=[auto_start_toggle], outputs=[upcoming_md, reminders_output, dashboard_stats, conn_status_txt])
                
                def manual_start_linked(evt_id, w_model, l_model):
                    if not evt_id: return "Please enter an ID."
                    conn = sqlite3.connect(DB_FILE)
                    c = conn.cursor()
                    c.execute("SELECT meeting_link, title FROM calendar_events WHERE id=?", (evt_id,))
                    row = c.fetchone()
                    conn.close()
                    url = row[0] if row else ""
                    global tracking_state
                    tracking_state["calendar_event_id"] = evt_id
                    start_live_tracking(url, w_model, l_model)
                    return "Switching to Live Meeting Assistant..."
                    
                # We need global input variables that exist in main.py, like whisper_model input.
                start_linked_btn.click(fn=manual_start_linked, inputs=[linked_meeting_id, live_whisper_model, live_llm_model], outputs=[reminders_output])

            with gr.Tab("Meeting History"):
                with gr.Row():
                    # Row 1: Search & Filters
                    with gr.Column(scale=1):
                        search_input = gr.Textbox(label="🔍 Search Meetings", placeholder="Search by title, keyword, or action item...")
                        search_btn = gr.Button("Search")
                    with gr.Column(scale=1):
                        filter_type = gr.Dropdown(choices=["All", "Audio", "Video", "Live Meeting", "Uploaded Transcript", "Manual Transcript"], value="All", label="Meeting Type")
                        filter_date = gr.Dropdown(choices=["All", "Today", "This Week", "This Month"], value="All", label="Date Filter")
                        filter_starred = gr.Checkbox(label="Show Starred Only")
                        filter_btn = gr.Button("Apply Filters")
                
                with gr.Row():
                    # Row 2: Meeting Selection & Controls
                    with gr.Column(scale=1):
                        history_dropdown = gr.Dropdown(choices=get_meeting_history(), label="Select Past Meeting", interactive=True, allow_custom_value=True)
                        with gr.Row():
                            star_btn = gr.Button("⭐ Star / Pin")
                            star_status = gr.Textbox(show_label=False, interactive=False, lines=1)
                        with gr.Row():
                            rename_input = gr.Textbox(placeholder="New Title...", show_label=False, scale=2)
                            rename_btn = gr.Button("Rename", scale=1)
                        with gr.Row():
                            refresh_btn = gr.Button("Refresh History")
                            generate_titles_btn = gr.Button("Generate Missing Titles")
                            generate_titles_status = gr.Textbox(show_label=False, interactive=False, lines=1)
                
                with gr.Row():
                    # Left Column: Metadata, Summary, Transcript, Replay, Export
                    with gr.Column(scale=1):
                        history_metadata = gr.Markdown("### 📋 Metadata\nNo meeting selected.")
                        history_summary = gr.Textbox(label="Summary Viewer", interactive=False, lines=8)
                        history_transcript = gr.Textbox(label="Transcript Viewer", interactive=False, lines=12)
                        
                        # --- Feature 5: Action Item Tracker ---
                        with gr.Accordion("📌 Action Item Tracker", open=False):
                            history_actions = gr.Markdown("No action items tracked.")
                            with gr.Row():
                                extract_actions_btn = gr.Button("Extract Action Items via LLM")
                            extract_actions_status = gr.Textbox(show_label=False, interactive=False)
                            
                        # --- Export Sub-section ---
                        with gr.Accordion("📦 Export & Download", open=False):
                            with gr.Row():
                                dl_format_hist = gr.Dropdown(choices=["txt", "md", "docx", "pdf"], value="txt", label="Format", scale=1)
                                dl_summary_btn_hist = gr.Button("Download Summary", scale=1)
                                dl_trans_btn_hist = gr.Button("Download Transcript", scale=1)
                            dl_file_hist = gr.File(label="Exported Content")
                            
                            gr.Markdown("#### Export Full Package")
                            full_export_btn = gr.Button("Download Full Package (.zip)")
                            full_export_file = gr.File(label="Meeting Package")
                        
                        # --- Existing TTS Listen Mode ---
                        with gr.Accordion("🔊 Listen Mode — Text-to-Speech", open=False):
                            with gr.Row():
                                tts_speed_hist = gr.Dropdown(choices=["Slow", "Normal", "Fast"], value="Normal", label="Voice Speed", scale=1)
                                tts_voice_hist = gr.Dropdown(choices=["Female (Default)"], value="Female (Default)", label="Voice Style", info="gTTS uses a single voice per language", scale=1)
                            with gr.Row():
                                tts_play_summary_hist = gr.Button("🔊 Play Summary", variant="secondary")
                                tts_play_trans_hist = gr.Button("🔊 Play Transcript", variant="secondary")
                            tts_status_hist = gr.Textbox(label="TTS Status", interactive=False, lines=1)
                            tts_audio_hist = gr.Audio(label="Audio Player", type="filepath", interactive=False)
                            tts_download_hist = gr.File(label="Download Generated Speech")

                        # --- Feature 12: Meeting Replay Mode ---
                        with gr.Accordion("🔁 Original Audio Replay", open=False):
                            gr.Markdown("*Note: Only available for new meetings where the original file was retained.*")
                            replay_audio = gr.Audio(label="Replay Original Media", interactive=False)
                            load_replay_btn = gr.Button("Load Replay")

                    # Right Column: Chat, Timeline, Compare, Insights
                    with gr.Column(scale=2):
                        gr.Markdown("### 🤖 Titan Chat History")
                        history_chatbot = gr.Chatbot(label="Titan Assistant", height=300)
                        
                        with gr.Row():
                            hist_msg_input = gr.Textbox(placeholder="Ask Titan about this past meeting...", show_label=False, scale=4)
                            hist_send_btn = gr.Button("Send", variant="primary", scale=1)
                            
                        # --- Feature 6: Timeline View ---
                        with gr.Accordion("📅 Timeline View", open=False):
                            timeline_btn = gr.Button("Refresh Timeline")
                            timeline_output = gr.Markdown("Click refresh to load timeline.")
                            
                        # --- Feature 7: Compare Meetings ---
                        with gr.Accordion("🔍 Compare Two Meetings", open=False):
                            with gr.Row():
                                compare_meeting_a = gr.Dropdown(choices=get_meeting_history(), label="Meeting A")
                                compare_meeting_b = gr.Dropdown(choices=get_meeting_history(), label="Meeting B")
                            compare_btn = gr.Button("Generate Comparison Analysis")
                            compare_output = gr.Textbox(label="Analysis", interactive=False, lines=8)
                            
                        # --- Feature 8: Smart Insights Dashboard ---
                        with gr.Accordion("📊 Smart Insights Dashboard", open=False):
                            insights_btn = gr.Button("Generate Workspace Insights")
                            insights_output = gr.Textbox(label="Analytics", interactive=False, lines=10)

                # --- Event Handlers for History Upgrades ---
                
                # 1. Search & Filters
                def do_search(query):
                    choices = search_meetings(query)
                    return gr.Dropdown(choices=choices, value=None)
                    
                def do_filter(m_type, starred, d_filter):
                    choices = filter_meetings(m_type, starred, d_filter)
                    return gr.Dropdown(choices=choices, value=None)
                    
                search_btn.click(fn=do_search, inputs=[search_input], outputs=[history_dropdown])
                filter_btn.click(fn=do_filter, inputs=[filter_type, filter_starred, filter_date], outputs=[history_dropdown])
                
                # 2. General Controls
                def refresh_all_dropdowns(): 
                    choices = get_meeting_history()
                    return gr.Dropdown(choices=choices), gr.Dropdown(choices=choices), gr.Dropdown(choices=choices)
                
                refresh_btn.click(fn=refresh_all_dropdowns, outputs=[history_dropdown, compare_meeting_a, compare_meeting_b])
                
                # 3. Rename & Generate Titles
                def do_rename(dropdown_val, new_title):
                    if not dropdown_val or not new_title: return gr.Dropdown()
                    if isinstance(dropdown_val, list): return gr.Dropdown()
                    m_id = int(str(dropdown_val).split(" - ")[0])
                    update_meeting_title(m_id, new_title)
                    return refresh_all_dropdowns()[0]
                    
                rename_btn.click(fn=do_rename, inputs=[history_dropdown, rename_input], outputs=[history_dropdown])
                generate_titles_btn.click(fn=backfill_titles, inputs=[llm_model_input], outputs=[generate_titles_status]).then(
                    fn=refresh_all_dropdowns, outputs=[history_dropdown, compare_meeting_a, compare_meeting_b]
                )
                
                # 4. Star/Pin
                def do_star(dropdown_val):
                    if not dropdown_val: return "No meeting selected"
                    if isinstance(dropdown_val, list): return "Please select a single meeting."
                    m_id = int(dropdown_val.split(" - ")[0])
                    return toggle_star_meeting(m_id)
                star_btn.click(fn=do_star, inputs=[history_dropdown], outputs=[star_status])
                
                # 5. Load Meeting Details (Extended for Metadata & Action Items)
                def load_extended_details(meeting_dropdown_val):
                    empty = "Summary not found.", "Transcript not found.", None, [], "No metadata.", "No action items tracked."
                    if not meeting_dropdown_val:
                        return empty
                    # Guard: Gradio may pass the choices list when the value is not in choices
                    if isinstance(meeting_dropdown_val, list):
                        return empty
                    try:
                        m_id = int(str(meeting_dropdown_val).split(" - ")[0])
                    except (ValueError, IndexError):
                        return empty
                    summ, trans, _, chat = load_meeting_details(meeting_dropdown_val)
                    meta = get_meeting_metadata(m_id)
                    actions = format_action_items_display(m_id)
                    return summ, trans, m_id, chat, meta, actions

                history_dropdown.change(
                    fn=load_extended_details,
                    inputs=[history_dropdown],
                    outputs=[history_summary, history_transcript, meeting_state, history_chatbot, history_metadata, history_actions]
                )
                
                # 6. Action Items
                def do_extract_actions(m_id, llm, trans):
                    status = extract_and_save_action_items(m_id, llm, trans)
                    return status, format_action_items_display(m_id)
                    
                extract_actions_btn.click(
                    fn=do_extract_actions, 
                    inputs=[meeting_state, llm_model_input, history_transcript], 
                    outputs=[extract_actions_status, history_actions]
                )
                
                # 7. Timeline, Compare, Insights
                timeline_btn.click(fn=get_timeline_view, outputs=[timeline_output])
                
                def do_compare(m_a, m_b, llm):
                    if not m_a or not m_b: return "Select both meetings."
                    id_a = int(m_a.split(" - ")[0])
                    id_b = int(m_b.split(" - ")[0])
                    return compare_meetings(id_a, id_b, llm)
                
                compare_btn.click(fn=do_compare, inputs=[compare_meeting_a, compare_meeting_b, llm_model_input], outputs=[compare_output])
                insights_btn.click(fn=generate_insights, inputs=[llm_model_input], outputs=[insights_output])
                
                # 8. Full Export
                full_export_btn.click(fn=export_full_meeting_package, inputs=[meeting_state], outputs=[full_export_file])
                
                # 9. Replay
                def load_replay(m_id):
                    if not m_id: return None
                    conn = sqlite3.connect(DB_FILE)
                    c = conn.cursor()
                    c.execute("SELECT original_file_path FROM meetings WHERE id=?", (m_id,))
                    row = c.fetchone()
                    conn.close()
                    if row and row[0] and os.path.exists(row[0]):
                        return row[0]
                    return None
                load_replay_btn.click(fn=load_replay, inputs=[meeting_state], outputs=[replay_audio])
                
                # 10. Existing Handlers
                dl_summary_btn_hist.click(lambda text, fmt: export_content(text, "meeting_summary", fmt), inputs=[history_summary, dl_format_hist], outputs=dl_file_hist)
                dl_trans_btn_hist.click(lambda text, fmt: export_content(text, "meeting_transcript", fmt), inputs=[history_transcript, dl_format_hist], outputs=dl_file_hist)
                
                tts_play_summary_hist.click(
                    fn=tts_play_handler,
                    inputs=[history_summary, gr.State("Summary"), tts_speed_hist, tts_voice_hist],
                    outputs=[tts_audio_hist, tts_download_hist, tts_status_hist]
                )
                tts_play_trans_hist.click(
                    fn=tts_play_handler,
                    inputs=[history_transcript, gr.State("Transcript"), tts_speed_hist, tts_voice_hist],
                    outputs=[tts_audio_hist, tts_download_hist, tts_status_hist]
                )
                
                # Allow chatting inside history tab
                def user_msg(msg, history): return "", (history or []) + [{"role": "user", "content": msg}]
                hist_send_btn.click(user_msg, [hist_msg_input, history_chatbot], [hist_msg_input, history_chatbot], queue=False).then(
                    chat_with_titan, [history_chatbot, meeting_state, personality_input, llm_model_input], [history_chatbot]
                )
                hist_msg_input.submit(user_msg, [hist_msg_input, history_chatbot], [hist_msg_input, history_chatbot], queue=False).then(
                    chat_with_titan, [history_chatbot, meeting_state, personality_input, llm_model_input], [history_chatbot]
                )

    demo.launch(debug=True, share=True, theme=gr.themes.Soft())