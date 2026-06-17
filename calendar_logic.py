import os
import sqlite3
import datetime
import json
import re
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
import msal
from dateutil.parser import parse as parse_date

# Assuming DB_FILE is defined in main.py
DB_FILE = "summarizer_db.sqlite"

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
