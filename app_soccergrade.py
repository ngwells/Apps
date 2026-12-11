import datetime
from datetime import datetime as dt, timezone
import io
import json
import math
import os
import re
import base64
import random
import secrets
import hashlib
from flask import Flask, jsonify, request, render_template_string, session, redirect, url_for, send_file
from flask_caching import Cache
from mistralai.client import Mistral
import numpy as np
import pandas as pd
import psycopg
from psycopg.rows import dict_row
import requests
from sklearn.metrics.pairwise import cosine_similarity
from wordcloud import WordCloud, STOPWORDS
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
import plotly.graph_objects as go
import plotly.express as px
import gc

# Google Gmail API imports
from email.mime.text import MIMEText
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

from flask import send_from_directory
from werkzeug.utils import secure_filename

ALLOWED_VIDEO_EXTENSIONS = {
    "mp4", "m4v", "mov", "webm", "avi", "mkv",
    "wmv", "flv", "3gp", "3g2", "mpeg", "mpg",
    "m2v", "ts", "mts", "m2ts", "ogv", "ogg", "f4v", "asf", "vob",
}

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "soccer-grade-secret-automation-key")

# Cache & DB Configuration
app.config["CACHE_TYPE"] = "FileSystemCache"
app.config["CACHE_DIR"] = os.path.join(app.instance_path, "flask_cache")
app.config["CACHE_DEFAULT_TIMEOUT"] = 3600
cache = Cache(app)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax')

DATABASE_URL = os.environ.get("DATABASE_URL", "")
SESSIONS_TABLE = "public.user_sessions"
USERS_TABLE = 'public."user"'
REMEMBER_TOKENS_TABLE = "public.remember_tokens"

db_url = DATABASE_URL
if db_url:
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql://", 1)

    if "sslmode" not in db_url:
        separator = "&" if "?" in db_url else "?"
        db_url = f"{db_url}{separator}sslmode=require"

app.config['SQLALCHEMY_DATABASE_URI'] = db_url
db = SQLAlchemy(app)

API_KEY = os.environ.get("MISTRAL_API_KEY")
client = Mistral(api_key=API_KEY) if API_KEY else None

API_KEY2 = os.environ.get("GEMINI_API_KEY")
client2 = genai.Client(api_key=API_KEY2) if API_KEY2 else None


# --- User Model ---
class User(UserMixin, db.Model):
    __tablename__ = 'user'
    id = db.Column(db.String, primary_key=True, server_default=db.text("gen_random_uuid()"))
    first_name = db.Column(db.String(50), nullable=False)
    last_name = db.Column(db.String(50), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(256), nullable=False)
    agreement = db.Column(db.Boolean, default=False, nullable=False)
    paid = db.Column(db.Boolean, default=False, nullable=False)
    verified = db.Column(db.Boolean, default=False, nullable=False)
    times_logged_in = db.Column(db.Integer, default=0, nullable=False)
    last_log_in = db.Column(db.DateTime(timezone=True))
    created_at = db.Column(db.DateTime(timezone=True), server_default=db.func.now())

# --- OTP Helper Store Model ---
class OTPCode(db.Model):
    __tablename__ = 'otp_codes'
    email = db.Column(db.String(120), primary_key=True)
    code = db.Column(db.String(6), nullable=False)
    expires_at = db.Column(db.DateTime(timezone=True), nullable=False)

# --- Remember Token Model ---
class RememberToken(db.Model):
    __tablename__ = 'remember_tokens'
    id = db.Column(db.String, primary_key=True, server_default=db.text("gen_random_uuid()"))
    user_id = db.Column(db.String, db.ForeignKey('user.id', ondelete='CASCADE'), nullable=False)
    token_hash = db.Column(db.String(256), unique=True, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), server_default=db.func.now())
    expires_at = db.Column(db.DateTime(timezone=True), nullable=False)

with app.app_context():
    db.create_all()


# --- Device Token Helpers ---
def is_device_remembered(user_id):
    """Checks if incoming request has a valid, unexpired remember_device cookie."""
    cookie_token = request.cookies.get("remember_device")
    if not cookie_token:
        return False

    hashed_cookie = hashlib.sha256(cookie_token.encode('utf-8')).hexdigest()
    token_entry = RememberToken.query.filter_by(token_hash=hashed_cookie).first()

    if not token_entry or str(token_entry.user_id) != str(user_id):
        return False

    now = datetime.datetime.now(datetime.timezone.utc)
    expires_at = token_entry.expires_at if token_entry.expires_at.tzinfo else token_entry.expires_at.replace(tzinfo=datetime.timezone.utc)

    if expires_at.timestamp() < now.timestamp():
        db.session.delete(token_entry)
        db.session.commit()
        return False

    return True



def create_remember_cookie(response, user_id):
    """Generates a secure token, saves its hash to DB, and attaches HTTP-only cookie."""
    raw_token = secrets.token_hex(32)
    token_hash = hashlib.sha256(raw_token.encode('utf-8')).hexdigest()
    expires_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=30)

    new_token = RememberToken(
        user_id=str(user_id),
        token_hash=token_hash,
        expires_at=expires_at
    )
    db.session.add(new_token)
    db.session.commit()

    # Dynamically determine if the connection is HTTPS (Render) or HTTP (Localhost)
    is_secure = request.is_secure or request.headers.get("X-Forwarded-Proto") == "https"

    response.set_cookie(
        "remember_device",
        raw_token,
        max_age=30 * 24 * 60 * 60,
        httponly=True,
        samesite="Lax",
        secure=is_secure
    )
    return response


# --- Gmail API Email Dispatcher ---
GMAIL_SCOPES = ['https://www.googleapis.com/auth/gmail.send']

def get_gmail_service():
    """Retrieves or refreshes Gmail API credentials strictly from environment variables."""
    refresh_token = os.environ.get("GMAIL_REFRESH_TOKEN")
    client_id = os.environ.get("GMAIL_CLIENT_ID")
    client_secret = os.environ.get("GMAIL_CLIENT_SECRET")

    if not all([refresh_token, client_id, client_secret]):
        raise ValueError("Missing required Gmail OAuth environment variables.")

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=GMAIL_SCOPES
    )
    
    creds.refresh(Request())
    return build('gmail', 'v1', credentials=creds)

def send_gmail_otp(to_email, otp_code):
    """Sends 2FA OTP email using Gmail API from contact@evalbricks.com."""
    try:
        service = get_gmail_service()
        
        html_content = f"""
        <html>
            <body style="font-family: sans-serif; padding: 20px;">
                <h2>Security Verification</h2>
                <p>Your 2FA verification code is:</p>
                <h1 style="letter-spacing: 5px; color: #2563eb;">{otp_code}</h1>
                <p>This code will expire in 10 minutes.</p>
            </body>
        </html>
        """
        
        message = MIMEText(html_content, 'html')
        message['to'] = to_email
        message['from'] = 'contact@evalbricks.com'
        message['subject'] = 'Your 2FA Verification Code'
        
        raw_message = base64.urlsafe_b64encode(message.as_bytes()).decode('utf-8')
        service.users().messages().send(userId='me', body={'raw': raw_message}).execute()
    except Exception as e:
        print(f"Gmail API Error sending email: {e}")
        raise e

def send_2fa_otp(email):
    """Generates 6-digit OTP, updates database, and dispatches email via Gmail API."""
    otp_code = f"{random.randint(100000, 999999)}"
    expires_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=10)
    
    existing_otp = OTPCode.query.get(email.lower())
    if existing_otp:
        existing_otp.code = otp_code
        existing_otp.expires_at = expires_at
    else:
        new_otp = OTPCode(email=email.lower(), code=otp_code, expires_at=expires_at)
        db.session.add(new_otp)
    db.session.commit()

    send_gmail_otp(email, otp_code)


# --- Auth Routes ---
def is_valid_email(email):
    """Basic regex to check if the string looks like an email address."""
    return bool(re.match(r"[^@]+@[^@]+\.[^@]+", email))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password")
        
        if not is_valid_email(email):
            return "Please enter a valid email address. <a href='/login'>Try again</a>", 400
            
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            # Check if device token cookie is valid and skip 2FA
            if is_device_remembered(user.id):
                user.times_logged_in = (user.times_logged_in or 0) + 1
                user.last_log_in = datetime.datetime.now(datetime.timezone.utc)
                db.session.commit()

                session["user_id"] = str(user.id)
                return redirect(url_for("index"))

            # Otherwise proceed with 2FA dispatch
            session["pending_email"] = user.email
            try:
                send_2fa_otp(user.email)
            except Exception:
                return "Failed to send 2FA email. Please check server Gmail configuration.", 500
            return redirect(url_for("verify_2fa"))
            
        return "Invalid credentials. <a href='/login'>Try again</a>", 400
    return render_template_string(LOGIN_PAGE_HTML)

@app.route("/register", methods=["POST"])

def register():
    # Sanitize inputs by stripping out potential injection symbols: ^ { [ ( ) ] } < > ; ' " ` \
    sanitize_pattern = r"[^{\[\(\)\]\}<>;\'\"`\\]"
    
    raw_first = request.form.get("first_name", "").strip()
    raw_last = request.form.get("last_name", "").strip()
    raw_email = request.form.get("email", "").strip().lower()
    
    # Strip special characters
    first_name = "".join(re.findall(sanitize_pattern, raw_first))
    last_name = "".join(re.findall(sanitize_pattern, raw_last))
    email = "".join(re.findall(sanitize_pattern, raw_email))
    
    password = request.form.get("password", "")
    agreement = True if request.form.get("agreement") == "on" else False

    if not is_valid_email(email):
        return "Invalid email format. Please go back and try again.", 400

    if len(password) < 8:
        return "Password must be at least 8 characters long. <a href='/login'>Try again</a>", 400

    if not agreement:
        return "You must agree to the Terms of Service. <a href='/login'>Try again</a>", 400

    if User.query.filter_by(email=email).first():
        return "Email already registered. <a href='/login'>Go to login</a>", 400

    hashed_pw = generate_password_hash(password)
    now = datetime.datetime.now(datetime.timezone.utc)

    new_user = User(
        first_name=first_name,
        last_name=last_name,
        email=email,
        password=hashed_pw,
        agreement=True,
        paid=False,
        verified=False,
        times_logged_in=0,
        last_log_in=now
    )

    db.session.add(new_user)
    db.session.commit()

    session["pending_email"] = email

    try:
        send_2fa_otp(email)
    except Exception:
        return "Account created, but failed to dispatch 2FA email.", 500

    return redirect(url_for("verify_2fa"))

# --- KEEP ONLY THIS SINGLE INSTANCE IN YOUR FILE ---
@app.route("/verify-2fa", methods=["GET", "POST"])
def verify_2fa():
    pending_email = session.get("pending_email")
    if not pending_email:
        return redirect(url_for("login"))
        
    if request.method == "POST":
        entered_code = request.form.get("otp_code", "").strip()
        otp_record = OTPCode.query.get(pending_email)
        
        now = datetime.datetime.now(datetime.timezone.utc)
        if not otp_record or otp_record.code != entered_code:
            return "Invalid 2FA Code. <a href='/verify-2fa'>Try again</a>", 400
            
        if otp_record.expires_at.tzinfo is None:
            expires_at = otp_record.expires_at.replace(tzinfo=datetime.timezone.utc)
        else:
            expires_at = otp_record.expires_at
            
        if expires_at.timestamp() < now.timestamp():
            return "Expired 2FA Code. <a href='/login'>Request a new one</a>", 400
            
        user = User.query.filter_by(email=pending_email).first()
        if user:
            user.verified = True
            user.times_logged_in = (user.times_logged_in or 0) + 1
            user.last_log_in = now
            db.session.delete(otp_record)
            db.session.commit()
            
            session.pop("pending_email", None)
            session["user_id"] = str(user.id)
            
            # Create and attach remember_device cookie automatically
            response = redirect(url_for("index"))
            response = create_remember_cookie(response, user.id)

            return response
            
    return render_template_string(VERIFY_2FA_PAGE_HTML, email=pending_email)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/reset-password", methods=["POST"])
def reset_password():
    email = request.form.get("email", "").strip().lower()
    new_password = request.form.get("new_password")
    
    if not email or not new_password:
        return "Email and new password are required. <a href='/login'>Try again</a>", 400
        
    user = User.query.filter_by(email=email).first()
    
    if user:
        hashed_pw = generate_password_hash(new_password)
        user.password = hashed_pw
        db.session.commit()
        return "Password updated successfully! You can now <a href='/login'>log in</a>."
    else:
        return "Email not found. <a href='/login'>Try again</a>", 404


# --- Protected Routes ---

def _get_db_conn():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set in environment variables.")
    return psycopg.connect(DATABASE_URL, row_factory=dict_row)


def _current_user_id():
    for key in ("user_id", "twofa_user_id", "auth_user_id", "logged_in_user_id"):
        val = session.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()

    email_val = None
    for key in ("user_email", "email", "twofa_email", "authenticated_email"):
        val = session.get(key)
        if val and str(val).strip():
            email_val = str(val).strip()
            break

    remember_cookie = None
    for cookie_name in ("remember_token", "remember_me", "auth_remember_token"):
        c_val = request.cookies.get(cookie_name)
        if c_val and str(c_val).strip():
            remember_cookie = str(c_val).strip()
            break

    try:
        with _get_db_conn() as conn:
            with conn.cursor() as cur:
                if email_val:
                    cur.execute(
                        f"SELECT id FROM {USERS_TABLE} WHERE LOWER(email) = LOWER(%s) LIMIT 1",
                        (email_val,),
                    )
                    row = cur.fetchone()
                    if row and row.get("id") is not None:
                        return str(row["id"])

                if remember_cookie:
                    token_hash = hashlib.sha256(remember_cookie.encode("utf-8")).hexdigest()
                    cur.execute(
                        f"""
                        SELECT user_id
                        FROM {REMEMBER_TOKENS_TABLE}
                        WHERE token_hash = %s AND expires_at > NOW()
                        LIMIT 1
                        """,
                        (token_hash,),
                    )
                    tok_row = cur.fetchone()
                    if tok_row and tok_row.get("user_id") is not None:
                        return str(tok_row["user_id"])
    except Exception:
        pass

    return None


def _mode_redirect_url(mode_slug: str) -> str:
    return {
        "tryout": "/tryout-mode",
        "practice": "/practice-mode",
        "postgame": "/postgame-mode",
    }.get(mode_slug, "/tryout-mode")








def _extract_record_count(bundle: dict) -> int:
    if not isinstance(bundle, dict):
        return 0
    for key in ("cached_processed", "cached_raw", "records", "evaluations", "annotations"):
        val = bundle.get(key)
        if isinstance(val, list) and len(val) > 0:
            return len(val)
    for count_key in ("record_count", "notations_count"):
        cnt = bundle.get(count_key)
        if isinstance(cnt, (int, float)) and int(cnt) > 0:
            return int(cnt)
    return 0

def _postgame_annotation_count(bundle_obj) -> int:
    if isinstance(bundle_obj, str):
        try:
            bundle_obj = json.loads(bundle_obj)
        except Exception:
            bundle_obj = {}
    if not isinstance(bundle_obj, dict):
        return 0

    anns = bundle_obj.get("annotations")
    if isinstance(anns, list):
        return len(anns)

    for key in ("record_count", "notations_count"):
        val = bundle_obj.get(key)
        if isinstance(val, (int, float)):
            return int(val)
    return 0




def _classify_mode_slug(mode_text: str, filename: str = "") -> str:
    combined = f"{mode_text or ''} {filename or ''}".lower()
    if "practice" in combined:
        return "practice"
    if "post" in combined:
        return "postgame"
    return "tryout"




def _unpack_session_bundle(raw_data) -> dict:
    if not isinstance(raw_data, dict):
        return {}
    merged = dict(raw_data)
    nested = merged.get("data_json")
    if isinstance(nested, str) and nested.strip():
        try:
            nested = json.loads(nested)
        except Exception:
            nested = {}
    if isinstance(nested, dict):
        for key, val in nested.items():
            if key not in merged or merged[key] in (None, "", [], {}):
                merged[key] = val
            elif key == "annotations" and isinstance(val, list) and len(val) > len(merged.get(key) or []):
                merged[key] = val
    return merged


def get_all_sessions_grouped_by_mode(user_id: str) -> dict:
    """Collects sessions from DB, server storage, and Google Drive grouped by mode."""
    grouped = {"tryout": [], "practice": [], "postgame": []}
    seen = {"tryout": set(), "practice": set(), "postgame": set()}

    # 0. Database sessions in SESSIONS_TABLE for user_id
    if user_id:
        try:
            with _get_db_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        SELECT session_name, mode, data_json, updated_at
                        FROM {SESSIONS_TABLE}
                        WHERE user_id = %s
                        ORDER BY updated_at DESC
                        """,
                        (str(user_id),),
                    )
                    db_rows = cur.fetchall() or []

            for row in db_rows:
                if isinstance(row, dict):
                    s_name = (row.get("session_name") or "").strip()
                    row_mode = (row.get("mode") or "").strip()
                    bundle = _unpack_session_bundle(row)
                    updated_at = row.get("updated_at")
                else:
                    s_name = (row[0] or "").strip() if len(row) > 0 else ""
                    row_mode = (row[1] or "").strip() if len(row) > 1 else ""
                    raw_dj = row[2] if len(row) > 2 else {}
                    if isinstance(raw_dj, str) and raw_dj.strip():
                        try:
                            raw_dj = json.loads(raw_dj)
                        except Exception:
                            raw_dj = {}
                    bundle = _unpack_session_bundle(raw_dj if isinstance(raw_dj, dict) else {})
                    updated_at = row[3] if len(row) > 3 else None

                session_name = s_name or bundle.get("session_name") or "Untitled Session"
                fname = bundle.get("video_filename") or bundle.get("filename") or session_name
                mode_label = row_mode or bundle.get("mode") or "TryOut Mode"
                slug = _classify_mode_slug(mode_label, f"{session_name} {fname}")

                if session_name in seen[slug]:
                    continue
                seen[slug].add(session_name)

                saved_at_val = bundle.get("saved_at") or (
                    updated_at.isoformat() if hasattr(updated_at, "isoformat") else (str(updated_at) if updated_at else "")
                )
                grouped[slug].append({
                    "name": session_name,
                    "filename": fname,
                    "mode": mode_label,
                    "record_count": _extract_record_count(bundle),
                    "saved_at": saved_at_val,
                    "source": "db",
                })
        except Exception:
            pass

    # 1. Server-side session files in instance/evalbricks/
    if os.path.exists(SESSIONS_DIR):
        for fname in sorted(os.listdir(SESSIONS_DIR), reverse=True):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(SESSIONS_DIR, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    raw_file_data = json.load(f)
                data = _unpack_session_bundle(raw_file_data)
                if data.get("user_id") and str(data.get("user_id")) != str(user_id):
                    continue
                mode_label = data.get("mode") or "TryOut Mode"
                slug = _classify_mode_slug(mode_label, fname)
                session_name = data.get("session_name") or fname
                if session_name in seen[slug]:
                    continue
                seen[slug].add(session_name)
                grouped[slug].append({
                    "name": session_name,
                    "filename": fname,
                    "mode": mode_label,
                    "record_count": _extract_record_count(data),
                    "saved_at": data.get("saved_at", ""),
                    "source": "server",
                })
            except Exception:
                continue

    # 2. Optional Google Drive sessions if configured via environment variables
    try:
        user_obj = User.query.filter_by(id=str(user_id)).first()
        if user_obj and os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON"):
            drive_grouped = list_user_drive_sessions_grouped(user_obj.email)
            for slug in ("tryout", "practice", "postgame"):
                for item in drive_grouped.get(slug, []):
                    item_name = item.get("name") or item.get("filename")
                    if item_name and item_name not in seen[slug]:
                        seen[slug].add(item_name)
                        item["source"] = "drive"
                        grouped[slug].append(item)
    except Exception:
        pass

    return grouped
POSTGAME_UPLOAD_DIR = os.path.join(app.instance_path, "postgame_uploads")
POSTGAME_DATA_DIR = os.path.join(app.instance_path, "postgame_annotations")
os.makedirs(POSTGAME_UPLOAD_DIR, exist_ok=True)
os.makedirs(POSTGAME_DATA_DIR, exist_ok=True)


def _postgame_transcript_path(video_filename: str) -> str:
    safe_name = secure_filename(video_filename)
    return os.path.join(POSTGAME_DATA_DIR, f"{safe_name}_transcript.json")


def _load_postgame_annotations(video_filename: str) -> list:
    if not video_filename:
        return []
    t_path = _postgame_transcript_path(video_filename)
    if not os.path.exists(t_path):
        return []
    try:
        with open(t_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_postgame_annotations(video_filename: str, annotations: list) -> list:
    cleaned = []
    for item in annotations or []:
        if not isinstance(item, dict):
            continue
        text_val = str(item.get("text", "")).strip()
        if not text_val:
            continue
        try:
            start_val = float(item.get("start_time", 0.0))
        except (TypeError, ValueError):
            start_val = 0.0
        try:
            end_val = float(item.get("end_time", start_val))
        except (TypeError, ValueError):
            end_val = start_val
        cleaned.append({
            "start_time": f"{start_val:.1f}",
            "end_time": f"{end_val:.1f}",
            "text": text_val,
        })
    cleaned.sort(key=lambda row: float(row["start_time"]))

    t_path = _postgame_transcript_path(video_filename)
    with open(t_path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, indent=2)
    return cleaned


def _parse_json_dict(raw_value) -> dict:
    if isinstance(raw_value, dict):
        return raw_value
    if isinstance(raw_value, str) and raw_value.strip():
        try:
            parsed = json.loads(raw_value)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}

def _extract_postgame_annotations(payload: dict, video_filename: str) -> list:
    if not isinstance(payload, dict):
        payload = {}

    # Check common top-level keys where annotations/records might be stored
    for key in ("annotations", "segments", "records", "entries", "items"):
        val = payload.get(key)
        if isinstance(val, list) and len(val) > 0:
            return [dict(item) for item in val if isinstance(item, dict)]

    # Check nested inside a bundle or session dict
    bundle = payload.get("bundle")
    if isinstance(bundle, dict):
        for key in ("annotations", "segments", "records", "entries", "items"):
            val = bundle.get(key)
            if isinstance(val, list) and len(val) > 0:
                return [dict(item) for item in val if isinstance(item, dict)]

    if video_filename:
        disk_anns = _load_postgame_annotations(video_filename)
        if isinstance(disk_anns, list) and len(disk_anns) > 0:
            return [dict(item) for item in disk_anns if isinstance(item, dict)]

    return []


def _list_postgame_video_sessions() -> list:
    sessions_by_key = {}
    user_id = session.get("user_id")

    # 1. Load persisted Post-Game sessions from the database for the current user
    if user_id:
        try:
            with _get_db_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        SELECT session_name, data_json, updated_at
                        FROM {SESSIONS_TABLE}
                        WHERE user_id = %s
                          AND (
                              mode = %s
                              OR data_json->>'mode' = %s
                          )
                        ORDER BY updated_at DESC
                        """,
                        (str(user_id), "Post-Game Mode", "postgame"),
                    )
                    rows = cur.fetchall() or []

            for row in rows:
                if isinstance(row, dict):
                    s_name = (row.get("session_name") or "").strip()
                    payload = _parse_json_dict(row.get("data_json"))
                    updated_at = row.get("updated_at")
                else:
                    s_name = (row[0] or "").strip() if len(row) > 0 else ""
                    payload = _parse_json_dict(row[1]) if len(row) > 1 else {}
                    updated_at = row[2] if len(row) > 2 else None

                if not isinstance(payload, dict):
                    payload = {}

                raw_video = (payload.get("video_filename") or "").strip()
                if not raw_video and s_name.startswith("PostGame_"):
                    raw_video = s_name[len("PostGame_"):].strip()
                video_filename = secure_filename(raw_video) if raw_video else ""

                annotations = _extract_postgame_annotations(payload, video_filename)

                sorted_anns = [dict(item) for item in annotations if isinstance(item, dict)]
                sorted_anns.sort(key=lambda item: _safe_float_time(item.get("start_time"), 0.0))

                if len(sorted_anns) > 0:
                    record_count = len(sorted_anns)
                else:
                    raw_cnt = payload.get("record_count", payload.get("notations_count", 0))
                    try:
                        record_count = max(0, int(raw_cnt))
                    except (TypeError, ValueError):
                        record_count = 0

                display_name = s_name or (f"PostGame_{video_filename}" if video_filename else "PostGame_Session")
                dedupe_key = video_filename or display_name

                sessions_by_key[dedupe_key] = {
                    "session_name": display_name,
                    "video_filename": video_filename,
                    "record_count": record_count,
                    "notations_count": record_count,
                    "annotations": sorted_anns,
                    "updated_at": updated_at.isoformat() if hasattr(updated_at, "isoformat") else (str(updated_at) if updated_at else ""),
                }
        except Exception as exc:
            app.logger.warning("Failed to list DB Post-Game sessions: %s", exc)

    # 2. Include any transcript files on disk not already present from the DB
    if os.path.isdir(POSTGAME_DATA_DIR):
        try:
            for fname in sorted(os.listdir(POSTGAME_DATA_DIR)):
                if not fname.endswith("_transcript.json"):
                    continue
                base_video = fname[: -len("_transcript.json")].strip()
                video_filename = secure_filename(base_video) if base_video else base_video
                if not video_filename or video_filename in sessions_by_key:
                    continue

                file_anns = _load_postgame_annotations(video_filename)
                if not isinstance(file_anns, list):
                    file_anns = []
                sorted_anns = [dict(item) for item in file_anns if isinstance(item, dict)]
                sorted_anns.sort(key=lambda item: _safe_float_time(item.get("start_time"), 0.0))
                record_count = len(sorted_anns)

                sessions_by_key[video_filename] = {
                    "session_name": f"PostGame_{video_filename}",
                    "video_filename": video_filename,
                    "record_count": record_count,
                    "notations_count": record_count,
                    "annotations": sorted_anns,
                    "updated_at": "",
                }
        except Exception as exc:
            app.logger.warning("Failed to list disk Post-Game transcript sessions: %s", exc)

    return list(sessions_by_key.values())



def _safe_float_time(value, default: float = 0.0) -> float:
    if value is None:
        return float(default)
    if isinstance(value, (int, float)):
        if math.isnan(value) or math.isinf(value):
            return float(default)
        return float(value)
    cleaned = str(value).strip().rstrip("sS")
    if not cleaned:
        return float(default)
    try:
        parsed = float(cleaned)
        if math.isnan(parsed) or math.isinf(parsed):
            return float(default)
        return parsed
    except (ValueError, TypeError):
        return float(default)


def _normalize_postgame_video_filename(raw_video: str | None) -> str:
    cleaned = (raw_video or "").strip()
    if not cleaned or cleaned == "Load Same Local Video":
        return ""
    return secure_filename(cleaned)


def _normalize_postgame_annotations(raw_annotations) -> list[dict]:
    if not isinstance(raw_annotations, list):
        return []
    normalized = []
    for item in raw_annotations:
        if not isinstance(item, dict):
            continue
        entry = dict(item)
        entry["start_time"] = str(entry.get("start_time", "0.0")).strip()
        entry["end_time"] = str(entry.get("end_time", entry["start_time"])).strip()
        entry["text"] = str(entry.get("text", "")).strip()
        if entry["text"]:
            normalized.append(entry)
    normalized.sort(key=lambda item: _safe_float_time(item.get("start_time"), 0.0))
    return normalized


def _persist_postgame_session_to_db(
    user_id,
    video_filename: str = "",
    session_name: str = "",
    annotations: list | None = None,
    record_count: int | None = None,
) -> int:
    uid = str(user_id or "").strip() if user_id is not None else ""
    if not uid:
        return 0

    clean_video = _normalize_postgame_video_filename(video_filename)
    clean_session = (session_name or "").strip() or (
        f"PostGame_{clean_video}" if clean_video else "PostGame_Session"
    )

    if isinstance(annotations, list):
        raw_items = annotations
    else:
        loaded = _load_postgame_annotations(clean_video) if clean_video else []
        raw_items = loaded if isinstance(loaded, list) else []

    clean_annotations = _normalize_postgame_annotations(raw_items)
    total_records = (
        len(clean_annotations) if record_count is None else max(0, int(record_count))
    )

    with _get_db_conn() as conn:
        with conn.cursor() as cur:
            existing_bundle = {}
            cur.execute(
                f"""
                SELECT data_json
                FROM {SESSIONS_TABLE}
                WHERE user_id = %s AND session_name = %s
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (uid, clean_session),
            )
            row = cur.fetchone()
            if row:
                raw_dj = row.get("data_json") if isinstance(row, dict) else row[0]
                parsed = _parse_json_dict(raw_dj)
                if isinstance(parsed, dict):
                    existing_bundle = parsed

            payload_bundle = dict(existing_bundle)
            payload_bundle.update({
                "mode": "postgame",
                "video_filename": clean_video,
                "session_name": clean_session,
                "annotations": clean_annotations,
                "record_count": total_records,
                "notations_count": total_records,
                "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            })

            cur.execute(
                f"""
                INSERT INTO {SESSIONS_TABLE} (user_id, session_name, mode, data_json, updated_at)
                VALUES (%s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT (user_id, session_name)
                DO UPDATE SET
                    mode = EXCLUDED.mode,
                    data_json = EXCLUDED.data_json,
                    updated_at = NOW()
                """,
                (uid, clean_session, "Post-Game Mode", json.dumps(payload_bundle)),
            )
        conn.commit()

    return total_records


@app.route("/save_transcript", methods=["POST"])
def save_transcript():
    try:
        raw_video = (request.form.get("video_filename") or "").strip()
        if not raw_video or raw_video == "Load Same Local Video":
            return jsonify({
                "success": False,
                "error": "Choose a local video file first before saving annotations.",
            }), 400

        video_filename = _normalize_postgame_video_filename(raw_video)
        if not video_filename:
            return jsonify({"success": False, "error": "No active video selected"}), 400

        session_name = (request.form.get("session_name") or f"PostGame_{video_filename}").strip()
        start_time = (request.form.get("start_time") or "0.0").strip()
        end_time = (request.form.get("end_time") or start_time).strip()
        transcript_text = (request.form.get("text") or "").strip()

        if not transcript_text:
            return jsonify({"success": False, "error": "Empty notation text"}), 400

        existing = _load_postgame_annotations(video_filename)
        annotations = _normalize_postgame_annotations(existing)
        annotations.append({
            "start_time": start_time,
            "end_time": end_time,
            "text": transcript_text,
        })
        annotations = _normalize_postgame_annotations(annotations)

        saved_result = _save_postgame_annotations(video_filename, annotations)
        updated_annotations = _normalize_postgame_annotations(
            saved_result if isinstance(saved_result, list) else annotations
        )

        user_id = _current_user_id()
        db_synced = False
        if user_id:
            try:
                _persist_postgame_session_to_db(
                    user_id=user_id,
                    video_filename=video_filename,
                    session_name=session_name,
                    annotations=updated_annotations,
                    record_count=len(updated_annotations),
                )
                db_synced = True
            except Exception as db_exc:
                print(f"[save_transcript] DB sync failed (disk annotation still saved): {db_exc}")

        return jsonify({
            "success": True,
            "start_time": start_time,
            "end_time": end_time,
            "text": transcript_text,
            "record_count": len(updated_annotations),
            "notations_count": len(updated_annotations),
            "annotations": updated_annotations,
            "db_synced": db_synced,
        })
    except Exception as exc:
        print(f"[save_transcript] Unexpected error: {exc}")
        return jsonify({
            "success": False,
            "error": f"Server error saving annotation: {exc}",
        }), 500


@app.route("/clear_annotations", methods=["POST"])
def clear_annotations():
    try:
        payload = request.get_json(silent=True) or {}
        raw_video = (request.form.get("video_filename") or payload.get("video_filename") or "").strip()
        raw_session = (request.form.get("session_name") or payload.get("session_name") or "").strip()

        video_filename = _normalize_postgame_video_filename(raw_video)
        session_name = raw_session or (f"PostGame_{video_filename}" if video_filename else "")

        if not video_filename and not session_name:
            return jsonify({"success": False, "error": "No active video or session selected"}), 400

        if video_filename:
            _save_postgame_annotations(video_filename, [])
            t_path = _postgame_transcript_path(video_filename)
            if t_path and os.path.exists(t_path):
                try:
                    os.remove(t_path)
                except OSError:
                    pass

        persisted = False
        user_id = _current_user_id()
        if user_id and session_name:
            try:
                _persist_postgame_session_to_db(
                    user_id=user_id,
                    video_filename=video_filename,
                    session_name=session_name,
                    annotations=[],
                    record_count=0,
                )
                persisted = True
            except Exception as db_exc:
                print(f"[clear_annotations] DB sync failed: {db_exc}")

        return jsonify({
            "success": True,
            "video_filename": video_filename,
            "session_name": session_name,
            "record_count": 0,
            "notations_count": 0,
            "annotations": [],
            "persisted": persisted,
        })
    except Exception as exc:
        print(f"[clear_annotations] Unexpected error: {exc}")
        return jsonify({
            "success": False,
            "error": f"Server error clearing annotations: {exc}",
        }), 500


@app.route("/postgame-mode/save-session-db", methods=["POST"])
def postgame_save_session_db():
    try:
        user_id = _current_user_id()
        if not user_id:
            return jsonify({"success": False, "error": "Authentication required"}), 401

        data = request.get_json(silent=True) or {}
        raw_video = (data.get("video_filename") or request.form.get("video_filename") or "").strip()
        raw_session = (data.get("session_name") or request.form.get("session_name") or "").strip()

        clean_video = _normalize_postgame_video_filename(raw_video)
        if not clean_video and not raw_session:
            return jsonify({
                "success": False,
                "error": "Choose a local video file first before saving session.",
            }), 400

        session_name = raw_session or (f"PostGame_{clean_video}" if clean_video else "PostGame_Session")
        explicit_clear = bool(data.get("clear_annotations"))

        raw_annotations = data.get("annotations")
        disk_annotations = _load_postgame_annotations(clean_video) if clean_video else []
        if not isinstance(disk_annotations, list):
            disk_annotations = []

        if explicit_clear:
            chosen = []
        elif isinstance(raw_annotations, list) and len(raw_annotations) > 0:
            chosen = raw_annotations
        else:
            chosen = disk_annotations if len(disk_annotations) > 0 else (raw_annotations or [])

        clean_annotations = _normalize_postgame_annotations(chosen)
        if clean_video:
            _save_postgame_annotations(clean_video, clean_annotations)

        record_count = len(clean_annotations)
        _persist_postgame_session_to_db(
            user_id=user_id,
            video_filename=clean_video,
            session_name=session_name,
            annotations=clean_annotations,
            record_count=record_count,
        )

        return jsonify({
            "success": True,
            "video_filename": clean_video or "Load Same Local Video",
            "session_name": session_name,
            "record_count": record_count,
            "notations_count": record_count,
            "annotations": clean_annotations,
            "persisted": True,
        })
    except Exception as exc:
        print(f"[postgame_save_session_db] Unexpected error: {exc}")
        return jsonify({
            "success": False,
            "error": f"Server error saving session to DB: {exc}",
        }), 500



@app.route("/")
def index():
    if "user_id" not in session:
        return redirect(url_for("login"))
    saved_sessions = get_all_sessions_grouped_by_mode(session["user_id"])
    return render_template_string(
        LANDING_PAGE_HTML,
        shared_nav=SHARED_NAV,
        saved_sessions=saved_sessions,
    )

@app.route("/system/reset-session", methods=["POST"])
def reset_session():
    if "user_id" not in session: 
        return redirect(url_for("login"))
    session.clear(); cache.clear()
    return jsonify({"status": "cleared"})

# --- Mode & Local Session Management Routes ---

# --- Local Session Storage Helpers ---
# --- Local Session Storage Helpers & Complete State Serialization ---
# --- Local Session Storage Helpers & Complete State Serialization ---
SESSIONS_DIR = os.path.join(app.instance_path, "evalbricks")
os.makedirs(SESSIONS_DIR, exist_ok=True)

ALL_CACHE_KEYS = [
    "cached_raw",
    "cached_processed",
    "cached_uploaded",
    "processed_raw_keys",
    "processed_was_overridden",
    "selected_sport",
    "selected_format",
    "cached_blueprint",
    "similarity_results_html",
    "position_rankings_json",
    "barchart_data",
    "wordcloud_data",
    "sankey_json",
]

def build_full_session_bundle(mode_override=None, custom_name=None):
    """Captures the active mode and EVERY cached variable created during the session."""
    active_mode = mode_override or session.get("active_mode", "TryOut Mode")
    mode_slug = (
        "practice" if "practice" in active_mode.lower()
        else ("postgame" if "post" in active_mode.lower() else "tryout")
    )
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_name = custom_name or session.get("current_session_filename") or f"evalbricks_{mode_slug}_{timestamp}.json"
    if not session_name.endswith(".json"):
        session_name += ".json"

    bundle = {
        "app": "evalbricks",
        "version": "2.0",
        "user_id": str(session.get("user_id", "")),
        "session_name": session_name,
        "mode": active_mode,
        "mode_slug": mode_slug,
        "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    for key in ALL_CACHE_KEYS:
        val = cache.get(key)
        bundle[key] = val if val is not None else ([] if key in ("cached_raw", "cached_processed", "cached_uploaded") else None)
    return bundle

def restore_full_session_bundle(bundle, expected_mode=None):
    """Restores active mode and EVERY cached variable back into server session and cache."""
    loaded_mode = bundle.get("mode") or expected_mode or "TryOut Mode"
    mode_slug = (
        "practice" if "practice" in loaded_mode.lower()
        else ("postgame" if "post" in loaded_mode.lower() else "tryout")
    )
    session["active_mode"] = loaded_mode
    session["active_mode_slug"] = mode_slug
    if bundle.get("session_name"):
        session["current_session_filename"] = bundle["session_name"]

    for key in ALL_CACHE_KEYS:
        if key in bundle and bundle[key] is not None:
            cache.set(key, bundle[key])
        else:
            cache.delete(key)

    return loaded_mode

def get_saved_local_sessions(user_id):
    """Scans instance/evalbricks/ for server-side fallback session files grouped by mode."""
    grouped = {"tryout": [], "practice": [], "postgame": []}
    if not os.path.exists(SESSIONS_DIR):
        return grouped

    for fname in sorted(os.listdir(SESSIONS_DIR), reverse=True):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(SESSIONS_DIR, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("user_id") and str(data.get("user_id")) != str(user_id):
                continue
            mode_str = data.get("mode", "TryOut Mode")
            slug = (
                "practice" if "practice" in mode_str.lower()
                else ("postgame" if "post" in mode_str.lower() else "tryout")
            )
            raw_count = len(data.get("cached_raw") or [])
            proc_count = len(data.get("cached_processed") or [])
            grouped[slug].append({
                "filename": fname,
                "name": data.get("session_name") or fname,
                "mode": mode_str,
                "record_count": proc_count if proc_count > 0 else raw_count,
                "saved_at": data.get("saved_at", ""),
            })
        except Exception:
            continue
    return grouped


from sqlalchemy import text

def _strict_mode_slug(mode_val: str) -> str:
    val = (mode_val or "").strip().lower()
    if "practice" in val:
        return "practice"
    if "post" in val:
        return "postgame"
    return "tryout"


@app.route("/api/sessions", methods=["GET"])
def api_list_sessions():
    user_id = _current_user_id()
    if not user_id:
        return jsonify({"error": "Authentication required"}), 401

    requested_mode = request.args.get("mode", "").strip().lower()
    filter_slug = _strict_mode_slug(requested_mode) if requested_mode else None

    try:
        if filter_slug:
            sql = text(f"""
                SELECT id, mode_slug, mode_name, session_name, record_count, updated_at
                FROM {SESSIONS_TABLE}
                WHERE user_id::text = :uid
                  AND (
                      LOWER(TRIM(COALESCE(mode_slug, ''))) = :mslug
                      OR LOWER(TRIM(COALESCE(mode_name, ''))) LIKE :mlike
                  )
                ORDER BY updated_at DESC NULLS LAST, id DESC
            """)
            rows = db.session.execute(
                sql,
                {"uid": str(user_id), "mslug": filter_slug, "mlike": f"%{filter_slug}%"},
            ).mappings().all()
        else:
            sql = text(f"""
                SELECT id, mode_slug, mode_name, session_name, record_count, updated_at
                FROM {SESSIONS_TABLE}
                WHERE user_id::text = :uid
                ORDER BY updated_at DESC NULLS LAST, id DESC
            """)
            rows = db.session.execute(sql, {"uid": str(user_id)}).mappings().all()
    except Exception as exc:
        db.session.rollback()
        return jsonify({"error": "Failed to list sessions from database", "details": str(exc)}), 500

    grouped = {"tryout": [], "practice": [], "postgame": []}
    for row in rows:
        raw_mode = row.get("mode_slug") or row.get("mode_name") or ""
        slug = _strict_mode_slug(str(raw_mode))
        if filter_slug and slug != filter_slug:
            continue
        ts = row.get("updated_at")
        grouped[slug].append({
            "id": str(row["id"]),
            "name": row.get("session_name") or f"Session {row['id']}",
            "mode": row.get("mode_name") or slug,
            "mode_slug": slug,
            "recordCount": row.get("record_count") or 0,
            "savedAt": ts.isoformat() if hasattr(ts, "isoformat") else str(ts or ""),
        })

    return jsonify({"sessions": grouped})

def _merge_running_annotations(existing_anns: list, incoming_anns: list) -> list:
    merged = []
    seen = set()

    for src in (existing_anns or [], incoming_anns or []):
        if not isinstance(src, list):
            continue
        for item in src:
            if not isinstance(item, dict):
                continue
            item_copy = dict(item)
            key = (
                str(item_copy.get("id") or "").strip(),
                round(_safe_float_time(item_copy.get("start_time"), 0.0), 3),
                round(_safe_float_time(item_copy.get("end_time"), 0.0), 3),
                (
                    item_copy.get("text")
                    or item_copy.get("note")
                    or item_copy.get("transcript")
                    or ""
                ).strip().lower(),
            )
            dedupe_key = key if key[0] else key[1:]
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            merged.append(item_copy)

    merged.sort(key=lambda x: _safe_float_time(x.get("start_time"), 0.0))
    return merged


def _build_and_save_postgame_session(
    user_id: str,
    payload: dict,
    conn,
    cur,
    is_postgame: bool = True,
) -> dict:
    if not is_postgame:
        return {"ok": False, "error": "Not a Post Game session"}

    is_new_session = bool(payload.get("is_new_session"))
    existing_row = None
    existing_bundle = {}
    existing_session_name = ""

    raw_session_id = payload.get("session_id")
    if raw_session_id is None and not is_new_session:
        raw_session_id = (
            session.get("active_session_id")
            or (
                session.get("postgame_loaded_session", {}).get("id")
                if isinstance(session.get("postgame_loaded_session"), dict)
                else ""
            )
            or ""
        )
    target_session_id = str(raw_session_id or "").strip()

    if target_session_id:
        cur.execute(
            f"""
            SELECT id, session_name, bundle
            FROM {SESSIONS_TABLE}
            WHERE id::text = %s AND user_id::text = %s
            LIMIT 1
            """,
            (target_session_id, str(user_id)),
        )
        existing_row = cur.fetchone()

    if existing_row:
        if isinstance(existing_row, dict):
            existing_session_name = (existing_row.get("session_name") or "").strip()
            raw_existing_bundle = existing_row.get("bundle")
        else:
            existing_session_name = (existing_row[1] or "").strip() if len(existing_row) > 1 else ""
            raw_existing_bundle = existing_row[2] if len(existing_row) > 2 else {}

        if isinstance(raw_existing_bundle, str):
            try:
                existing_bundle = json.loads(raw_existing_bundle)
            except Exception:
                existing_bundle = {}
        elif isinstance(raw_existing_bundle, dict):
            existing_bundle = dict(raw_existing_bundle)

    raw_video = (
        payload.get("video_filename")
        or (existing_bundle.get("video_filename") if existing_row and isinstance(existing_bundle, dict) else "")
        or (
            session.get("postgame_loaded_session", {}).get("video_filename")
            if existing_row and isinstance(session.get("postgame_loaded_session"), dict)
            else ""
        )
        or ""
    ).strip()
    if not raw_video and existing_row and existing_session_name.startswith("PostGame_"):
        raw_video = existing_session_name[len("PostGame_"):].strip()

    clean_video = "" if raw_video in ("", "Load Same Local Video") else secure_filename(raw_video)

    existing_anns = []
    if existing_row and isinstance(existing_bundle, dict):
        existing_anns = _extract_postgame_annotations(existing_bundle, clean_video)

    incoming_raw = payload.get("annotations")
    if isinstance(incoming_raw, str):
        try:
            incoming_raw = json.loads(incoming_raw)
        except Exception:
            incoming_raw = []
    incoming_anns = incoming_raw if isinstance(incoming_raw, list) else []

    merged_annotations = (
        _merge_running_annotations(existing_anns, incoming_anns)
        if existing_row
        else _merge_running_annotations([], incoming_anns)
    )

    default_pg_name = (
        f"PostGame_{clean_video}"
        if clean_video
        else f"evalbricks_postgame_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d_%H-%M-%S')}.json"
    )
    session_name = (
        (payload.get("session_name") or (existing_session_name if existing_row else "") or default_pg_name).strip()
    )

    postgame_bundle = {
        "app": "evalbricks",
        "version": "2.0",
        "mode": "Post Game Mode",
        "mode_slug": "postgame",
        "session_name": session_name,
        "video_filename": clean_video,
        "annotations": merged_annotations,
        "record_count": len(merged_annotations),
        "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    if clean_video and existing_row:
        try:
            _save_postgame_annotations(clean_video, merged_annotations)
        except Exception as exc:
            print(f"[_build_and_save_postgame_session] Disk sync warning: {exc}")

    if existing_row:
        saved_id = existing_row["id"] if isinstance(existing_row, dict) else existing_row[0]
        cur.execute(
            f"""
            UPDATE {SESSIONS_TABLE}
            SET mode_slug = %s,
                mode_name = %s,
                session_name = %s,
                bundle = %s::jsonb,
                updated_at = NOW()
            WHERE id::text = %s AND user_id::text = %s
            """,
            (
                "postgame",
                "Post Game Mode",
                session_name,
                json.dumps(postgame_bundle),
                str(saved_id),
                str(user_id),
            ),
        )
    else:
        cur.execute(
            f"""
            INSERT INTO {SESSIONS_TABLE} (user_id, mode_slug, mode_name, session_name, bundle)
            VALUES (%s, %s, %s, %s, %s::jsonb)
            RETURNING id
            """,
            (
                str(user_id),
                "postgame",
                "Post Game Mode",
                session_name,
                json.dumps(postgame_bundle),
            ),
        )
        inserted = cur.fetchone()
        saved_id = inserted["id"] if isinstance(inserted, dict) else inserted[0]

    conn.commit()
    session["active_session_id"] = str(saved_id)
    session["loaded_session_bundle"] = postgame_bundle
    session["postgame_loaded_session"] = {
        "id": str(saved_id),
        "session_name": session_name,
        "video_filename": clean_video,
        "annotations": merged_annotations,
        "record_count": len(merged_annotations),
    }

    return {
        "ok": True,
        "session_id": str(saved_id),
        "session_name": session_name,
        "video_filename": clean_video,
        "record_count": len(merged_annotations),
        "bundle": postgame_bundle,
    }

@app.route("/api/sessions/save", methods=["POST"])
def api_save_session():
    user_id = _current_user_id()
    if not user_id:
        return jsonify({"error": "Authentication required"}), 401

    payload = request.get_json(silent=True) or {}
    raw_mode = str(payload.get("mode_slug") or payload.get("mode") or "tryout").lower()
    if "practice" in raw_mode:
        mode_slug, mode_name = "practice", "Practice Mode"
    elif "post" in raw_mode:
        mode_slug, mode_name = "postgame", "Post Game Mode"
    else:
        mode_slug, mode_name = "tryout", "TryOut Mode"

    if mode_slug == "postgame":
        try:
            with _get_db_conn() as conn:
                with conn.cursor() as cur:
                    result = _build_and_save_postgame_session(
                        user_id=user_id,
                        payload=payload,
                        conn=conn,
                        cur=cur,
                        is_postgame=True,
                    )
            return jsonify(result), 200
        except Exception as exc:
            return jsonify({"error": "Failed to save Post Game session", "details": str(exc)}), 500

    bundle = payload.get("bundle")
    if not isinstance(bundle, dict):
        return jsonify({"error": "Missing JSON session bundle"}), 400

    stamp = dt.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    session_name = payload.get("session_name") or f"evalbricks_{mode_slug}_{stamp}.json"
    record_count = _extract_record_count(bundle)
    now_dt = dt.now(timezone.utc)

    try:
        with _get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {SESSIONS_TABLE} (user_id, mode_slug, mode_name, session_name, record_count, bundle, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (user_id, mode_slug, session_name) DO UPDATE
                    SET mode_name = EXCLUDED.mode_name,
                        record_count = EXCLUDED.record_count,
                        bundle = EXCLUDED.bundle,
                        updated_at = EXCLUDED.updated_at
                    RETURNING id
                    """,
                    (
                        str(user_id),
                        mode_slug,
                        mode_name,
                        session_name,
                        record_count,
                        json.dumps(bundle),
                        now_dt,
                    ),
                )
                row = cur.fetchone()
        conn.commit()
        saved_id = row["id"] if isinstance(row, dict) else (row[0] if row else None)
        return jsonify({
            "ok": True,
            "session_id": str(saved_id) if saved_id is not None else None,
            "session_name": session_name,
            "record_count": record_count,
            "bundle": bundle,
        }), 200
    except Exception as exc:
        return jsonify({"error": "Failed to save session to database", "details": str(exc)}), 500

@app.route("/api/sessions/load/<session_id>", methods=["GET"])
def api_load_session(session_id):
    user_id = _current_user_id()
    if not user_id:
        return jsonify({"error": "Authentication required"}), 401

    try:
        with _get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT id, mode_slug, mode_name, session_name, bundle
                    FROM {SESSIONS_TABLE}
                    WHERE id::text = %s AND user_id::text = %s
                    LIMIT 1
                    """,
                    (str(session_id), user_id),
                )
                row = cur.fetchone()
    except Exception as exc:
        return jsonify({"error": "Failed to load session from database", "details": str(exc)}), 500

    if not row:
        return jsonify({"error": "Session not found"}), 404

    raw_bundle = row.get("bundle")
    if isinstance(raw_bundle, str):
        try:
            bundle = json.loads(raw_bundle)
        except Exception:
            bundle = {}
    elif isinstance(raw_bundle, dict):
        bundle = dict(raw_bundle)
    else:
        bundle = {}

    raw_slug = (row.get("mode_slug") or "").strip().lower()
    raw_mode_name = (row.get("mode_name") or "").strip().lower()
    is_postgame = raw_slug in ("postgame", "post-game", "post_game", "post game") or "post" in raw_mode_name
    mode_slug = "postgame" if is_postgame else (raw_slug or "tryout")

    session["loaded_session_bundle"] = bundle
    session["active_mode"] = row.get("mode_name") or ("Post Game Mode" if is_postgame else "TryOut Mode")

    if is_postgame:
        raw_video = (bundle.get("video_filename") or "").strip() if isinstance(bundle, dict) else ""
        if not raw_video:
            raw_session_name = (row.get("session_name") or bundle.get("session_name") or "").strip() if isinstance(bundle, dict) else (row.get("session_name") or "").strip()
            if raw_session_name.startswith("PostGame_"):
                raw_video = raw_session_name[len("PostGame_"):].strip()
        clean_video = "" if raw_video in ("", "Load Same Local Video") else secure_filename(raw_video)

        extracted = []
        candidate_containers = [bundle] if isinstance(bundle, dict) else []
        if isinstance(bundle, dict):
            for nested_key in ("bundle", "data", "session_data", "payload"):
                nested_val = bundle.get(nested_key)
                if isinstance(nested_val, dict):
                    candidate_containers.append(nested_val)

        for container in candidate_containers:
            for key in ("annotations", "segments", "records", "entries", "items"):
                val = container.get(key)
                if isinstance(val, str):
                    try:
                        val = json.loads(val)
                    except Exception:
                        val = None
                if isinstance(val, list) and len(val) > 0:
                    extracted = [dict(item) for item in val if isinstance(item, dict)]
                    break
            if extracted:
                break

        if not extracted and clean_video:
            try:
                disk_anns = _load_postgame_annotations(clean_video)
                if isinstance(disk_anns, list):
                    extracted = [dict(item) for item in disk_anns if isinstance(item, dict)]
            except Exception as load_exc:
                print(f"[api_load_session] Failed loading disk annotations: {load_exc}")

        extracted.sort(key=lambda item: _safe_float_time(item.get("start_time"), 0.0))
        loaded_session_name = (row.get("session_name") or (bundle.get("session_name") if isinstance(bundle, dict) else "") or "").strip()

        if clean_video:
            try:
                _save_postgame_annotations(clean_video, extracted)
            except Exception as save_exc:
                print(f"[api_load_session] Failed syncing postgame disk annotations: {save_exc}")

        # Keep normalized annotations on bundle too so frontend/template consumers see them
        if isinstance(bundle, dict):
            bundle["annotations"] = extracted
            bundle["record_count"] = len(extracted)
            if loaded_session_name:
                bundle["session_name"] = loaded_session_name
            if clean_video:
                bundle["video_filename"] = clean_video

        session["loaded_session_bundle"] = bundle
        session["postgame_loaded_session"] = {
            "session_name": loaded_session_name,
            "video_filename": clean_video,
            "annotations": extracted,
            "record_count": len(extracted),
        }
    else:
        if isinstance(bundle, dict):
            if "cached_raw" in bundle:
                session["cached_raw"] = bundle["cached_raw"]
            if "cached_processed" in bundle:
                session["cached_processed"] = bundle["cached_processed"]
            restore_full_session_bundle(bundle, expected_mode=row.get("mode_name"))

    return jsonify({
        "ok": True,
        "redirect": _mode_redirect_url(mode_slug),
        "bundle": bundle,
    })

@app.route("/save-local-session", methods=["POST"])
def save_local_session():
    """Saves the complete session state to disk inside instance/evalbricks/ and returns the bundle."""
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    req_data = request.get_json(silent=True) or {}
    mode_override = req_data.get("mode")
    custom_name = req_data.get("session_name")
    bundle = build_full_session_bundle(mode_override=mode_override, custom_name=custom_name)

    safe_filename = re.sub(r"[^a-zA-Z0-9_.-]", "_", bundle["session_name"])
    bundle["session_name"] = safe_filename
    session["current_session_filename"] = safe_filename

    with open(os.path.join(SESSIONS_DIR, safe_filename), "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    return jsonify({"status": "success", "filename": safe_filename, "bundle": bundle})


@app.route("/open-session/<filename>", methods=["GET"])
def open_session(filename):
    """Loads a saved server-side session file into cache and opens its mode workspace."""
    if "user_id" not in session:
        return redirect(url_for("login"))

    safe_filename = os.path.basename(filename)
    if safe_filename != filename or not safe_filename:
        return redirect(url_for("index"))

    fpath = os.path.join(SESSIONS_DIR, safe_filename)
    if not os.path.exists(fpath):
        return redirect(url_for("index"))

    with open(fpath, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    loaded_mode = restore_full_session_bundle(bundle)
    normalized_mode = (loaded_mode or "").strip().lower()

    if "post" in normalized_mode:
        raw_video = (bundle.get("video_filename") or "").strip() if isinstance(bundle, dict) else ""
        if not raw_video and safe_filename.startswith("PostGame_"):
            raw_video = safe_filename[len("PostGame_"):].strip()
        clean_video = "" if raw_video in ("", "Load Same Local Video") else secure_filename(raw_video)

        extracted = _extract_postgame_annotations(bundle, clean_video) if isinstance(bundle, dict) else []
        extracted.sort(key=lambda item: _safe_float_time(item.get("start_time"), 0.0))

        loaded_session_name = (
            (bundle.get("session_name") if isinstance(bundle, dict) else "")
            or safe_filename
        ).strip()

        if clean_video:
            try:
                _save_postgame_annotations(clean_video, extracted)
            except Exception as save_exc:
                print(f"[open_session] Failed syncing postgame disk annotations: {save_exc}")

        if isinstance(bundle, dict):
            bundle["annotations"] = extracted
            bundle["record_count"] = len(extracted)
            if loaded_session_name:
                bundle["session_name"] = loaded_session_name
            if clean_video:
                bundle["video_filename"] = clean_video

        session["active_mode"] = "Post Game Mode"
        session["loaded_session_bundle"] = bundle
        session["postgame_loaded_session"] = {
            "session_name": loaded_session_name,
            "video_filename": clean_video,
            "annotations": extracted,
            "record_count": len(extracted),
        }
        return redirect(url_for("postgame_mode"))

    mode_route_map = {
        "tryout mode": url_for("tryout_mode"),
        "tryout": url_for("tryout_mode"),
        "practice mode": url_for("practice_mode"),
        "practice": url_for("practice_mode"),
    }
    return redirect(mode_route_map.get(normalized_mode, url_for("tryout_mode")))


def _clear_postgame_session_state() -> None:
    """Clears stored Flask session keys so a new Post Game session starts blank."""
    for key in (
        "current_session_filename",
        "active_session_id",
        "loaded_session_bundle",
        "postgame_loaded_session",
        "postgame_session_id",
        "postgame_session_name",
        "postgame_video_filename",
        "postgame_annotations",
    ):
        session.pop(key, None)


@app.route("/start-mode/<mode_name>", methods=["GET"])
def start_mode(mode_name):
    if "user_id" not in session:
        return redirect(url_for("login"))

    valid_modes = {
        "tryout": "TryOut Mode",
        "practice": "Practice Mode",
        "postgame": "Post Game Mode",
    }
    if mode_name not in valid_modes:
        return redirect(url_for("index"))

    session["active_mode"] = valid_modes[mode_name]
    session["active_mode_slug"] = mode_name

    is_new = request.args.get("new") == "1"
    if is_new:
        session.pop("current_session_filename", None)
        session.pop("active_session_id", None)
        session.pop("loaded_session_bundle", None)
        if mode_name == "postgame":
            for key in (
                "postgame_loaded_session",
                "postgame_session_id",
                "postgame_session_name",
                "postgame_video_filename",
                "postgame_annotations",
            ):
                session.pop(key, None)
        for key in ALL_CACHE_KEYS:
            cache.delete(key)

    if mode_name == "tryout":
        return redirect(url_for("tryout_mode"))
    elif mode_name == "practice":
        return redirect(url_for("practice_mode"))
    else:
        if is_new:
            return redirect(url_for("postgame_mode", new=1))
        return redirect(url_for("postgame_mode"))




@app.route("/export-session", methods=["GET"])
def export_session():
    """Exports the complete session bundle as JSON (for File System API) or downloadable file."""
    if "user_id" not in session:
        if request.headers.get("X-Requested-With") == "fetch" or request.args.get("format") == "json":
            return jsonify({"error": "Unauthorized"}), 401
        return redirect(url_for("login"))

    mode_param = request.args.get("mode")
    mode_map = {"tryout": "TryOut Mode", "practice": "Practice Mode", "postgame": "Post Game Mode"}
    resolved_mode = mode_map.get(str(mode_param).lower(), mode_param) if mode_param else None

    bundle = build_full_session_bundle(mode_override=resolved_mode)
    safe_filename = re.sub(r"[^a-zA-Z0-9_.-]", "_", bundle["session_name"])

    # Also persist a backup copy in server's evalbricks directory
    with open(os.path.join(SESSIONS_DIR, safe_filename), "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    if request.headers.get("X-Requested-With") == "fetch" or request.args.get("format") == "json":
        return jsonify({"status": "success", "filename": safe_filename, "bundle": bundle})

    buffer = io.BytesIO()
    buffer.write(json.dumps(bundle, indent=2).encode("utf-8"))
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name=safe_filename,
        mimetype="application/json",
    )


@app.route("/import-session", methods=["POST"])
def import_session():
    """Restores a full session bundle from either JSON body (local folder) or multipart file upload."""
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    try:
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            bundle = payload.get("bundle") or payload
            expected_mode = payload.get("expected_mode", "")
        elif "session_file" in request.files:
            file = request.files["session_file"]
            expected_mode = request.form.get("expected_mode", "")
            bundle = json.load(file)
        else:
            return jsonify({"error": "No session payload or file provided."}), 400

        if bundle.get("app") != "evalbricks":
            return jsonify({"error": "Invalid EvalBricks session file."}), 400

        loaded_mode = restore_full_session_bundle(bundle, expected_mode=expected_mode)

        mode_route_map = {
            "TryOut Mode": url_for("tryout_mode"),
            "Practice Mode": url_for("practice_mode"),
            "Post Game Mode": url_for("postgame_mode"),
        }
        redirect_url = mode_route_map.get(loaded_mode, url_for("tryout_mode"))
        return jsonify({"status": "success", "redirect": redirect_url})
    except Exception as e:
        return jsonify({"error": f"Failed to parse session file: {str(e)}"}), 400







@app.route("/tryout-mode")
def tryout_mode():
    if "user_id" not in session:
        return redirect(url_for("login"))
    session["active_mode"] = "TryOut Mode"
    raw_session = cache.get("cached_raw") or []
    processed_session = cache.get("cached_processed") or []
    uploaded_session = cache.get("cached_uploaded") or []
    return render_template_string(
        TRYOUT_MODE_HTML,
        shared_nav=SHARED_NAV,
        session_top_bar=SESSION_TOP_BAR_HTML,
        active_mode=session["active_mode"],
        raw_count=len(raw_session),
        processed_count=len(processed_session),
        uploaded_count=len(uploaded_session),
    )


@app.route("/practice-mode", methods=["GET"])
def practice_mode():
    if "user_id" not in session:
        return redirect(url_for("login"))

    session["active_mode"] = "Practice Mode"
    session["active_mode_slug"] = "practice"
    return render_template_string(
        PRACTICE_MODE_HTML,
        shared_nav=SHARED_NAV,
        active_mode="Practice Mode",
    )

def _extract_postgame_bundle_annotations(bundle: dict) -> list:
    if not isinstance(bundle, dict):
        return []
    raw_data = bundle.get("data_json")
    if isinstance(raw_data, str):
        try:
            raw_data = json.loads(raw_data)
        except Exception:
            raw_data = {}

    for source in (bundle, raw_data if isinstance(raw_data, dict) else {}):
        anns = source.get("annotations")
        if isinstance(anns, list) and len(anns) > 0:
            sorted_anns = [dict(row) for row in anns if isinstance(row, dict)]
            sorted_anns.sort(key=lambda item: _safe_float_time(item.get("start_time"), 0.0))
            return sorted_anns
    return []


def _load_db_postgame_annotations(user_id, video_filename: str, session_name: str | None = None) -> list:
    if not user_id:
        return []
    safe_video = secure_filename((video_filename or "").strip())
    clean_session = (session_name or "").strip()
    try:
        with _get_db_conn() as conn:
            with conn.cursor() as cur:
                if clean_session:
                    cur.execute(
                        f"""
                        SELECT data_json
                        FROM {SESSIONS_TABLE}
                        WHERE user_id = %s AND session_name = %s
                        ORDER BY updated_at DESC
                        LIMIT 1
                        """,
                        (str(user_id), clean_session),
                    )
                else:
                    cur.execute(
                        f"""
                        SELECT data_json
                        FROM {SESSIONS_TABLE}
                        WHERE user_id = %s
                          AND (
                              data_json->>'video_filename' = %s
                              OR session_name = %s
                          )
                        ORDER BY updated_at DESC
                        LIMIT 1
                        """,
                        (str(user_id), safe_video, f"PostGame_{safe_video}"),
                    )
                row = cur.fetchone()
                if row:
                    payload = row if isinstance(row, dict) else {"data_json": row[0]}
                    return _extract_postgame_bundle_annotations(payload)
    except Exception:
        pass
    return []


@app.route("/postgame-mode", methods=["GET"])
def postgame_mode():
    if "user_id" not in session:
        return redirect(url_for("login"))
    session["active_mode"] = "Post Game Mode"
    session["active_mode_slug"] = "postgame"

    is_new_session = (
        request.args.get("new") in ("1", "true", "yes")
        or bool(session.pop("new_session_requested", False))
    )
    postgame_sessions = _list_postgame_video_sessions()

    if is_new_session:
        _clear_postgame_session_state()
        return render_template_string(
            POSTGAME_MODE_HTML,
            shared_nav=SHARED_NAV,
            active_mode="Post Game Mode",
            video_filename="",
            session_name="",
            annotations=[],
            postgame_sessions=postgame_sessions,
        )

    raw_video = (request.args.get("video") or request.args.get("video_filename") or "").strip()
    selected_session = (request.args.get("session") or request.args.get("session_name") or "").strip()
    user_id = session.get("user_id")

    loaded_session = session.pop("postgame_loaded_session", None)
    loaded_bundle = {}

    if isinstance(loaded_session, dict) and loaded_session:
        if not selected_session:
            selected_session = str(loaded_session.get("session_name") or "").strip()
        if isinstance(loaded_session.get("bundle"), dict):
            loaded_bundle = dict(loaded_session["bundle"])
        else:
            loaded_bundle = dict(loaded_session)

    if not loaded_bundle and isinstance(session.get("loaded_session_bundle"), dict):
        active_slug = str(session.get("active_mode_slug") or "").strip().lower()
        cand_bundle = dict(session["loaded_session_bundle"])
        if active_slug == "postgame" or "annotations" in cand_bundle:
            loaded_bundle = cand_bundle
            if not selected_session:
                selected_session = str(loaded_bundle.get("session_name") or "").strip()

    if selected_session and user_id and not loaded_bundle:
        try:
            with _get_db_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        SELECT session_name, bundle
                        FROM {SESSIONS_TABLE}
                        WHERE user_id::text = %s AND session_name = %s
                        ORDER BY updated_at DESC
                        LIMIT 1
                        """,
                        (str(user_id), selected_session),
                    )
                    row = cur.fetchone()
                    if row:
                        if not selected_session:
                            selected_session = str(
                                row.get("session_name") if isinstance(row, dict) else row[0] or ""
                            ).strip()
                        raw_bundle = row.get("bundle") if isinstance(row, dict) else row[1]
                        parsed = _parse_json_dict(raw_bundle)
                        if isinstance(parsed, dict):
                            loaded_bundle = parsed
        except Exception as exc:
            print(f"[postgame_mode] Failed loading session {selected_session}: {exc}")
            loaded_bundle = {}

    bundle_video = ""
    if isinstance(loaded_bundle, dict):
        for k in ("video_filename", "filename", "video"):
            candidate = str(loaded_bundle.get(k) or "").strip()
            if candidate and not candidate.lower().endswith(".json"):
                bundle_video = (
                    candidate if candidate == "Load Same Local Video" else secure_filename(candidate)
                )
                break

    if raw_video:
        selected_video = (
            raw_video if raw_video == "Load Same Local Video" else secure_filename(raw_video)
        )
    elif bundle_video:
        selected_video = bundle_video
    else:
        selected_video = "Load Same Local Video"

    annotations = []
    if isinstance(loaded_session, dict) and isinstance(loaded_session.get("annotations"), list):
        annotations = [dict(item) for item in loaded_session["annotations"] if isinstance(item, dict)]

    if not annotations and isinstance(loaded_bundle, dict) and loaded_bundle:
        extracted = _extract_postgame_bundle_annotations(loaded_bundle)
        if not extracted:
            extracted = _extract_postgame_bundle_annotations({"data_json": loaded_bundle})
        if isinstance(extracted, list):
            annotations = [dict(item) for item in extracted if isinstance(item, dict)]

    lookup_key = "" if selected_video == "Load Same Local Video" else selected_video

    if not annotations and lookup_key:
        disk_anns = _load_postgame_annotations(lookup_key)
        if isinstance(disk_anns, list) and disk_anns:
            annotations = [dict(item) for item in disk_anns if isinstance(item, dict)]

    if not annotations and (lookup_key or selected_session):
        try:
            db_annotations = _load_db_postgame_annotations(
                user_id=user_id,
                video_filename=lookup_key,
                session_name=selected_session or None,
            )
            if db_annotations:
                annotations = (
                    _save_postgame_annotations(lookup_key, db_annotations)
                    if lookup_key
                    else db_annotations
                )
        except Exception as db_exc:
            print(f"[postgame_mode] DB annotations fallback failed: {db_exc}")

    annotations.sort(key=lambda item: _safe_float_time(item.get("start_time"), 0.0))

    return render_template_string(
        POSTGAME_MODE_HTML,
        shared_nav=SHARED_NAV,
        active_mode="Post Game Mode",
        video_filename=selected_video,
        session_name=selected_session or f"PostGame_{selected_video}",
        annotations=annotations,
        postgame_sessions=postgame_sessions,
    )


ALLOW_ANY_VIDEO_EXTENSION = True


@app.route("/postgame-mode/upload-video", methods=["POST"])
def postgame_upload_video():
    file = request.files.get("file")
    if not file or not file.filename:
        return redirect("/postgame-mode")

    ext = (
        file.filename.rsplit(".", 1)[1].lower().strip()
        if "." in file.filename
        else ""
    )
    if not ALLOW_ANY_VIDEO_EXTENSION and ext not in ALLOWED_VIDEO_EXTENSIONS:
        return redirect("/postgame-mode")

    safe_name = secure_filename(file.filename)
    if not safe_name:
        safe_name = f"uploaded_video.{ext}" if ext else "uploaded_video.mp4"

    save_path = os.path.join(POSTGAME_UPLOAD_DIR, safe_name)
    file.save(save_path)
    return redirect(f"/postgame-mode?video={safe_name}")

@app.route("/postgame-mode/media/<path:filename>")
def postgame_media(filename):
    safe_name = secure_filename(filename)
    return send_from_directory(POSTGAME_UPLOAD_DIR, safe_name)


@app.route("/postgame-mode/save-transcript", methods=["POST"])
def postgame_save_transcript():
    video_filename = secure_filename((request.form.get("video_filename") or "").strip())
    start_time = (request.form.get("start_time") or "0.0").strip()
    end_time = (request.form.get("end_time") or start_time).strip()
    transcript_text = (request.form.get("text") or "").strip()

    if not transcript_text:
        return jsonify({"success": False, "error": "Empty notation text"}), 400
    if not video_filename:
        return jsonify({"success": False, "error": "No active video selected"}), 400

    annotations = _load_postgame_annotations(video_filename)
    annotations.append({
        "start_time": start_time,
        "end_time": end_time,
        "text": transcript_text,
    })
    updated = _save_postgame_annotations(video_filename, annotations)
    return jsonify({
        "success": True,
        "start_time": start_time,
        "end_time": end_time,
        "text": transcript_text,
        "notations_count": len(updated),
        "annotations": updated,
    })


@app.route("/postgame-mode/clear-annotations", methods=["POST"])
def postgame_clear_annotations():
    video_filename = secure_filename((request.form.get("video_filename") or "").strip())
    if not video_filename:
        return jsonify({"success": False, "error": "No active video selected"}), 400

    t_path = _postgame_transcript_path(video_filename)
    if os.path.exists(t_path):
        os.remove(t_path)
    return jsonify({"success": True, "notations_count": 0})





@app.route("/soccer-grade")
def soccer_grade():
    if "user_id" not in session:
        return redirect(url_for("login"))
    raw_records = cache.get("cached_raw") or []
    processed_records = cache.get("cached_processed") or []
    active_mode = session.get("active_mode", "TryOut Mode")
    return render_template_string(
        SOCCER_INTERFACE_HTML,
        shared_nav=SHARED_NAV,
        active_mode=active_mode,
        has_raw=len(raw_records) > 0,
        has_processed=len(processed_records) > 0,
        raw_records=raw_records,
        processed_records=processed_records,
        raw_records_json=json.dumps(raw_records),
        processed_records_json=json.dumps(processed_records),
    )


@app.route("/soccer-grade/sync-raw", methods=["POST"])
def sync_raw():
    if "user_id" not in session: return redirect(url_for("login"))
    req_data = request.get_json()
    if req_data and 'data' in req_data:
        cache.set('cached_raw', req_data['data'])
    return jsonify({"status": "synchronized"})

class TranscriptSegment(BaseModel):
    text: str = Field(description="The separate raw text segment from the transcript.")
    score: int = Field(description="Score from 100 to 0 rating how closely the text evaluates a single specific player's trait or characteristic. 100 = direct evaluation of one player. Lower scores (closer to 0) = general instructions, weird text, or event sequences involving multiple players.")

class TranscriptLog(BaseModel):
    segments: list[TranscriptSegment] = Field(description="List of segmented text chunks extracted from the transcript with their evaluation scores.")




def _raw_row_fingerprint(row) -> str:
    """Creates a stable key for a raw transcript row so it is never processed twice."""
    if isinstance(row, (list, tuple)) and len(row) >= 2:
        ts = str(row[0] or "").strip()
        txt = str(row[1] or "").strip()
        return f"{ts}::{txt}"
    if isinstance(row, dict):
        ts = str(row.get("Timestamp") or row.get("timestamp") or row.get("time") or "").strip()
        txt = str(row.get("Transcript") or row.get("text") or row.get("transcript") or "").strip()
        return f"{ts}::{txt}"
    return str(row).strip()


def _parse_llm_json_with_retry(generate_fn, max_attempts: int = 2) -> dict:
    """Calls generate_fn() and parses JSON, retrying cleanly on JSONDecodeError."""
    last_err = None
    for attempt in range(max_attempts):
        raw_text = (generate_fn(attempt) or "").strip()
        if not raw_text:
            last_err = ValueError("Empty response from model")
            continue

        cleaned = raw_text
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        candidate = cleaned[start : end + 1] if start != -1 and end != -1 and end > start else cleaned

        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_err = exc
            continue

    raise last_err




@app.route("/soccer-grade/split-dataframe", methods=["POST"])
def split_dataframe():
    try:
        data = request.get_json() or {}
        raw_rows = data.get("raw_rows", [])
        if not raw_rows:
            return jsonify({"status": "success", "processed_records": []})

        existing_processed = cache.get("cached_processed") or []
        seen_keys = set(cache.get("processed_raw_keys") or [])

        # Backfill fingerprints/timestamps from already-processed records so loaded sessions don't re-process
        processed_timestamps = {
            str(p.get("Timestamp") or p.get("timestamp") or "").strip()
            for p in existing_processed
            if isinstance(p, dict) and (p.get("Timestamp") or p.get("timestamp"))
        }
        processed_texts = {
            str(p.get("Transcript") or p.get("text") or p.get("transcript") or "").strip().lower()
            for p in existing_processed
            if isinstance(p, dict) and (p.get("Transcript") or p.get("text") or p.get("transcript"))
        }

        unprocessed_rows = []
        for r in raw_rows:
            fp = _raw_row_fingerprint(r)
            if isinstance(r, (list, tuple)) and len(r) >= 2:
                r_ts = str(r[0] or "").strip()
                r_txt = str(r[1] or "").strip()
            elif isinstance(r, dict):
                r_ts = str(r.get("Timestamp") or r.get("timestamp") or r.get("time") or "").strip()
                r_txt = str(r.get("Transcript") or r.get("text") or r.get("transcript") or "").strip()
            else:
                r_ts = ""
                r_txt = str(r or "").strip()

            already_done = (
                fp in seen_keys
                or (r_ts and r_ts in processed_timestamps)
                or (r_txt and any(r_txt.lower() in pt or pt in r_txt.lower() for pt in processed_texts if len(pt) > 8))
            )
            if not already_done:
                unprocessed_rows.append(r)

        if not unprocessed_rows:
            return jsonify({
                "status": "success",
                "processed_records": [],
                "message": "No new unprocessed rows to process."
            })

        df_raw = pd.DataFrame(unprocessed_rows)
        if len(df_raw.columns) >= 2:
            df_raw.columns = ['Timestamp', 'Transcript']
        else:
            return jsonify({"status": "error", "message": "Invalid data format received."}), 400

        # FIX: Join only the raw transcript text without prepending the timestamp string
        transcript_batch_str = "\n".join([str(row['Transcript']) for _, row in df_raw.iterrows()])

        prompt = f"""
Analyze the following batch of transcript texts, break each down into natural segments/sentences, and for each segment:
1. Extract the raw segment text cleanly without keeping any redundant timestamps or metadata.
   - the segment should have a subject (e.g., "Player 17", "Player 3", "Number 23")
2. Assign a score from 100 to 0 based on how well it evaluates a specific individual player's trait/characteristic:
   - Score 51 to 100 by integers: Directly evaluates an individual player.
   - Lower scores / 0: General instructions, noise, or multi-player sequences.

Return a JSON object with a single key "segments" containing a list of objects, each with "text" (string) and "score" (integer).

Batch Transcripts:
{transcript_batch_str}
"""

        model_options = ['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemini-2.5-flash']
        random.shuffle(model_options)

   

        def _generate_json_attempt(attempt: int) -> str:
            attempt_prompt = (
                prompt
                if attempt == 0
                else prompt + "\n\nReturn strictly valid JSON with key 'segments' and escape any internal quotes."
            )
            for idx, chosen_model in enumerate(model_options):
                if attempt > 0 and idx == 0 and len(model_options) > 1:
                    continue
                try:
                    print(f"Attempting model: {chosen_model} (attempt {attempt + 1})")
                    resp = client2.models.generate_content(
                        model=chosen_model,
                        contents=attempt_prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.1,
                        ),
                    )
                    text_val = getattr(resp, 'text', None)
                    if text_val:
                        return text_val
                except Exception as model_err:
                    print(f"Model {chosen_model} failed/unavailable: {model_err}")
                    continue
            return ""

        rows = []
        parsed_segments = []
        try:
            data_dict = _parse_llm_json_with_retry(_generate_json_attempt, max_attempts=2)
            parsed_segments = data_dict.get("segments", [])
        except Exception as parse_err:
            print(f"JSON parsing error: {parse_err}")

        
        response = None
        for chosen_model in model_options:
            try:
                print(f"Attempting model: {chosen_model}")
                response = client2.models.generate_content(
                    model=chosen_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                if response and getattr(response, 'text', None):
                    break
            except Exception as model_err:
                print(f"Model {chosen_model} failed/unavailable: {model_err}")
                continue

        rows = []
        parsed_segments = []
        if getattr(response, 'text', None):
            try:
                cleaned_text = response.text.strip()
                if cleaned_text.startswith("```json"):
                    cleaned_text = cleaned_text[7:-3].strip()
                elif cleaned_text.startswith("```"):
                    cleaned_text = cleaned_text[3:-3].strip()
                data_dict = json.loads(cleaned_text)
                parsed_segments = data_dict.get("segments", [])
            except Exception as parse_err:
                print(f"JSON parsing error: {parse_err}")

        if parsed_segments:
            first_row = unprocessed_rows[0] if unprocessed_rows else {}
            if isinstance(first_row, dict):
                default_ts = first_row.get('Timestamp', '')
            elif isinstance(first_row, (list, tuple)) and len(first_row) > 0:
                default_ts = str(first_row[0])
            else:
                default_ts = str(first_row)

            for seg in parsed_segments:
                if isinstance(seg, dict):
                    seg_text = seg.get('text', '')
                    seg_score = int(seg.get('score', 0))
                else:
                    seg_text = getattr(seg, 'text', '')
                    seg_score = int(getattr(seg, 'score', 0))
                rows.append({
                    "Timestamp": default_ts,
                    "Transcript": seg_text,
                    "Score": max(0, min(100, seg_score)),
                })

        for r in unprocessed_rows:
            seen_keys.add(_raw_row_fingerprint(r))

        cache.set("cached_processed", existing_processed + rows)
        cache.set("processed_raw_keys", list(seen_keys))

        return jsonify({
            "status": "success",
            "processed_records": rows,
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/soccer-grade/process-audio", methods=["POST"])
def process_audio():
    if "user_id" not in session: 
        return redirect(url_for("login"))
    if not client:
        return jsonify({"status": "error", "message": "Mistral API client context check failed."}), 500
    
    if 'audio_data' not in request.files:
        return jsonify({"status": "error", "message": "No audio data received"}), 400
    
    audio_file = request.files['audio_data']
    temp_filename = "temp_recording.webm"
    audio_file.save(temp_filename)
    
    try:
        with open(temp_filename, "rb") as f:
            transcription_response = client.audio.transcriptions.complete(
                model="voxtral-mini-latest",
                file={"content": f.read(), "file_name": temp_filename}
            )
        detected_text = transcription_response.text.strip()
    except Exception as e:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
        return jsonify({"status": "error", "message": f"Transcription structural layer failure: {str(e)}"}), 500
    
    if os.path.exists(temp_filename):
        os.remove(temp_filename)
    
    if not detected_text:
        detected_text = "[Unintelligible audio recorded]"
    else:
        ones = {
            'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 
            'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 
            'ten': 10, 'eleven': 11, 'twelve': 12, 'thirteen': 13, 
            'fourteen': 14, 'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 
            'eighteen': 18, 'nineteen': 19
        }
        tens = {
            'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50, 
            'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90
        }

        def replace_compound(match):
            t_word, o_word = match.groups()
            val = tens.get(t_word.lower(), 0) + ones.get(o_word.lower(), 0)
            return str(val)

        compound_pattern = r'\b(' + '|'.join(tens.keys()) + r')[\s-](' + '|'.join(ones.keys()) + r')\b'
        detected_text = re.sub(compound_pattern, replace_compound, detected_text, flags=re.IGNORECASE)

        for word, val in tens.items():
            detected_text = re.sub(r'\b' + word + r'\b', str(val), detected_text, flags=re.IGNORECASE)

        for word, val in ones.items():
            detected_text = re.sub(r'\b' + word + r'\b', str(val), detected_text, flags=re.IGNORECASE)
    
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return jsonify({"status": "success", "transcript": detected_text, "timestamp": current_time})
   

@app.route("/upload-manager")
def upload_manager():
    if "user_id" not in session:
        return redirect(url_for("login"))
    active_mode = session.get("active_mode", "TryOut Mode")
    raw_session = cache.get('cached_raw') or []
    processed_session = cache.get('cached_processed') or []
    uploaded_session = cache.get('cached_uploaded') or []
    was_overridden = cache.get('processed_was_overridden') or False

    raw_data_table = pd.DataFrame(raw_session).to_html(classes='table', index=False) if raw_session else None
    processed_data_table = pd.DataFrame(processed_session).to_html(classes='table', index=False) if processed_session else None
    uploaded_data_table = pd.DataFrame(uploaded_session).to_html(classes='table', index=False) if uploaded_session else None

    return render_template_string(
        UPLOAD_PAGE_HTML,
        active_mode=active_mode,
        raw_data_table=raw_data_table,
        processed_data_table=processed_data_table,
        uploaded_data_table=uploaded_data_table,
        was_overridden=was_overridden
    )

@app.route("/upload-manager/submit-file", methods=["POST"])
def submit_uploaded_file():
    if "user_id" not in session: return redirect(url_for("login"))
    if 'uploaded_csv' not in request.files:
        return "No file selected", 400
    file = request.files['uploaded_csv']
    if file.filename == '':
        return "Empty file selection", 400
    
    try:
        uploaded_df = pd.read_csv(file)
        cache.set('cached_uploaded', uploaded_df.to_dict(orient='records'))
        return render_template_string("<h3>Ingestion complete!</h3><p>File parsed successfully.</p><script>setTimeout(function(){window.location.href='/upload-manager';}, 1200);</script>")
    except Exception as e:
        return f"Error analyzing data structure: {str(e)}", 500

@app.route("/upload-manager/override-processed", methods=["POST"])
def override_processed_data():
    if "user_id" not in session: return redirect(url_for("login"))
    if 'mock_processed_csv' not in request.files:
        return "No file selected for testing override", 400
    file = request.files['mock_processed_csv']
    if file.filename == '':
        return "Empty file selection", 400
    
    try:
        mock_df = pd.read_csv(file)
        cache.set('cached_processed', mock_df.to_dict(orient='records'))
        cache.set('processed_was_overridden', True)
        return render_template_string("<h3>Testing Override Applied!</h3><p>Exploded dataset frame temporarily swapped.</p><script>setTimeout(function(){window.location.href='/upload-manager';}, 1200);</script>")
    except Exception as e:
        return f"Error applying template mock override: {str(e)}", 500

@app.route("/create-lineup")
def create_lineup():
    if "user_id" not in session:
        return redirect(url_for("login"))
    active_mode = session.get("active_mode", "TryOut Mode")
    raw_session = cache.get('cached_raw') or []
    processed_session = cache.get('cached_processed') or []
    uploaded_session = cache.get('cached_uploaded') or []
    selected_sport = cache.get('selected_sport') or ''
    selected_format = cache.get('selected_format') or ''
    blueprint_table = cache.get('cached_blueprint')

    return render_template_string(
        LINEUP_PAGE_HTML,
        raw_count=len(raw_session),
        processed_count=len(processed_session),
        uploaded_count=len(uploaded_session),
        selected_sport=selected_sport,
        selected_format=selected_format,
        active_mode=active_mode,
        blueprint_table=blueprint_table
    )
VALID_SPORT_FORMATS = {
    'soccer': {'7v7', '9v9', '11v11'},
    'basketball': {'5v5', '3v3'},
    'volleyball': {'6x6', '2v2'},
}

DEFAULT_SPORT_FORMATS = {
    'soccer': '7v7',
    'basketball': '5v5',
    'volleyball': '6x6',
}

@app.route("/create-lineup/select-sport", methods=["POST"])
def select_sport_sync():
    if "user_id" not in session:
        return redirect(url_for("login"))
    req_body = request.get_json(silent=True) or {}
    if 'sport_type' in req_body:
        sport_val = req_body['sport_type']
        cache.set('selected_sport', sport_val)
        sport_key = str(sport_val).strip().lower()
        current_fmt = str(cache.get('selected_format') or '').strip().lower()
        if sport_key in VALID_SPORT_FORMATS and current_fmt not in VALID_SPORT_FORMATS[sport_key]:
            cache.set('selected_format', DEFAULT_SPORT_FORMATS[sport_key])
        return jsonify({"status": "sport_cached"})
    return jsonify({"status": "no_sport_type"}), 400

@app.route("/create-lineup/select-format", methods=["POST"])
def select_format_sync():
    if "user_id" not in session:
        return redirect(url_for("login"))
    req_body = request.get_json()
    if req_body and 'format_type' in req_body:
        cache.set('selected_format', req_body['format_type'])
        return jsonify({"status": "format_cached"})

@app.route("/create-lineup/clear-blueprint", methods=["POST"])
def clear_blueprint():
    if "user_id" not in session: 
        return redirect(url_for("login"))
    cache.delete('cached_blueprint')
    return jsonify({"status": "success"})




import time

SOCCER_POSITION_NAMES = {
    'GK': 'Goalkeeper',
    'LDB': 'Left Defender Back',
    'CDB': 'Center Defender Back/Libero',
    'RDB': 'Right Defender Back',
    'LM': 'Left Midfielder',
    'CM': 'Center Midfielder/Attacking Midfielder/Sweeper',
    'RM': 'Right Midfielder',
    'LFW': 'Left Forward/Left Winger',
    'CF': 'Center Forward/Striker/false 9 ',
    'RFW': 'Right Forward/Right Winger'
}

VOLLEYBALL_POSITION_NAMES = {
    # 6v6 / 6x6 roles & aliases
    'S': 'Setter (Front & Back)',
    'SET': 'Setter (Front & Back)',
    'OH': 'Outside Hitter (Front & Back)',
    'MB': 'Middle Blocker (Front)',
    'OPP': 'Opposite / Right-Side Hitter (Front & Back)',
    'RS': 'Opposite / Right-Side Hitter (Front & Back)',
    'L': 'Libero (Back Only)',
    'LI': 'Libero (Back Only)',
    'DS': 'Defensive Specialist (Back)',
    # 2v2 side preferences
    'R': 'Right Side (Serve-Receive / Attacking / Setting)',
    'LS': 'Left Side (Serve-Receive / Attacking / Setting)'
}

BASKETBALL_POSITION_NAMES = {
    # 5v5 standard roles
    'PG': 'Point Guard (Primary Ball Handler / Playmaker / Perimeter)',
    'SG': 'Shooting Guard (Perimeter Scorer / Spacer / Secondary Handler)',
    'SF': 'Small Forward (Two-Way Wing / Slasher / Multi-Position Defender)',
    'PF': 'Power Forward (Stretch Forward / Weak-Side Rebounder / Forward-Center)',
    'C': 'Center (Rim Protector / Paint Anchor / Pick-and-Roll Finisher)',
    # 3v3 half-court roles
    'G': 'Guard (Perimeter Initiator / Spacer / Drive-and-Kick)',
    'W': 'Wing (Cut / Corner Shooter / Switch Defender)',
    'B': 'Big (Screen Setter / Paint Finisher / Rebounder)'
}

SPORT_POSITION_NAMES = {
    'soccer': SOCCER_POSITION_NAMES,
    'volleyball': VOLLEYBALL_POSITION_NAMES,
    'basketball': BASKETBALL_POSITION_NAMES
}


def _extract_positions_count(format_type: str) -> str:
    if not format_type:
        return "standard"
    fmt = str(format_type).strip().lower()
    for sep in ("v", "x"):
        if sep in fmt:
            prefix = fmt.split(sep, 1)[0].strip()
            if prefix.isdigit():
                return prefix
    return "standard"


def _build_board_position_context(sport_key: str, active_board_players: list) -> tuple[str, str]:
    pos_map = SPORT_POSITION_NAMES.get(sport_key)
    if not pos_map or not active_board_players:
        return "", ""

    raw_items = []
    for p in active_board_players:
        if isinstance(p, dict) and p.get('pos'):
            raw_items.append((str(p.get('pos')).strip(), p.get('zone')))

    if not raw_items:
        return "", ""

    raw_codes = [code for code, _ in raw_items]
    seen_counts = {}
    processed_full_names = []
    summary_items = []

    for code, zone in raw_items:
        base_name = pos_map.get(code, code)
        seen_counts[code] = seen_counts.get(code, 0) + 1

        if seen_counts[code] > 1 or raw_codes.count(code) > 1:
            labeled_name = f"{base_name} _{seen_counts[code]}"
        else:
            labeled_name = base_name

        processed_full_names.append(labeled_name)
        if sport_key in ('volleyball', 'basketball') and zone is not None:
            summary_items.append(f"{labeled_name} [Z{zone}]")
        else:
            summary_items.append(labeled_name)

    if sport_key == 'soccer':
        context_str = (
            f" Specifically, base the positions on this exact tactical board layout: "
            f"{', '.join(processed_full_names)}. For duplicate position roles (like _1 and _2), "
            f"detail their shared core traits as well as their distinct tactical responsibilities and "
            f"differing traits. Determine if 1 is more offensive and attacking while others are more defensive"
        )
    elif sport_key == 'volleyball':
        context_str = (
            f" Specifically, base the positions on this exact volleyball court layout: "
            f"{', '.join(summary_items)}. For duplicate position roles (like _1 and _2) or "
            f"multi-zone/side designations, detail their shared core traits as well as their "
            f"distinct rotational, front-row vs. back-row, attacking/blocking, serve-receive, "
            f"and defensive responsibilities."
        )
    elif sport_key == 'basketball':
        context_str = (
            f" Specifically, base the positions on this exact basketball court layout: "
            f"{', '.join(summary_items)}. For duplicate position roles (like _1 and _2) or "
            f"zone/spacing roles, detail their shared core traits as well as their distinct "
            f"perimeter vs. paint spacing, pick-and-roll/off-ball action, rebounding, transition, "
            f"and on/off-ball defensive responsibilities."
        )
    else:
        context_str = f" Specifically, base the positions on this layout: {', '.join(processed_full_names)}."

    return context_str, " → ".join(summary_items)


@app.route("/create-lineup/generate-tactics", methods=["POST"])
def generate_tactics():
    if "user_id" not in session:
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    if not API_KEY:
        return jsonify({"status": "error", "message": "Mistral API key missing."}), 500

    req_body = request.get_json() or {}
    sport = req_body.get("sport") or cache.get('selected_sport') or "Soccer"
    format_type = req_body.get("format_type") or cache.get('selected_format') or "11v11"
    active_board_players = req_body.get("board_players", [])

    cache.set('selected_sport', sport)
    cache.set('selected_format', format_type)

    # --- Process Positions & Handle Duplicate Suffixes (_1, _2) ---
    sport_key = str(sport).strip().lower()
    position_context_str, board_summary_html = _build_board_position_context(
        sport_key, active_board_players
    )
    positions_count = _extract_positions_count(format_type)

    prompt_instruction = f"""Generate a JSON list of exactly {positions_count} positions for a {sport} team playing a {format_type} formation. {position_context_str} Each item in the list must be an object with two keys: "Position" and "Description". For the "Description" field, aggregate 5 different scout perspectives (Tactical Analyst, Elite Coach, Veteran Scout, Sports Scientist, and Data Modeler) into a single, cohesive block of text detailing sport and position characteristics, psychological traits, key technical skills, and where applicable, shared vs. differing traits for paired and multiple roles. Compliment the roles with offensive and defensive traits and skills. Output ONLY a valid JSON array. Do not use crazy and weird punctuation like @ and *"""

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    def _request_tactics_json_str(attempt: int) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a lead sports data architect/general manager/coach combining multi-scout evaluations. "
                    "Return ONLY a valid JSON array of objects with 'Position' and 'Description' keys. "
                    "No markdown code blocks, no extra commentary, no weird characters like * or @."
                    + (
                        " CRITICAL: Your previous output failed JSON parsing. Escape any internal double quotes "
                        "inside string values and output strictly valid JSON only."
                        if attempt > 0
                        else ""
                    )
                ),
            },
            {"role": "user", "content": prompt_instruction},
        ]
        payload = {
            "model": "ministral-3b-2512",
            "messages": messages,
            "temperature": 0.2 if attempt == 0 else 0.05,
        }

        api_response = None
        for req_attempt in range(3):
            try:
                api_response = requests.post(
                    "https://api.mistral.ai/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=60,
                )
                if api_response.status_code == 429:
                    time.sleep(2 ** req_attempt)
                    continue
                break
            except Exception as e:
                if req_attempt == 2:
                    raise RuntimeError(f"Mistral request failed: {str(e)}") from e
                time.sleep(1 + req_attempt)

        if not api_response or api_response.status_code != 200:
            err_msg = api_response.text if api_response else "No response received"
            raise RuntimeError(f"Mistral API error: {err_msg}")

        data = api_response.json()
        raw_content = data["choices"][0]["message"]["content"].strip()

        if "```" in raw_content:
            raw_content = re.sub(r"^```(?:json)?\s*", "", raw_content, flags=re.IGNORECASE | re.MULTILINE)
            raw_content = re.sub(r"\s*```$", "", raw_content, flags=re.MULTILINE)
            raw_content = raw_content.strip()

        # Clean common JSON syntax errors (trailing commas before ] or })
        raw_content = re.sub(r",\s*([\]}])", r"\1", raw_content)

        # If the model returned a JSON list [...], wrap it in {"items": ...} so _parse_llm_json_with_retry parses a JSON object
        if raw_content.lstrip().startswith("["):
            start = raw_content.find("[")
            end = raw_content.rfind("]")
            list_candidate = raw_content[start:end + 1] if start != -1 and end != -1 and end > start else raw_content
            try:
                parsed_list = json.loads(list_candidate)
                return json.dumps({"items": parsed_list})
            except json.JSONDecodeError:
                # Let _parse_llm_json_with_retry raise JSONDecodeError and trigger retry
                return list_candidate

        return raw_content

    try:
        parsed_obj = _parse_llm_json_with_retry(_request_tactics_json_str, max_attempts=2)
        if isinstance(parsed_obj, dict) and "items" in parsed_obj:
            parsed_json = parsed_obj["items"]
        elif isinstance(parsed_obj, list):
            parsed_json = parsed_obj
        else:
            parsed_json = [parsed_obj]

        if not isinstance(parsed_json, list):
            return jsonify({"status": "error", "message": "Model output was not a JSON array."}), 500

        return jsonify({
            "status": "success",
            "sport": sport,
            "format_type": format_type,
            "board_summary_html": board_summary_html,
            "tactics": parsed_json,
        })
    except Exception as e:
        return jsonify({"status": "error", "message": f"Pipeline failure: {str(e)}"}), 500



@app.route("/analytics")
def analytics():
    if "user_id" not in session:
        return redirect(url_for("login"))
    active_mode = session.get("active_mode", "TryOut Mode")
    raw_session = cache.get('cached_raw') or []
    processed_session = cache.get('cached_processed') or []
    uploaded_session = cache.get('cached_uploaded') or []
    blueprint_table = cache.get('cached_blueprint')
    was_overridden = cache.get('processed_was_overridden') or False

    raw_table = pd.DataFrame(raw_session).to_html(classes='table', index=False) if raw_session else None
    processed_table = pd.DataFrame(processed_session).to_html(classes='table', index=False) if processed_session else None
    uploaded_table = pd.DataFrame(uploaded_session).to_html(classes='table', index=False) if uploaded_session else None
    similarity_results_table = cache.get('similarity_results_html')
    position_rankings_json = cache.get('position_rankings_json')

    barchart_data = cache.get('barchart_data')
    wordcloud_data = cache.get('wordcloud_data')
    barchart_data_json = json.dumps(barchart_data) if barchart_data else None
    sankey_json = cache.get('sankey_json')

    return render_template_string(
        ANALYTICS_PAGE_HTML,
        raw_table=raw_table,
        active_mode=active_mode,
        processed_table=processed_table,
        uploaded_table=uploaded_table,
        blueprint_table=blueprint_table,
        was_overridden=was_overridden,
        similarity_results_table=similarity_results_table,
        position_rankings_json=position_rankings_json,
        barchart_data_json=barchart_data_json,
        wordcloud_data=wordcloud_data,
        sankey_json=sankey_json
    )

@app.route("/analytics/clear-metrics", methods=["POST"])
def clear_metrics_dataframe():
    if "user_id" not in session: return redirect(url_for("login"))
    cache.delete('similarity_results_html')
    cache.delete('position_rankings_json')
    cache.delete('barchart_data')
    cache.delete('wordcloud_data')
    cache.delete('sankey_json')
    return render_template_string("<h3>Results Dataframe Flushed</h3><script>window.location.href='/analytics';</script>")

@app.route("/analytics/compute-metrics", methods=["POST"])
def compute_metrics():
    if "user_id" not in session: return redirect(url_for("login"))
    processed_session = cache.get('cached_processed') or []
    uploaded_session = cache.get('cached_uploaded') or []
    blueprint_html = cache.get('cached_blueprint')
    
    if not processed_session:
        return "Error: Processed Player Evaluations dataset frame missing.", 400
        
    if not uploaded_session and not blueprint_html:
        return "Error: Missing ideal target vectors. Load an external spreadsheet or generate a Line Up blueprint first.", 400
        
    player_evals_df = pd.DataFrame(processed_session)
    player_evals_df = player_evals_df[player_evals_df['Score'] >= 50]
    player_evals_df.columns = [str(c).strip() for c in player_evals_df.columns]
    
    player_col = next((c for c in player_evals_df.columns if c.lower() == 'player'), None)
    if player_col:
        player_evals_df.rename(columns={player_col: 'Player'}, inplace=True)
    else:
        target_col = 'Transcript' if 'Transcript' in player_evals_df.columns else (
            'Description' if 'Description' in player_evals_df.columns else player_evals_df.columns[-1]
        )
        player_evals_df['Player'] = player_evals_df[target_col].apply(
            lambda x: re.search(r'(player\s+\d+|\d+)', str(x), re.I).group(1) if re.search(r'(player\s+\d+|\d+)', str(x), re.I) else "Unknown"
        )
        
    desc_col = next((c for c in player_evals_df.columns if c.lower() == 'description'), None)
    if desc_col:
        player_evals_df.rename(columns={desc_col: 'Description'}, inplace=True)
    elif 'Transcript' in player_evals_df.columns:
        player_evals_df['Description'] = player_evals_df['Transcript']
    else:
        player_evals_df['Description'] = player_evals_df[player_evals_df.columns[-1]]

    player_evals_df['Description'] = player_evals_df.apply(
        lambda row: re.sub(
            rf"(?i)(?:^|\b)(?:\S+\s+)?{re.escape(str(row['Player']))}\b[,.\s:-]*", 
            "", 
            str(row['Description']), 
            count=1
        ).strip(),
        axis=1
    )

    # --- NORMALIZE PLAYER NAMES TO FIX CASE SENSITIVITY ---
    player_evals_df['Player'] = player_evals_df['Player'].apply(
        lambda x: f"Player {str(x).strip().title().replace('Player', '').strip()}" 
        if str(x).strip().lower().startswith('player') 
        else f"Player {str(x).strip().title()}" if str(x).strip().isdigit() 
        else str(x).strip().title()
    )

    player_evals_df = (
        player_evals_df[['Player', 'Description']]
        .groupby('Player', as_index=False)['Description']
        .agg(' '.join)
    )
        
    if uploaded_session:
        ideal_player_df = pd.DataFrame(uploaded_session)
    else:
        try:
            ideal_player_df = pd.read_html(blueprint_html)[0]
        except Exception:
            return "Error parsing system blueprint data frames.", 500
            
    ideal_player_df.columns = [str(c).strip() for c in ideal_player_df.columns]
    
    pos_col = next((c for c in ideal_player_df.columns if c.lower() == 'position'), None)
    if pos_col:
        ideal_player_df.rename(columns={pos_col: 'Position'}, inplace=True)
    else:
        ideal_player_df.rename(columns={ideal_player_df.columns[0]: 'Position'}, inplace=True)
        
    desc_target_col = next((c for c in ideal_player_df.columns if c.lower() == 'description'), None)
    if desc_target_col:
        ideal_player_df.rename(columns={desc_target_col: 'Description'}, inplace=True)
    elif len(ideal_player_df.columns) >= 2:
        ideal_player_df.rename(columns={ideal_player_df.columns[1]: 'Description'}, inplace=True)
            
    try:
        
        player_texts = player_evals_df["Description"].tolist()
        ideal_texts = ideal_player_df["Description"].tolist()  # (or whatever column name ideal_player_df uses)

        all_embeddings = get_mistral_embeddings(player_texts + ideal_texts)
        player_embeddings = all_embeddings[:len(player_texts)]
        ideal_embeddings = all_embeddings[len(player_texts):]
        
        
        #player_embeddings = [get_mistral_embeddings(desc) or [0]*1024 for desc in player_evals_df["Description"]]
        #ideal_embeddings = [get_mistral_embeddings(desc) or [0]*1024 for desc in ideal_player_df["Description"]]
        
        similarity_matrix = cosine_similarity(player_embeddings, ideal_embeddings)
        similarity_df = pd.DataFrame(similarity_matrix, index=player_evals_df["Player"], columns=ideal_player_df["Position"])
        
        top_players_per_position = {}
        for position in similarity_df.columns:
            top_players = similarity_df[position].sort_values(ascending=False)
            top_players_per_position[position] = top_players
            
        results = []
        for position, players in top_players_per_position.items():
            for player, score in players.items():
                results.append({
                    "Position": position,
                    "Confidence Score": round(float(score), 4),
                    "Player": player
                })
                
        results_df = pd.DataFrame(results)
        results_df.sort_values(by=["Position", "Confidence Score"], ascending=[True, False], inplace=True)
        results_df = results_df[["Position", "Confidence Score", "Player"]]
        cache.set('similarity_results_html', results_df.to_html(classes='table', index=False))
        
        position_rankings = {}
        for pos, group in results_df.groupby("Position", sort=False):
            position_rankings[pos] = [
                {"player": str(row["Player"]), "score": round(float(row["Confidence Score"]), 4)}
                for _, row in group.iterrows()
            ]
        cache.set('position_rankings_json', json.dumps(position_rankings))
        
        all_players = list(results_df['Player'].unique())
        all_positions = list(results_df['Position'].unique())
        
        labels = all_players + all_positions
        player_indices = {p: i for i, p in enumerate(all_players)}
        position_indices = {pos: i + len(all_players) for i, pos in enumerate(all_positions)}
        
        color_palette = px.colors.qualitative.Plotly * 3
        player_colors = {player: color_palette[i % len(color_palette)] for i, player in enumerate(all_players)}
        
        node_colors = []
        for label in labels:
            if label in player_colors:
                node_colors.append(player_colors[label])
            else:
                node_colors.append("#6c757d")
                
        sources = []
        targets = []
        values = []
        link_colors = []
        
        for _, row in results_df.sort_values('Confidence Score', ascending=False).groupby('Position', as_index=False).head(5).iterrows():
            player = row['Player']
            pos = row['Position']
            score = float(row['Confidence Score'])
            
            sources.append(player_indices[player])
            targets.append(position_indices[pos])
            values.append(score * 50)
            
            hex_color = player_colors.get(player, "#17a2b8").lstrip('#')
            rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            link_colors.append(f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.4)")
        
        dynamic_height = max(950, len(player_indices) * 32)

        sankey_fig = go.Figure(go.Sankey(
            arrangement="snap",
            node=dict(
                pad=24,
                thickness=24,
                line=dict(color="black", width=0.5),
                label=labels,
                color=node_colors
            ),
            link=dict(
                source=sources,
                target=targets,
                value=values,
                color=link_colors
            )
        ))
        
        sankey_fig.update_layout(
            title_text="Player-to-Position Flow Alignment",
            font=dict(size=13),
            height=dynamic_height,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        cache.set('sankey_json', sankey_fig.to_json())
        
        barchart_data = []
        for position, pos_data in top_players_per_position.items():
            barchart_data.append({
                "position": position,
                "players": list(pos_data.index),
                "scores": [round(float(v), 3) for v in pos_data.values]
            })
        cache.set('barchart_data', barchart_data)
        
        player_text = player_evals_df.groupby('Player')['Description'].apply(lambda x: ' '.join(x.astype(str))).to_dict()
        stopwords = set(STOPWORDS)
        wordcloud_data = []
        
        for player, raw_text in player_text.items():
            clean_tokens = " ".join(re.findall(r'\b\w{4,}\b', raw_text.lower()))
            if not clean_tokens.strip():
                continue
                
            wc = WordCloud(
                width=300,
                height=200,
                max_words=25,
                background_color='white',
                stopwords=stopwords,
                min_font_size=8,
                prefer_horizontal=0.8
            ).generate(clean_tokens)
            
            img = wc.to_image()
            buf = io.BytesIO()
            img.save(buf, format='PNG')
            b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            
            wordcloud_data.append({
                "player": player,
                "img": b64
            })
            
        cache.set('wordcloud_data', wordcloud_data)
        
        return render_template_string("<h3>Matrix Calculations Completed!</h3><script>window.location.href='/analytics';</script>")
        
    except Exception as e:
        return f"Execution matrix construction failure: {str(e)}", 500


# =====================================================================
# # SECTION 1: HTML INTERFACES (FRONTEND UI LAYOUTS)                    #
# =====================================================================
LOGIN_PAGE_HTML = """
<!DOCTYPE html>
<html>
<head><title>Sports Grader Login</title></head>
<body style="font-family: sans-serif; display: flex; justify-content: center; align-items: center; height: 100vh; background-color: #f4f6f9;">
    
    <div style="background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); width: 320px; text-align: center;">
        <h2>Sports Grader Login</h2>
        <form action="/login" method="POST">
            <input type="email" name="email" placeholder="Email" required style="width: 100%; padding: 10px; margin: 5px 0; border: 1px solid #ccc; border-radius: 4px; box-sizing: border-box;"><br>
            <input type="password" name="password" placeholder="Password" required style="width: 100%; padding: 10px; margin: 5px 0; border: 1px solid #ccc; border-radius: 4px; box-sizing: border-box;"><br>
            <button type="submit" style="width: 100%; padding: 10px; background: #007bff; color: white; border: none; border-radius: 4px; cursor: pointer; margin-top: 10px;">Log In</button>
        </form>
        <p style="font-size: 13px; margin-top: 15px;">
            <a href="#" onclick="document.getElementById('reset-modal').style.display='block'" style="color: #dc3545; text-decoration: none;">Forgot Password? (Reset Account)</a>
        </p>
        <p style="font-size: 14px;">Don't have an account? <a href="#" onclick="document.getElementById('reg-modal').style.display='block'">Create Account</a></p>
    </div>

    <div id="reg-modal" style="display:none; position:fixed; top:10%; left:50%; transform: translateX(-50%); background:white; padding:20px; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.2); width: 320px;">
        <h3>Register Account</h3>
        <form action="/register" method="POST">
            <input type="text" name="first_name" placeholder="First Name" required style="width: 100%; padding: 8px; margin: 5px 0; box-sizing: border-box;"><br>
            <input type="text" name="last_name" placeholder="Last Name" required style="width: 100%; padding: 8px; margin: 5px 0; box-sizing: border-box;"><br>
            <input type="email" name="email" placeholder="Email Address" required style="width: 100%; padding: 8px; margin: 5px 0; box-sizing: border-box;"><br>
            <input type="password" name="password" placeholder="Password (min 8 chars)" minlength="8" required style="width: 100%; padding: 8px; margin: 5px 0; box-sizing: border-box;"><br>
            
            <div style="text-align: left; margin: 10px 0; font-size: 12px;">
                <input type="checkbox" name="agreement" id="agreement" required>
                <label for="agreement">I agree to the <a href="terms.pdf" target="_blank">Terms of Service</a></label>
            </div>

            <button type="submit" style="width: 100%; padding: 10px; background: #28a745; color: white; border: none; border-radius: 4px; cursor: pointer;">Register & Send 2FA</button>
        </form>
        <button onclick="document.getElementById('reg-modal').style.display='none'" style="margin-top:10px; background:none; border:none; color:red; cursor:pointer;">Cancel</button>
    </div>

    <div id="reset-modal" style="display:none; position:fixed; top:10%; left:50%; transform: translateX(-50%); background:white; padding:20px; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.2); width: 320px;">
        <h3 style="color: #007bff;">Reset Password</h3>
        <p style="font-size: 12px; color: #666;">Enter your email and a new password to update your account.</p>
        <form action="/reset-password" method="POST">
            <input type="email" name="email" placeholder="Enter your Email" required style="width: 100%; padding: 8px; margin: 5px 0; box-sizing: border-box;"><br>
            <input type="password" name="new_password" placeholder="New Password" required style="width: 100%; padding: 8px; margin: 5px 0; box-sizing: border-box;"><br>
            <button type="submit" style="width: 100%; padding: 10px; background: #007bff; color: white; border: none; border-radius: 4px; cursor: pointer;">Update Password</button>
        </form>
        <button onclick="document.getElementById('reset-modal').style.display='none'" style="margin-top:10px; background:none; border:none; color:black; cursor:pointer;">Cancel</button>
    </div>

</body>
</html>
"""

VERIFY_2FA_PAGE_HTML = """
<!DOCTYPE html>
<html>
<head><title>Two-Factor Authentication</title></head>
<body style="font-family: sans-serif; display: flex; justify-content: center; align-items: center; height: 100vh; background-color: #f4f6f9;">
    <div style="background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); width: 320px; text-align: center;">
        <h2 style="color: #007bff;">2-Factor Security</h2>
        <p style="font-size: 13px; color: #555;">We sent a 6-digit code from <strong>contact@evalbricks.com</strong> to {{ email }}.</p>
        <form action="/verify-2fa" method="POST">
            <input type="text" name="otp_code" placeholder="000000" maxlength="6" pattern="\\d{6}" required style="width: 100%; padding: 12px; margin: 10px 0; font-size: 20px; letter-spacing: 5px; text-align: center; border: 1px solid #ccc; border-radius: 4px; box-sizing: border-box;"><br>
            
            <div style="text-align: left; margin: 10px 0; font-size: 13px; color: #555;">
                <input type="checkbox" name="remember_device" id="remember_device" checked>
                <label for="remember_device">Remember this device for 30 days</label>
            </div>

            <button type="submit" style="width: 100%; padding: 10px; background: #28a745; color: white; border: none; border-radius: 4px; cursor: pointer; margin-top: 10px; font-weight: bold;">Verify & Continue</button>
        </form>
        <p style="font-size: 12px; margin-top: 15px;"><a href="/login" style="color: #666;">Cancel and return to login</a></p>
    </div>
</body>
</html>
"""

SHARED_CSS = """
<script async src="https://www.googletagmanager.com/gtag/js?id=G-W0VN6S115E"></script>
<script>
  window.dataLayer = window.dataLayer || [];
  function gtag(){dataLayer.push(arguments);}
  gtag('js', new Date());
  gtag('config', 'G-W0VN6S115E');
</script>
<script async src="https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js?client=ca-pub-7701989446566369" crossorigin="anonymous"></script>
<style>
:root {--primary-color: #007bff; --success-color: #28a745; --danger-color: #dc3545; --info-color: #17a2b8; --purple-color: #6f42c1; --dark-bg: #f4f6f9; --card-bg: #ffffff; --text-main: #333333; }
 * { box-sizing: border-box; }
 body {font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 10px; background: var(--dark-bg); color: var(--text-main); line-height: 1.5; }
 .container {background: var(--card-bg); width: 100%; max-width: 1100px; margin: 10px auto 40px auto; padding: 20px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.05); }
 h1, h2, h3, h4 { margin-top: 0; color: #111; }
 .btn-group {display: flex; flex-wrap: wrap; gap: 10px; margin: 15px 0; justify-content: center; }
 button, .btn-link {flex: 1 1 calc(50% - 10px); min-width: 140px; padding: 12px 18px; font-size: 14px; font-weight: bold; cursor: pointer; border: none; border-radius: 8px; transition: all 0.2s ease; text-align: center; display: inline-block; }
 @media (min-width: 768px) {body { padding: 30px; } .container { padding: 40px; } button, .btn-link { flex: 0 1 auto; } }
 button:disabled { background: #ccc !important; cursor: not-allowed; transform: none !important; }
 .table-wrap {width: 100%; overflow-x: auto; margin-top: 15px; border: 1px solid #dee2e6; border-radius: 6px; -webkit-overflow-scrolling: touch; }
 table {width: 100%; border-collapse: collapse; background: white; white-space: nowrap; }
 th, td {border: 1px solid #dee2e6; padding: 10px 14px; text-align: left; font-size: 13px; }
 th { background-color: #f8f9fa; position: sticky; top: 0; }
 .responsive-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px; margin-top: 15px; }
 .plot-card {background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 15px; text-align: center; display: flex; flex-direction: column; }
 .plot-card h4 {margin: 0 0 10px 0; font-size: 14px; color: #333; }
 .chart-container {position: relative; height: 200px; width: 100%; }
 .plot-card img {width: 100%; height: auto; border-radius: 4px; }
 .top-nav { display: flex; flex-wrap: wrap; gap: 8px; background: var(--card-bg); padding: 12px 15px; border-radius: 10px; box-shadow: 0 4px 12px rgba(0,0,0,0.05); margin: 10px auto 20px auto; width: 100%; max-width: 1100px; align-items: center; justify-content: center; }
 .top-nav a { text-decoration: none; color: var(--text-main); font-size: 13px; font-weight: 600; padding: 8px 14px; border-radius: 6px; transition: all 0.2s ease-in-out; background: var(--dark-bg); display: flex; align-items: center; gap: 6px; }
 .top-nav a:hover { background: var(--primary-color); color: white; transform: translateY(-2px); }
 .top-nav a.nav-home { background: #333; color: white; }
 .top-nav a.nav-home:hover { background: #111; }
 .top-nav a.nav-logout { background: #dc3545; color: white; margin-left: auto; }
 .top-nav a.nav-logout:hover { background: #c82333; }
 @media (min-width: 768px) { .top-nav { justify-content: flex-start; padding: 15px 25px; gap: 12px; } .top-nav a { font-size: 14px; padding: 10px 16px; } }
</style>
"""

SHARED_NAV = """
<nav class="top-nav">
    <a href="/" class="nav-home">🏠 Hub</a>
    <a href="/soccer-grade">🎤 Voice Logger</a>
    <a href="/upload-manager">📁 Data Manager</a>
    <a href="/create-lineup">⚽ Line Up</a>
    <a href="/analytics">📊 Analytics</a>
    <a href="/logout" class="nav-logout">🚪 Log Out</a>
</nav>
"""

SESSION_TOP_BAR_HTML = """
<div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; max-width: 1100px; margin: 12px auto 16px auto; padding: 12px 18px; background: #0f172a; color: #f8fafc; border-radius: 10px; border: 1px solid rgba(148, 163, 184, 0.22); box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);">
    <div style="display: flex; align-items: center; gap: 10px;">
        <span style="color: #94a3b8; font-size: 0.85rem; font-weight: 500;">Active Mode:</span>
        <span id="topBarActiveModeBadge" style="background: rgba(37, 99, 235, 0.2); color: #60a5fa; border: 1px solid rgba(96, 165, 250, 0.45); padding: 4px 12px; border-radius: 999px; font-size: 0.85rem; font-weight: 700;">
            {{ active_mode or 'TryOut Mode' }}
        </span>
        <span id="topBarSaveFeedback" style="font-size: 0.8rem; color: #34d399; font-weight: 600;"></span>
    </div>
    <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 10px;">
        <a href="/" style="color: #cbd5e1; background: #1e293b; border: 1px solid #334155; text-decoration: none; font-size: 0.85rem; font-weight: 600; padding: 7px 13px; border-radius: 6px;">
            Mode Hub
        </a>
        <button type="button" onclick="triggerTopBarLoad()" style="color: #e2e8f0; background: #1e293b; border: 1px solid #475569; font-size: 0.85rem; font-weight: 600; padding: 7px 13px; border-radius: 6px; cursor: pointer;">
            📂 Import JSON File
        </button>
        <button type="button" onclick="triggerTopBarSave()" style="background: #2563eb; color: #ffffff; border: none; font-size: 0.85rem; font-weight: 700; padding: 7px 15px; border-radius: 6px; cursor: pointer;">
            💾 Save Session to DB
        </button>
        <input type="file" id="topBarSessionFile" accept=".json" style="display: none;" onchange="handleTopBarSessionUpload(event)">
    </div>
</div>
<script>
(function hydrateTopBarMode() {
    const badge = document.getElementById('topBarActiveModeBadge');
    if (!badge) return;
    const params = new URLSearchParams(window.location.search);
    const fromQuery = params.get('mode');
    const fromStorage = sessionStorage.getItem('evalbricks_active_mode');
    const currentText = badge.textContent.trim();
    const resolved = fromQuery || (currentText && currentText !== 'None' ? currentText : fromStorage) || 'TryOut Mode';
    badge.textContent = resolved;
    sessionStorage.setItem('evalbricks_active_mode', resolved);
})();

function getTopBarModeInfo() {
    const badge = document.getElementById('topBarActiveModeBadge');
    const modeName = (badge && badge.textContent.trim()) || sessionStorage.getItem('evalbricks_active_mode') || 'TryOut Mode';
    const lower = modeName.toLowerCase();
    const slug = lower.includes('practice') ? 'practice' : (lower.includes('post') ? 'postgame' : 'tryout');
    return { modeName, slug };
}

async function triggerTopBarSave() {
    const { modeName, slug } = getTopBarModeInfo();
    const feedbackEl = document.getElementById('topBarSaveFeedback');
    if (feedbackEl) feedbackEl.textContent = 'Saving to database...';

    try {
        const expRes = await fetch(`/export-session?format=json&mode=${encodeURIComponent(slug)}`, {
            headers: { 'X-Requested-With': 'fetch' }
        });
        const expPayload = await expRes.json();
        if (!expRes.ok || !expPayload.bundle) {
            alert(expPayload.error || 'Could not export session data.');
            if (feedbackEl) feedbackEl.textContent = '';
            return;
        }

        const rootEl = document.getElementById('postgame-workspace');
        const rootVideo = rootEl ? (rootEl.dataset.videoFilename || '').trim() : '';
        let storedVideo = '';
        try {
            storedVideo = (sessionStorage.getItem('eb_pg_video_filename') || '').trim();
        } catch (_) {}

        const pgVideoFilename = (
            (typeof resolvePostgameVideoFilename === 'function' ? resolvePostgameVideoFilename() : '') ||
            (window.postgameVideoFilename || '').trim() ||
            (rootVideo && rootVideo !== 'Load Same Local Video' ? rootVideo : '') ||
            (storedVideo && storedVideo !== 'Load Same Local Video' ? storedVideo : '') ||
            (typeof expPayload.bundle.video_filename === 'string' ? expPayload.bundle.video_filename.trim() : '') ||
            ''
        ).split(/[\\/]/).pop().trim();

        const bundlePayload = Object.assign({}, expPayload.bundle);
        if (slug === 'postgame') {
            bundlePayload.video_filename = pgVideoFilename;
            if (!bundlePayload.session_name && pgVideoFilename) {
                bundlePayload.session_name = `PostGame_${pgVideoFilename}`;
            }
        }

        const saveBody = {
            mode_slug: slug,
            mode: modeName,
            session_name: expPayload.filename || (slug === 'postgame' && pgVideoFilename ? `PostGame_${pgVideoFilename}` : null),
            bundle: bundlePayload
        };

        if (slug === 'postgame') {
            saveBody.video_filename = pgVideoFilename;
            if (window.postgameActiveSessionId) {
                saveBody.session_id = String(window.postgameActiveSessionId).trim();
            }
            if (Array.isArray(window.postgameAnnotations)) {
                saveBody.annotations = window.postgameAnnotations;
            }
        }

        const saveRes = await fetch('/api/sessions/save', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(saveBody)
        });
        const saveData = await saveRes.json();
        if (!saveRes.ok || !saveData.ok) {
            alert((saveData && saveData.error) || 'Could not save session to database.');
            if (feedbackEl) feedbackEl.textContent = '';
            return;
        }

        if (slug === 'postgame' && typeof hydratePostgameSessionState === 'function') {
            hydratePostgameSessionState({
                id: saveData.session_id || window.postgameActiveSessionId,
                session_name: saveData.session_name || bundlePayload.session_name,
                video_filename: saveData.video_filename || pgVideoFilename,
                annotations: Array.isArray(saveData.annotations) ? saveData.annotations : bundlePayload.annotations
            });
        }

        if (feedbackEl) {
            const savedLabel = (saveData.session && saveData.session.name) || saveData.session_name || bundlePayload.session_name || 'session';
            feedbackEl.textContent = `✓ Saved ${savedLabel}`;
            setTimeout(() => { feedbackEl.textContent = ''; }, 4000);
        }
    } catch (err) {
        alert('Error saving session: ' + (err.message || err));
        if (feedbackEl) feedbackEl.textContent = '';
    }
}
function triggerTopBarLoad() {
    const input = document.getElementById('topBarSessionFile');
    if (input) input.click();
}

async function handleTopBarSessionUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    const { modeName } = getTopBarModeInfo();
    const formData = new FormData();
    formData.append('session_file', file);
    formData.append('expected_mode', modeName);

    try {
        const res = await fetch('/import-session', { method: 'POST', body: formData });
        const data = await res.json();
        if (res.ok && data.redirect) {
            window.location.href = data.redirect;
        } else {
            alert(data.error || 'Could not load session file.');
        }
    } catch (err) {
        alert('Error loading session file: ' + err.message);
    } finally {
        event.target.value = '';
    }
}
</script>
"""
LANDING_PAGE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EvalBricks | Select Mode</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: #0b1120;
            color: #f8fafc;
            min-height: 100vh;
            padding: 24px 16px 60px;
        }
        .container {
            max-width: 1160px;
            margin: 0 auto;
        }
        .header-row {
            display: flex;
            justify-content: flex-end;
            margin-bottom: 16px;
        }
        .logout-link {
            color: #cbd5e1;
            background: #1e293b;
            border: 1px solid #334155;
            text-decoration: none;
            font-size: 0.875rem;
            font-weight: 600;
            padding: 8px 14px;
            border-radius: 8px;
        }
        .logout-link:hover {
            background: #334155;
            color: #ffffff;
        }
        .hero {
            margin-bottom: 24px;
        }
        .hero h1 {
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin-bottom: 6px;
        }
        .hero h1 span {
            color: #60a5fa;
        }
        .hero p {
            color: #94a3b8;
            font-size: 0.95rem;
        }
        .modes-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
            gap: 20px;
            align-items: start;
        }
        .mode-card {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 22px;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.25);
        }
        .badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 5px 10px;
            border-radius: 999px;
            margin-bottom: 14px;
        }
        .badge-active {
            background: rgba(37, 99, 235, 0.22);
            color: #60a5fa;
            border: 1px solid rgba(96, 165, 250, 0.45);
        }
        .badge-independent {
            background: rgba(100, 116, 139, 0.2);
            color: #cbd5e1;
            border: 1px solid rgba(148, 163, 184, 0.3);
        }
        .mode-title {
            font-size: 1.35rem;
            font-weight: 700;
            margin-bottom: 8px;
        }
        .mode-desc {
            color: #94a3b8;
            font-size: 0.9rem;
            line-height: 1.45;
            margin-bottom: 18px;
            min-height: 40px;
        }
        .create-btn {
            display: block;
            width: 100%;
            text-align: center;
            text-decoration: none;
            background: #2563eb;
            color: #ffffff;
            font-weight: 700;
            font-size: 0.95rem;
            padding: 12px 16px;
            border-radius: 8px;
            border: none;
            cursor: pointer;
        }
        .create-btn:hover {
            background: #1d4ed8;
        }
        .divider {
            height: 1px;
            background: rgba(148, 163, 184, 0.16);
            margin: 20px 0 16px;
        }
        .sessions-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 10px;
            margin-bottom: 12px;
        }
        .sessions-header h2 {
            font-size: 1rem;
            font-weight: 700;
        }
        .save-mode-btn {
            background: #1e293b;
            color: #e2e8f0;
            border: 1px solid #475569;
            border-radius: 7px;
            padding: 6px 11px;
            font-size: 0.8rem;
            font-weight: 600;
            cursor: pointer;
        }
        .save-mode-btn:hover {
            background: #334155;
            color: #ffffff;
        }
        .empty-sessions {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(148, 163, 184, 0.14);
            color: #94a3b8;
            border-radius: 8px;
            padding: 14px;
            text-align: center;
            font-size: 0.85rem;
        }
        .session-list {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .session-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 10px;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 8px;
            padding: 10px 12px;
        }
        .session-name {
            background: none;
            border: none;
            color: #f8fafc;
            font-size: 0.85rem;
            font-weight: 600;
            text-align: left;
            cursor: pointer;
            word-break: break-word;
        }
        .session-name:hover {
            color: #60a5fa;
        }
        .session-meta {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-shrink: 0;
        }
        .session-pill {
            font-size: 0.72rem;
            color: #94a3b8;
            background: #1e293b;
            padding: 3px 8px;
            border-radius: 999px;
        }
        .session-open-link {
            background: none;
            border: none;
            color: #60a5fa;
            font-size: 0.8rem;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
        }
        .session-open-link:hover {
            text-decoration: underline;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header-row">
            <a class="logout-link" href="/logout">🚪 Log Out</a>
        </div>

        <div class="hero">
            <h1>Eval<span>Bricks</span> Workspace Modes</h1>
            <p>Cloud-saved sessions by mode.</p>
        </div>

        <div class="modes-grid">
            <div class="mode-card">
                <span class="badge badge-active">Independent Mode</span>
                <div class="mode-title">TryOut Mode</div>
                <div class="mode-desc">Full tryout evaluation workspace with independent TryOut sessions.</div>
                <a class="create-btn" href="/start-mode/tryout?new=1" onclick="sessionStorage.setItem('evalbricks_active_mode', 'TryOut Mode')">+ Create New Session</a>
                <div class="divider"></div>
                <div class="sessions-header">
                    <h2>TryOut Sessions</h2>
                   
                </div>
                <div id="sessions-tryout"><div class="empty-sessions">Loading sessions...</div></div>
            </div>

            <div class="mode-card">
                <span class="badge badge-independent">Coming Soon</span>
                <div class="mode-title">Practice Mode</div>
                <div class="mode-desc">Practice evaluation workspace with its own independent Practice sessions.</div>
                <a class="create-btn" href="/start-mode/practice?new=1" onclick="sessionStorage.setItem('evalbricks_active_mode', 'Practice Mode')">+ Create New Session</a>
                <div class="divider"></div>
                <div class="sessions-header">
                    <h2>Practice Sessions</h2>
                   
                </div>
                <div id="sessions-practice"><div class="empty-sessions">Loading sessions...</div></div>
            </div>

            <div class="mode-card">
                <span class="badge badge-active">Independent Mode</span>
                <div class="mode-title">Post Game Mode</div>
                <div class="mode-desc">Post-game evaluation workspace with its own independent Post Game sessions.</div>
                <a class="create-btn" href="/start-mode/postgame?new=1" onclick="sessionStorage.setItem('evalbricks_active_mode', 'Post Game Mode')">+ Create New Session</a>
                <div class="divider"></div>
                <div class="sessions-header">
                    <h2>Post Game Sessions</h2>
                   
                </div>
                <div id="sessions-postgame"><div class="empty-sessions">Loading sessions...</div></div>
            </div>
        </div>
    </div>

<script>
(function () {
    const sessionsByMode = {
        tryout: [],
        practice: [],
        postgame: []
    };

    const MODE_EMPTY_LABELS = {
        tryout: 'No TryOut sessions saved yet.',
        practice: 'No Practice sessions saved yet.',
        postgame: 'No Post Game sessions saved yet.'
    };

    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, '&')
            .replace(/</g, '<')
            .replace(/>/g, '>')
            .replace(/"/g, '"');
    }

    function getSessionRecordCount(slug, item) {
        if (!item || typeof item !== 'object') return 0;

        const directCandidates = [
            item.recordCount,
            item.record_count,
            item.annotations_count,
            item.count
        ];
        for (let i = 0; i < directCandidates.length; i++) {
            const val = directCandidates[i];
            if (typeof val === 'number' && Number.isFinite(val)) {
                return val;
            }
            if (typeof val === 'string' && val.trim() !== '' && !Number.isNaN(Number(val))) {
                return Number(val);
            }
        }

        if (slug === 'postgame') {
            if (Array.isArray(item.annotations)) {
                return item.annotations.length;
            }
            if (item.bundle && Array.isArray(item.bundle.annotations)) {
                return item.bundle.annotations.length;
            }
            if (item.bundle && typeof item.bundle.record_count === 'number') {
                return item.bundle.record_count;
            }
        }

        return 0;
    }

    function renderModeList(slug) {
        const container = document.getElementById('sessions-' + slug);
        if (!container) return;
        const list = sessionsByMode[slug] || [];
        if (!list.length) {
            container.innerHTML = '<div class="empty-sessions">' + MODE_EMPTY_LABELS[slug] + '</div>';
            return;
        }
        container.innerHTML = '<div class="session-list">' + list.map(function (item, idx) {
            const count = getSessionRecordCount(slug, item);
            return '<div class="session-row">' +
                '<button type="button" class="session-name" data-slug="' + slug + '" data-idx="' + idx + '">' + escapeHtml(item.name) + '</button>' +
                '<div class="session-meta">' +
                '<span class="session-pill">' + count + ' records</span>' +
                '<button type="button" class="session-open-link" data-slug="' + slug + '" data-idx="' + idx + '">Open Session →</button>' +
                '</div></div>';
        }).join('') + '</div>';

        container.querySelectorAll('[data-slug][data-idx]').forEach(function (btn) {
            btn.addEventListener('click', function () {
                loadSupabaseSession(btn.getAttribute('data-slug'), Number(btn.getAttribute('data-idx')));
            });
        });
    }

    async function refreshSessionsFromSupabase() {
        const modes = ['tryout', 'practice', 'postgame'];
        await Promise.all(modes.map(async function (slug) {
            const container = document.getElementById('sessions-' + slug);
            try {
                const res = await fetch('/api/sessions?mode=' + encodeURIComponent(slug), {
                    cache: 'no-store',
                    credentials: 'same-origin'
                });
                const data = await res.json();
                if (!res.ok) {
                    const msg = (data && (data.details || data.error)) || ('HTTP ' + res.status);
                    if (container) {
                        container.innerHTML = '<div class="empty-sessions">Error: ' + escapeHtml(msg) + '</div>';
                    }
                    return;
                }
                sessionsByMode[slug] = (data && data.sessions && Array.isArray(data.sessions[slug]))
                    ? data.sessions[slug]
                    : [];
                renderModeList(slug);
            } catch (err) {
                console.error('Failed to load ' + slug + ' sessions:', err);
                if (container) {
                    container.innerHTML = '<div class="empty-sessions">Error: ' + escapeHtml(err.message || String(err)) + '</div>';
                }
            }
        }));
    }

    window.loadSupabaseSession = async function (slug, idx) {
        const item = (sessionsByMode[slug] || [])[idx];
        if (!item || !item.id) return;
        try {
            const res = await fetch('/api/sessions/load/' + encodeURIComponent(item.id), {
                credentials: 'same-origin'
            });
            const data = await res.json();
            if (res.ok && data.redirect) {
                window.location.href = data.redirect;
            } else {
                alert((data && data.error) || 'Could not load session from database.');
            }
        } catch (err) {
            alert('Error loading session: ' + (err.message || err));
        }
    };

    window.saveCurrentToModeFolder = async function (modeName, slug) {
        try {
            const expRes = await fetch('/export-session?format=json&mode=' + encodeURIComponent(slug), {
                headers: { 'X-Requested-With': 'fetch' },
                credentials: 'same-origin'
            });
            const expData = await expRes.json();
            if (!expRes.ok || !expData.bundle) {
                alert((expData && expData.error) || 'Could not export session data.');
                return;
            }

            const saveRes = await fetch('/api/sessions/save', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                credentials: 'same-origin',
                body: JSON.stringify({
                    mode_slug: slug,
                    mode: modeName,
                    session_name: expData.filename || null,
                    bundle: expData.bundle
                })
            });
            const saveData = await saveRes.json();
            if (!saveRes.ok || !saveData.ok) {
                alert((saveData && saveData.error) || 'Could not save session to database.');
                return;
            }

            await refreshSessionsFromSupabase();
        } catch (err) {
            alert('Error saving session to database: ' + (err.message || err));
        }
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', refreshSessionsFromSupabase);
    } else {
        refreshSessionsFromSupabase();
    }
})();
</script>
</body>
</html>
"""

TRYOUT_MODE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>EvalBricks | TryOut Mode</title>
<style>
  :root {
    /* Core 4 EvalBricks Accent Colors & Shades */
    --eb-brick: #ea580c;
    --eb-brick-hover: #c2410c;
    --eb-brick-deep: #9a3412;
    --eb-brick-soft: rgba(234, 88, 12, 0.16);
    --eb-brick-tint: #fdba74;
    --eb-brick-bg: rgba(234, 88, 12, 0.16);
    --eb-brick-border: rgba(234, 88, 12, 0.42);
    --eb-brick-text: #fdba74;

    --eb-cobalt: #2563eb;
    --eb-cobalt-hover: #1d4ed8;
    --eb-cobalt-deep: #1e40af;
    --eb-cobalt-soft: rgba(37, 99, 235, 0.18);
    --eb-cobalt-tint: #93c5fd;
    --eb-cobalt-bg: rgba(37, 99, 235, 0.2);
    --eb-cobalt-border: rgba(37, 99, 235, 0.45);
    --eb-cobalt-text: #93c5fd;

    --eb-amber: #f59e0b;
    --eb-amber-hover: #d97706;
    --eb-amber-deep: #b45309;
    --eb-amber-soft: rgba(245, 158, 11, 0.16);
    --eb-amber-tint: #fcd34d;
    --eb-amber-bg: rgba(245, 158, 11, 0.16);
    --eb-amber-border: rgba(245, 158, 11, 0.42);
    --eb-amber-text: #fcd34d;

    --eb-emerald: #10b981;
    --eb-emerald-hover: #059669;
    --eb-emerald-deep: #047857;
    --eb-emerald-soft: rgba(16, 185, 129, 0.16);
    --eb-emerald-tint: #6ee7b7;
    --eb-emerald-bg: rgba(16, 185, 129, 0.16);
    --eb-emerald-border: rgba(16, 185, 129, 0.42);
    --eb-emerald-text: #6ee7b7;

    /* Aliases mapped to the 4 core accents */
    --primary-color: var(--eb-cobalt);
    --primary-hover: var(--eb-cobalt-hover);
    --danger-color: var(--eb-brick);

    /* Dark Slate Surfaces & Text Neutrals */
    --dark-bg: #0b1120;
    --card-bg: #111827;
    --surface-muted: #1e293b;
    --surface-elevated: #1e293b;
    --border-subtle: rgba(148, 163, 184, 0.18);
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
  }

  * {
    box-sizing: border-box;
  }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    margin: 0;
    padding: 10px;
    background: var(--dark-bg);
    color: var(--text-main);
    line-height: 1.5;
    text-align: center;
  }

  .container {
    background: var(--card-bg);
    width: 100%;
    max-width: 1100px;
    margin: 10px auto 40px auto;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid var(--border-subtle);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.35);
  }

  h1, h2, h3, h4 {
    margin-top: 0;
    color: #ffffff;
  }

  .btn-group {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 15px 0;
    justify-content: center;
  }

  button, .btn-link {
    flex: 1 1 calc(50% - 10px);
    min-width: 140px;
    padding: 12px 18px;
    font-size: 14px;
    font-weight: bold;
    cursor: pointer;
    border: 1px solid transparent;
    border-radius: 8px;
    background: var(--primary-color);
    color: #ffffff;
    transition: all 0.2s ease;
    text-align: center;
    display: inline-block;
    text-decoration: none;
  }

  button:hover, .btn-link:hover {
    background: var(--primary-hover);
    transform: translateY(-1px);
  }

  @media (min-width: 768px) {
    body {
      padding: 30px;
    }

    .container {
      padding: 40px;
    }

    button, .btn-link {
      flex: 0 1 auto;
    }
  }

  button:disabled {
    background: #334155 !important;
    color: #94a3b8 !important;
    cursor: not-allowed;
    transform: none !important;
  }

  .top-nav {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    background: var(--card-bg);
    padding: 12px 15px;
    border-radius: 10px;
    border: 1px solid var(--border-subtle);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.28);
    margin: 10px auto 20px auto;
    width: 100%;
    max-width: 1100px;
    align-items: center;
    justify-content: center;
  }

  .top-nav a {
    text-decoration: none;
    color: #e2e8f0;
    font-size: 13px;
    font-weight: 600;
    padding: 8px 14px;
    border-radius: 6px;
    transition: all 0.2s ease-in-out;
    background: var(--surface-muted);
    border: 1px solid rgba(148, 163, 184, 0.12);
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .top-nav a:hover {
    background: var(--primary-color);
    color: #ffffff;
    border-color: var(--primary-color);
    transform: translateY(-2px);
  }

  .top-nav a.nav-home {
    background: var(--eb-cobalt-hover);
    color: #ffffff;
  }

  .top-nav a.nav-home:hover {
    background: var(--eb-cobalt);
  }

  .top-nav a.nav-logout {
    background: var(--eb-brick-soft);
    color: var(--eb-brick-tint);
    border-color: var(--eb-brick-border);
    margin-left: auto;
  }

  .top-nav a.nav-logout:hover {
    background: var(--eb-brick);
    color: #ffffff;
  }

  @media (min-width: 768px) {
    .top-nav {
      justify-content: flex-start;
      padding: 15px 25px;
      gap: 12px;
    }

    .top-nav a {
      font-size: 14px;
      padding: 10px 16px;
    }
  }

  .mode-subtitle {
    text-align: center;
    color: var(--text-muted);
    margin-bottom: 24px;
    font-size: 14px;
  }

  .grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 20px;
    margin: 25px 0 30px 0;
  }

  @media (min-width: 576px) {
    .grid {
      grid-template-columns: repeat(2, 1fr);
    }
  }

  @media (min-width: 992px) {
    .grid {
      grid-template-columns: repeat(4, 1fr);
    }
  }

  .card {
    --card-accent: var(--eb-cobalt);
    --card-badge-bg: var(--eb-cobalt-bg);
    --card-badge-border: var(--eb-cobalt-border);
    --card-badge-text: var(--eb-cobalt-text);
    background: linear-gradient(180deg, rgba(30, 41, 59, 0.65) 0%, rgba(15, 23, 42, 0.96) 100%);
    padding: 25px;
    border-radius: 12px;
    border: 1px solid var(--border-subtle);
    border-top-width: 4px;
    border-top-style: solid;
    border-top-color: var(--card-accent);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.25);
    text-align: left;
    transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s;
    text-decoration: none;
    color: var(--text-main);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }

  .card:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 28px rgba(0, 0, 0, 0.4);
    border-color: var(--card-badge-border);
    border-top-color: var(--card-accent);
  }

  /* Color Variants for Cards & Badges */
  .card-brick {
    --card-accent: var(--eb-brick);
    --card-badge-bg: var(--eb-brick-bg);
    --card-badge-border: var(--eb-brick-border);
    --card-badge-text: var(--eb-brick-text);
  }

  .card-cobalt {
    --card-accent: var(--eb-cobalt);
    --card-badge-bg: var(--eb-cobalt-bg);
    --card-badge-border: var(--eb-cobalt-border);
    --card-badge-text: var(--eb-cobalt-text);
  }

  .card-amber {
    --card-accent: var(--eb-amber);
    --card-badge-bg: var(--eb-amber-bg);
    --card-badge-border: var(--eb-amber-border);
    --card-badge-text: var(--eb-amber-text);
  }

  .card-emerald {
    --card-accent: var(--eb-emerald);
    --card-badge-bg: var(--eb-emerald-bg);
    --card-badge-border: var(--eb-emerald-border);
    --card-badge-text: var(--eb-emerald-text);
  }

  .card h3 {
    margin-bottom: 10px;
    color: #ffffff;
    font-size: 18px;
  }

  .card p {
    color: var(--text-muted);
    font-size: 13px;
    line-height: 1.5;
    margin-bottom: 20px;
  }

  .badge {
    display: inline-block;
    background: var(--card-badge-bg);
    color: var(--card-badge-text);
    border: 1px solid var(--card-badge-border);
    font-size: 11px;
    padding: 4px 8px;
    border-radius: 4px;
    font-weight: bold;
    align-self: flex-start;
  }

  .system-controls {
    margin-top: 35px;
    border-top: 1px solid var(--border-subtle);
    padding-top: 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    justify-content: center;
  }

  .btn-reset-all {
    background: #334155;
    color: #f8fafc;
    border: 1px solid rgba(148, 163, 184, 0.25);
    width: 100%;
    max-width: 300px;
  }

  .btn-reset-all:hover {
    background: #475569;
  }

  .debug-panel {
    background: var(--surface-muted);
    border: 1px solid var(--border-subtle);
    color: #e2e8f0;
    border-radius: 8px;
    padding: 15px;
    font-size: 12px;
    margin-top: 25px;
    text-align: left;
  }
</style>
</head>
<body>
""" + SHARED_NAV + """
""" + SESSION_TOP_BAR_HTML + """
<div class="container">
    <h1>EvalBricks TryOut Mode</h1>
    <p class="mode-subtitle">
        Active evaluation hub. Raw records: <strong>{{ raw_count|default(0) }}</strong> |
        Processed records: <strong>{{ processed_count|default(0) }}</strong>
    </p>

    <div class="grid">
        <a href="/soccer-grade" class="card card-brick">
            <div>
                <h3>1. Voice Logger</h3>
                <p>Voice-to-text logging assistant featuring automated player-by-player row splitting.</p>
            </div>
            <span class="badge">Voice Input</span>
        </a>

        <a href="/upload-manager" class="card card-cobalt">
            <div>
                <h3>2. Data Manager</h3>
                <p>Upload external metrics data or spreadsheets and manage session assets.</p>
            </div>
            <span class="badge">File Processing</span>
        </a>

        <a href="/create-lineup" class="card card-amber">
            <div>
                <h3>3. Create Line Up</h3>
                <p>Build and arrange tactical team lineups utilizing active roster data templates.</p>
            </div>
            <span class="badge">Tactics</span>
        </a>

        <a href="/analytics" class="card card-emerald">
            <div>
                <h3>4. Analytics</h3>
                <p>Review raw files, processed logs, and uploaded metrics dashboards side by side.</p>
            </div>
            <span class="badge">Insights</span>
        </a>
    </div>

    <div class="system-controls">
        <button type="button" class="btn-reset-all" onclick="clearFullSession()">Reset Environment Roster Cache</button>
    </div>

    <div class="debug-panel">
        <h4 style="margin:0;">Session Context:</h4>
        <ul style="margin: 5px 0 0 0; padding-left: 20px;">
            <li>Raw Rows Array: {{ raw_count|default(0) }}</li>
            <li>Exploded Rows Array: {{ processed_count|default(0) }}</li>
            <li>Uploaded Matrix Metrics: {{ uploaded_count|default(0) }}</li>
        </ul>
    </div>
</div>
<script>
function clearFullSession() {
    if (confirm("Are you sure you want to completely flush all loaded dataframes and generated files?")) {
        fetch('/system/reset-session', { method: 'POST' })
            .then(res => res.json())
            .then(() => {
                alert("Cache context cleared successfully.");
                window.location.reload();
            });
    }
}
</script>
</body>
</html>"""
PRACTICE_MODE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EvalBricks | Post Game Mode</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --dark-bg: #0b1120;
            --card-bg: #111827;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --primary-color: #2563eb;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: 'Inter', sans-serif;
            background: var(--dark-bg);
            color: var(--text-main);
            min-height: 100vh;
            padding: 16px;
        }
        .placeholder-box {
            max-width: 1100px;
            margin: 24px auto;
            min-height: 55vh;
            background: var(--card-bg);
            border: 1px dashed rgba(148, 163, 184, 0.3);
            border-radius: 14px;
            padding: 32px;
        }
    </style>
</head>
<body>
    {{ shared_nav | safe }}
""" + SESSION_TOP_BAR_HTML + """
    <div class="placeholder-box"></div>
</body>
</html>"""


POSTGAME_MODE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EvalBricks | Post Game Mode</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --eb-navy: #0b1120;
            --eb-surface: #111827;
            --eb-surface-alt: #172033;
            --eb-border: rgba(148, 163, 184, 0.22);
            --eb-blue: #2563eb;
            --eb-blue-hover: #1d4ed8;
            --eb-cyan: #38bdf8;
            --eb-emerald: #10b981;
            --eb-amber: #f59e0b;
            --eb-red: #ef4444;
            --eb-text: #f8fafc;
            --eb-muted: #94a3b8;
        }

        * {
            box-sizing: border-box;
        }

        html, body {
            max-width: 100%;
            overflow-x: hidden;
        }

        body {
            margin: 0;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--eb-navy);
            color: var(--eb-text);
            min-height: 100vh;
            padding: 12px;
        }

        .annotator-shell {
            max-width: 980px;
            width: 100%;
            margin: 16px auto 40px auto;
            background: var(--eb-surface);
            border: 1px solid var(--eb-border);
            border-radius: 14px;
            padding: 18px 20px;
            min-width: 0;
        }

        .top-actions-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 16px;
        }

        .back-link {
            color: var(--eb-muted);
            text-decoration: none;
            font-size: 13.5px;
            font-weight: 500;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            overflow-wrap: anywhere;
        }

        .back-link:hover {
            color: var(--eb-cyan);
        }

        .right-actions {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            align-items: center;
        }

        .btn {
            border: none;
            border-radius: 8px;
            padding: 9px 14px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
            text-decoration: none;
            transition: background-color 0.15s ease, opacity 0.15s ease;
            max-width: 100%;
            white-space: normal;
            overflow-wrap: anywhere;
        }

        .btn:disabled {
            opacity: 0.55;
            cursor: not-allowed;
        }

        .btn-cyan {
            background: rgba(56, 189, 248, 0.16);
            color: var(--eb-cyan);
            border: 1px solid rgba(56, 189, 248, 0.45);
        }

        .btn-cyan:hover:not(:disabled) {
            background: rgba(56, 189, 248, 0.26);
        }

        .btn-green {
            background: var(--eb-emerald);
            color: #06281e;
            font-weight: 700;
        }

        .btn-green:hover:not(:disabled) {
            opacity: 0.92;
        }

        .btn-blue {
            background: var(--eb-blue);
            color: #ffffff;
        }

        .btn-blue:hover:not(:disabled) {
            background: var(--eb-blue-hover);
        }

        .btn-blue.is-speaking {
            background: var(--eb-red);
            color: #ffffff;
        }

        .btn-red {
            background: rgba(239, 68, 68, 0.16);
            color: #fca5a5;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }

        .btn-red:hover:not(:disabled) {
            background: rgba(239, 68, 68, 0.28);
        }

        .session-heading {
            margin: 0 0 14px 0;
            font-size: clamp(19px, 3vw, 23px);
            font-weight: 700;
            color: var(--eb-text);
            overflow-wrap: anywhere;
            word-break: break-word;
        }

        .reattach-strip {
            display: none;
            margin-bottom: 12px;
            padding: 11px 14px;
            border-radius: 10px;
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.45);
            color: #fde68a;
            font-size: 13px;
            line-height: 1.45;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            overflow-wrap: anywhere;
            word-break: break-word;
        }

        .video-box {
            width: 100%;
            max-width: 100%;
            background: #020617;
            border: 1px solid var(--eb-border);
            border-radius: 10px;
            overflow: hidden;
        }

        #pg-video-player {
            width: 100%;
            max-width: 100%;
            height: 420px;
            max-height: 62vh;
            display: block;
            background: #020617;
        }

        .controls-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 10px;
            margin-top: 14px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--eb-border);
        }

        .speed-group {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 13px;
            color: var(--eb-text);
        }

        #pg-speed-select {
            padding: 7px 10px;
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 8px;
            background: var(--eb-navy);
            color: var(--eb-text);
            font-size: 13px;
        }

        #pg-speed-select:focus {
            outline: none;
            border-color: var(--eb-cyan);
        }

        .current-time-readout {
            font-size: 13px;
            color: var(--eb-muted);
            font-variant-numeric: tabular-nums;
            overflow-wrap: anywhere;
        }

        .current-time-readout strong {
            color: var(--eb-cyan);
        }

        .status-msg {
            margin-top: 10px;
            padding: 9px 12px;
            border-radius: 8px;
            background: var(--eb-surface-alt);
            border: 1px solid rgba(148, 163, 184, 0.16);
            font-size: 12.5px;
            color: var(--eb-muted);
            line-height: 1.45;
            overflow-wrap: anywhere;
            word-break: break-word;
        }

        .annotations-section {
            margin-top: 18px;
        }

        .annotations-title {
            margin: 0 0 12px 0;
            font-size: 17px;
            font-weight: 700;
            color: var(--eb-text);
            overflow-wrap: anywhere;
        }

        #pg-annotations-list {
            max-height: 520px;
            overflow-y: auto;
        }

        .annotation-row {
            background: var(--eb-surface-alt);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-left: 3px solid var(--eb-cyan);
            border-radius: 8px;
            padding: 10px 12px;
            margin-bottom: 10px;
            font-size: 13px;
            line-height: 1.5;
            color: var(--eb-text);
            overflow-wrap: anywhere;
            word-break: break-word;
        }

        .annotation-range {
            font-weight: 700;
            color: var(--eb-cyan);
            cursor: pointer;
            margin-right: 8px;
            overflow-wrap: anywhere;
        }

        .annotation-range:hover {
            text-decoration: underline;
        }

        .annotation-body {
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            word-break: break-word;
        }

        .empty-annotations {
            color: var(--eb-muted);
            font-style: italic;
            font-size: 13.5px;
            margin: 0;
            overflow-wrap: anywhere;
        }

        @media (min-width: 900px) {
            body {
                padding: 16px;
            }
            .annotator-shell {
                margin: 20px auto 40px auto;
                padding: 22px 26px;
            }
        }

        @media (max-width: 640px) {
            body {
                padding: 10px;
            }
            .annotator-shell {
                padding: 16px;
                margin: 10px auto 28px auto;
            }
            .right-actions,
            .right-actions .btn,
            .controls-bar .btn {
                width: 100%;
            }
            #pg-video-player {
                height: 240px;
            }
            #pg-annotations-list {
                max-height: 360px;
            }
        }
    </style>
</head>
<body>

""" + SESSION_TOP_BAR_HTML + """
    <div
        class="annotator-shell"
        id="postgame-workspace"
        data-video-filename="{{ video_filename or 'Load Same Local Video' }}"
        data-session-name="{{ session_name or '' }}"
    >

        <h1 class="session-heading">Session: <span id="pg-session-video-name">{{ session_name or (video_filename if video_filename and video_filename != 'Load Same Local Video' else 'New Post Game Session') }}</span></h1>

        <div id="pg-reattach-strip" class="pg-reattach-strip" style="display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 16px;margin:10px 0 14px;border-radius:10px;border:1px solid rgba(245,158,11,0.35);background:rgba(120,53,15,0.22);flex-wrap:wrap;">
            <span id="pg-reattach-prompt" style="font-size:0.98rem;color:#fde68a;">
                {% if video_filename and video_filename != 'Load Same Local Video' %}
                    Select local video <strong id="pg-reattach-name">{{ video_filename }}</strong> to play locally:
                {% else %}
                    Select local video <strong id="pg-reattach-name">file</strong> to play locally:
                {% endif %}
            </span>
            <label for="pg-local-video-input" class="btn btn-primary" style="cursor:pointer;background:#2563eb;color:#ffffff;padding:8px 16px;border-radius:8px;font-weight:600;border:none;">
                Choose Video File
            </label>
            <input
                type="file"
                id="pg-local-video-input"
                accept="video/*,.mp4,.mov,.m4v,.webm,.avi,.mkv"
                style="display:none;"
            />
        </div>

        <div class="video-box">
            <video id="pg-video-player" controls playsinline webkit-playsinline></video>
        </div>

        <div class="controls-bar">
            <button
                type="button"
                id="pg-hold-speak-btn"
                class="btn btn-blue"
                onmousedown="startHoldSpeak()"
                onmouseup="stopHoldSpeak()"
                onmouseleave="if (isHoldingSpeak) stopHoldSpeak()"
                ontouchstart="event.preventDefault(); startHoldSpeak()"
                ontouchend="event.preventDefault(); stopHoldSpeak()"
                ontouchcancel="stopHoldSpeak()"
            >
                Hold to Speak Annotation
            </button>

            <button type="button" id="pg-clear-btn" class="btn btn-red" onclick="clearAllPostGameAnnotations()">
                Clear All Annotations
            </button>

            <label class="speed-group" for="pg-speed-select">
                <span>Speed:</span>
                <select id="pg-speed-select" onchange="changePlaybackSpeed(this.value)">
                    <option value="0.5">0.5x</option>
                    <option value="0.75">0.75x</option>
                    <option value="1" selected>1.0x</option>
                    <option value="1.25">1.25x</option>
                    <option value="1.5">1.5x</option>
                    <option value="2">2.0x</option>
                </select>
            </label>

            <span class="current-time-readout">
                Current Time: <strong id="pg-current-time-text">0.00s</strong>
            </span>
        </div>

        <div id="pg-status-line" class="status-msg">
            Hold "Hold to Speak Annotation" while speaking into your microphone; timestamps automatically include 2.0s padding before and after.
        </div>

        <div class="annotations-section">
            <h2 class="annotations-title">Converted Text Annotations</h2>
            <div id="pg-annotations-list">
                {% for note in annotations or [] %}
                <div class="annotation-row">
                    <span class="annotation-range" data-seek-sec="{{ note.start_time }}" onclick="seekToAnnotation(this.dataset.seekSec)">[{{ note.start_time }}s - {{ note.end_time }}s]</span>
                    <span class="annotation-body">{{ note.text }}</span>
                </div>
                {% else %}
                <p class="empty-annotations">No annotations yet.</p>
                {% endfor %}
            </div>
        </div>
    </div>

<script>
        const PG_BLOB_STORE = window.__EB_PG_BLOB_STORE__ || (window.__EB_PG_BLOB_STORE__ = new Map());
        const AUDIO_PAD_SEC = 2.0;

        const urlParams = new URLSearchParams(window.location.search);
        const isInitialNewSession = urlParams.get("new") === "1" || urlParams.get("new") === "true";

        let activeBlobUrl = null;
        let currentAnnotations = isInitialNewSession ? [] : ({{ annotations | tojson if annotations else '[]' }});
        window.postgameAnnotations = Array.isArray(currentAnnotations) ? currentAnnotations.slice() : [];
        window.postgameVideoFilename = isInitialNewSession ? "" : (window.postgameVideoFilename || "");
        window.postgameActiveSessionId = isInitialNewSession ? "" : (window.postgameActiveSessionId || "");
        window.postgameActiveSessionName = isInitialNewSession ? "" : (window.postgameActiveSessionName || "");
        window.postgameIsNewSession = isInitialNewSession;

        let isHoldingSpeak = false;
        let speakStartSec = 0.0;
        let speakEndSec = 0.0;
        let speechRecognizer = null;
        let finalSpokenText = "";
        let interimSpokenText = "";
        let stopSpeakTimer = null;

        function cleanSessionDisplayText(rawText) {
            return String(rawText || "")
                .replace(/^(?:Session:\s*)+/i, "")
                .trim();
        }

        function setHeadingSessionLabel(text) {
            const cleaned = cleanSessionDisplayText(text) || "New Post Game Session";
            const headingName = document.getElementById("pg-session-video-name");
            if (headingName) {
                headingName.textContent = cleaned;
            }
            const headingEl = document.getElementById("postgameSessionName");
            if (headingEl && headingEl !== headingName) {
                headingEl.textContent = cleaned;
            }
        }

        function updateReattachBannerText(filename) {
            const clean = String(filename || "").trim();
            const hasRealFile = Boolean(clean && clean !== "Load Same Local Video");
            const reattachName = document.getElementById("pg-reattach-name");
            if (reattachName) {
                reattachName.textContent = hasRealFile ? clean : "file";
            }
        }

        function resolvePostgameVideoFilename() {
            const fileInput =
                document.getElementById("pg-local-video-input") ||
                document.getElementById("postgameVideoInput") ||
                document.querySelector('input[type="file"][accept*="video"]') ||
                document.querySelector('input[type="file"]');

            const pickedFile = fileInput && fileInput.files ? fileInput.files[0] : undefined;
            if (pickedFile && typeof pickedFile.name === "string" && pickedFile.name.trim()) {
                const pickedName = pickedFile.name.split(/[\\/]/).pop().trim();
                window.postgameVideoFilename = pickedName;
                try { sessionStorage.setItem("eb_pg_video_filename", pickedName); } catch (_) {}
                return pickedName;
            }

            if (window.postgameIsNewSession) {
                return (window.postgameVideoFilename || "").trim();
            }

            const root = document.getElementById("postgame-workspace");
            const datasetVideo = root ? (root.dataset.videoFilename || "").trim() : "";
            const storedVideo = (sessionStorage.getItem("eb_pg_video_filename") || "").trim();
            const headingEl = document.getElementById("pg-session-video-name") || document.getElementById("postgameSessionName");
            const headingText = cleanSessionDisplayText(headingEl ? headingEl.textContent : "");

            const rawName = (
                (datasetVideo && datasetVideo !== "Load Same Local Video" ? datasetVideo : "") ||
                (window.postgameVideoFilename && window.postgameVideoFilename !== "Load Same Local Video" ? window.postgameVideoFilename : "") ||
                (storedVideo && storedVideo !== "Load Same Local Video" ? storedVideo : "") ||
                (headingText && headingText !== "Load Same Local Video" && headingText !== "New Post Game Session" ? headingText : "") ||
                ""
            ).split(/[\\/]/).pop().trim();

            if (rawName) {
                window.postgameVideoFilename = rawName;
                try { sessionStorage.setItem("eb_pg_video_filename", rawName); } catch (_) {}
            }
            return rawName;
        }

        function getVideoFilename() {
            const resolved = resolvePostgameVideoFilename();
            return resolved || "Load Same Local Video";
        }

        function getSessionName() {
            if (window.postgameIsNewSession) {
                return (window.postgameActiveSessionName || "").trim();
            }
            const root = document.getElementById("postgame-workspace");
            const fromRoot = root ? (root.dataset.sessionName || "").trim() : "";
            return fromRoot || (window.postgameActiveSessionName || "").trim();
        }

        function setVideoFilename(name) {
            const trimmed = String(name || "").trim();
            if (trimmed && trimmed !== "Load Same Local Video") {
                window.postgameVideoFilename = trimmed;
            } else if (!trimmed) {
                window.postgameVideoFilename = "";
            }
            const cleanName = trimmed || "Load Same Local Video";
            const root = document.getElementById("postgame-workspace");
            if (root) root.dataset.videoFilename = cleanName;
            setHeadingSessionLabel(cleanName === "Load Same Local Video" ? "New Post Game Session" : cleanName);
            updateReattachBannerText(cleanName);
        }

        function hydratePostgameSessionState(sessionData = {}) {
            if (!sessionData || typeof sessionData !== "object") return;

            const loadedId = sessionData.id || sessionData.session_id || "";
            if (loadedId) {
                window.postgameActiveSessionId = String(loadedId).trim();
                window.postgameIsNewSession = false;
            }

            const loadedName = (sessionData.session_name || "").toString().trim();
            if (loadedName) {
                window.postgameActiveSessionName = loadedName;
                const root = document.getElementById("postgame-workspace");
                if (root) root.dataset.sessionName = loadedName;
                setHeadingSessionLabel(loadedName);
            }

            let loadedVideo = (sessionData.video_filename || "").toString().trim();
            if (!loadedVideo && loadedName.startsWith("PostGame_")) {
                loadedVideo = loadedName.slice("PostGame_".length).trim();
            }
            if (loadedVideo && loadedVideo !== "Load Same Local Video") {
                setVideoFilename(loadedVideo);
            }

            if (Array.isArray(sessionData.annotations)) {
                renderAnnotationsList(sessionData.annotations);
            }
        }

        function setStatusMessage(msg) {
            const el = document.getElementById("pg-status-line");
            if (el) el.textContent = msg;
        }

        function getPlayerTime() {
            const video = document.getElementById("pg-video-player");
            if (!video || Number.isNaN(video.currentTime)) return 0.0;
            return Math.max(0, Number(video.currentTime) || 0);
        }

        function updateCurrentTimeDisplay() {
            const readout = document.getElementById("pg-current-time-text");
            if (readout) readout.textContent = `${getPlayerTime().toFixed(2)}s`;
        }

        function changePlaybackSpeed(val) {
            const video = document.getElementById("pg-video-player");
            if (video) video.playbackRate = parseFloat(val) || 1.0;
        }

        function seekToAnnotation(sec) {
            const video = document.getElementById("pg-video-player");
            if (!video || !video.src) {
                setStatusMessage("Choose the local video file first to play and jump to timestamps.");
                return;
            }
            video.currentTime = Number(sec) || 0;
            video.play().catch(() => {});
        }

        function attachLocalVideoFile(file) {
            const video = document.getElementById("pg-video-player");
            const speedSelect = document.getElementById("pg-speed-select");
            if (!file || !video) return;

            if (activeBlobUrl) {
                try {
                    URL.revokeObjectURL(activeBlobUrl);
                } catch (_) {}
                activeBlobUrl = null;
            }

            const rawFileName = typeof file.name === "string" && file.name.trim()
                ? file.name.split(/[\\/]/).pop().trim()
                : resolvePostgameVideoFilename();

            const url = URL.createObjectURL(file);
            activeBlobUrl = url;
            if (rawFileName) {
                PG_BLOB_STORE.set(rawFileName, file);
                setVideoFilename(rawFileName);
                try { sessionStorage.setItem("eb_pg_video_filename", rawFileName); } catch (_) {}
            }

            video.src = url;
            video.load();
            if (speedSelect) {
                video.playbackRate = parseFloat(speedSelect.value) || 1.0;
            }

            const reattachStrip = document.getElementById("pg-reattach-strip");
            if (reattachStrip) reattachStrip.style.display = "none";

            setStatusMessage(`Loaded local video "${rawFileName || "local video"}" in browser (0 MB uploaded).`);
        }

        function renderAnnotationsList(list) {
            currentAnnotations = Array.isArray(list) ? list.slice() : [];
            currentAnnotations.sort((a, b) => (parseFloat(a.start_time) || 0) - (parseFloat(b.start_time) || 0));
            window.postgameAnnotations = currentAnnotations.slice();

            const container = document.getElementById("pg-annotations-list");
            if (!container) return;
            container.replaceChildren();

            if (currentAnnotations.length === 0) {
                const empty = document.createElement("p");
                empty.className = "empty-annotations";
                empty.textContent = "No annotations yet.";
                container.appendChild(empty);
                return;
            }

            currentAnnotations.forEach((item) => {
                const row = document.createElement("div");
                row.className = "annotation-row";

                const range = document.createElement("span");
                range.className = "annotation-range";
                range.textContent = `[${item.start_time}s - ${item.end_time}s]`;
                range.addEventListener("click", () => seekToAnnotation(parseFloat(item.start_time || "0")));

                const body = document.createElement("span");
                body.className = "annotation-body";
                body.textContent = String(item.text || "");

                row.appendChild(range);
                row.appendChild(body);
                container.appendChild(row);
            });
        }

        function startHoldSpeak() {
            if (stopSpeakTimer) {
                clearTimeout(stopSpeakTimer);
                stopSpeakTimer = null;
            }
            if (isHoldingSpeak) return;
            isHoldingSpeak = true;
            speakStartSec = getPlayerTime();
            speakEndSec = speakStartSec;
            finalSpokenText = "";
            interimSpokenText = "";

            const btn = document.getElementById("pg-hold-speak-btn");
            if (btn) {
                btn.classList.add("is-speaking");
                btn.textContent = "Release to Save Annotation";
            }

            const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
            if (!SpeechRec) {
                setStatusMessage("Microphone speech recognition is not supported in this browser.");
                return;
            }

            try {
                if (speechRecognizer) {
                    try { speechRecognizer.abort(); } catch (_) {}
                    speechRecognizer = null;
                }

                const rec = new SpeechRec();
                speechRecognizer = rec;
                rec.continuous = true;
                rec.interimResults = true;
                rec.maxAlternatives = 1;
                rec.lang = navigator.language || "en-US";

                rec.onresult = function (event) {
                    let interim = "";
                    let finalChunk = "";
                    for (let i = event.resultIndex; i < event.results.length; i++) {
                        const txt = event.results[i][0]?.transcript || "";
                        if (event.results[i].isFinal) {
                            finalChunk += txt + " ";
                        } else {
                            interim += txt + " ";
                        }
                    }
                    if (finalChunk.trim()) {
                        finalSpokenText = `${finalSpokenText} ${finalChunk.trim()}`.trim();
                    }
                    interimSpokenText = interim.trim();
                    speakEndSec = Math.max(speakStartSec, getPlayerTime());

                    const liveText = `${finalSpokenText} ${interimSpokenText}`.trim();
                    if (liveText) {
                        setStatusMessage(`Listening on local microphone: "${liveText}"`);
                    }
                };

                rec.onerror = function (event) {
                    const errCode = event && event.error ? event.error : "unknown";
                    if (errCode === "not-allowed" || errCode === "service-not-allowed") {
                        setStatusMessage("Microphone permission denied. Allow microphone access in your browser.");
                    } else if (errCode === "audio-capture") {
                        setStatusMessage("No active local microphone detected.");
                    } else if (errCode !== "no-speech" && errCode !== "aborted") {
                        setStatusMessage(`Microphone speech error: ${errCode}`);
                    }
                };

                rec.start();
                setStatusMessage(`Listening on local microphone from ${speakStartSec.toFixed(1)}s (±2.0s pad)...`);
            } catch (err) {
                setStatusMessage(`Could not start microphone: ${err && err.message ? err.message : String(err)}`);
            }
        }

        function stopHoldSpeak() {
            if (!isHoldingSpeak) return;
            isHoldingSpeak = false;

            const btn = document.getElementById("pg-hold-speak-btn");
            if (btn) {
                btn.classList.remove("is-speaking");
                btn.textContent = "Hold to Speak Annotation";
            }

            const capturedStart = speakStartSec;
            const capturedEnd = Math.max(capturedStart, getPlayerTime());
            const recToStop = speechRecognizer;
            speechRecognizer = null;

            stopSpeakTimer = setTimeout(async () => {
                stopSpeakTimer = null;
                if (recToStop) {
                    try {
                        recToStop.stop();
                    } catch (_) {}
                }

                await new Promise((r) => setTimeout(r, 150));

                const spokenText = `${finalSpokenText} ${interimSpokenText}`.trim();
                finalSpokenText = "";
                interimSpokenText = "";

                if (!spokenText) {
                    setStatusMessage("No microphone speech captured.");
                    return;
                }

                const video = document.getElementById("pg-video-player");
                const duration = (video && Number.isFinite(video.duration) && video.duration > 0)
                    ? video.duration
                    : null;

                const paddedStart = Math.max(0, capturedStart - AUDIO_PAD_SEC).toFixed(1);
                let paddedEndNum = Math.max(parseFloat(paddedStart), capturedEnd + AUDIO_PAD_SEC);
                if (duration !== null) {
                    paddedEndNum = Math.min(duration, paddedEndNum);
                }
                const paddedEnd = paddedEndNum.toFixed(1);

                const videoFilename = resolvePostgameVideoFilename() || "Load Same Local Video";
                const sessionName = getSessionName();
                const params = new URLSearchParams();
                params.set("video_filename", videoFilename);
                if (sessionName) {
                    params.set("session_name", sessionName);
                }
                params.set("start_time", paddedStart);
                params.set("end_time", paddedEnd);
                params.set("text", spokenText);

                try {
                    const res = await fetch("/save_transcript", {
                        method: "POST",
                        headers: { "Content-Type": "application/x-www-form-urlencoded" },
                        credentials: "same-origin",
                        body: params.toString(),
                    });
                    const rawText = await res.text();
                    let data = null;
                    try {
                        data = JSON.parse(rawText);
                    } catch (_) {
                        setStatusMessage(`Error saving annotation: HTTP ${res.status} non-JSON response (${rawText.slice(0, 80)})`);
                        return;
                    }

                    if (res.ok && data && data.success) {
                        if (Array.isArray(data.annotations)) {
                            renderAnnotationsList(data.annotations);
                        } else {
                            currentAnnotations.push({
                                start_time: data.start_time || paddedStart,
                                end_time: data.end_time || paddedEnd,
                                text: data.text || spokenText,
                            });
                            renderAnnotationsList(currentAnnotations);
                        }
                        setStatusMessage(`Saved [${paddedStart}s - ${paddedEnd}s] (±2.0s pad): ${spokenText}`);
                    } else {
                        setStatusMessage((data && data.error) || `Failed to save annotation (HTTP ${res.status}).`);
                    }
                } catch (err) {
                    setStatusMessage(`Error saving annotation: ${err && err.message ? err.message : String(err)}`);
                }
            }, 350);
        }

        async function clearAllPostGameAnnotations() {
            const videoFilename = resolvePostgameVideoFilename() || "Load Same Local Video";
            const sessionName = getSessionName();
            const params = new URLSearchParams();
            params.set("video_filename", videoFilename);
            if (sessionName) {
                params.set("session_name", sessionName);
            }

            try {
                const res = await fetch("/clear_annotations", {
                    method: "POST",
                    headers: { "Content-Type": "application/x-www-form-urlencoded" },
                    credentials: "same-origin",
                    body: params.toString(),
                });
                const rawText = await res.text();
                let data = null;
                try {
                    data = JSON.parse(rawText);
                } catch (_) {
                    setStatusMessage(`Error clearing annotations: HTTP ${res.status} non-JSON response (${rawText.slice(0, 80)})`);
                    return;
                }

                if (res.ok && data && data.success) {
                    renderAnnotationsList([]);
                    setStatusMessage("Cleared all annotations.");
                } else {
                    setStatusMessage((data && data.error) || `Could not clear annotations (HTTP ${res.status}).`);
                }
            } catch (err) {
                setStatusMessage(`Error clearing annotations: ${err && err.message ? err.message : String(err)}`);
            }
        }

        function resetPostGameBlankSessionState() {
            window.postgameActiveSessionId = "";
            window.postgameActiveSessionName = "";
            window.postgameVideoFilename = "";
            window.postgameIsNewSession = true;
            window.postgameAnnotations = [];
            currentAnnotations = [];

            if (activeBlobUrl) {
                try {
                    URL.revokeObjectURL(activeBlobUrl);
                } catch (_) {}
                activeBlobUrl = null;
            }

            try {
                sessionStorage.removeItem("eb_pg_video_filename");
                sessionStorage.removeItem("eb_pg_active_session_id");
                sessionStorage.removeItem("eb_pg_active_session_name");
            } catch (_) {}

            const root = document.getElementById("postgame-workspace");
            if (root) {
                root.dataset.sessionId = "";
                root.dataset.sessionName = "";
                root.dataset.videoFilename = "";
                root.dataset.newSession = "1";
            }

            setHeadingSessionLabel("New Post Game Session");
            updateReattachBannerText("");

            const fileInput =
                document.getElementById("pg-local-video-input") ||
                document.getElementById("postgameVideoInput") ||
                document.querySelector('input[type="file"][accept*="video"]') ||
                document.querySelector('input[type="file"]');
            if (fileInput) {
                fileInput.value = "";
            }

            const videoEl =
                document.getElementById("pg-video-player") ||
                document.querySelector("video");
            if (videoEl) {
                videoEl.pause();
                videoEl.removeAttribute("src");
                videoEl.load();
            }

            const reattachStrip = document.getElementById("pg-reattach-strip");
            if (reattachStrip) {
                reattachStrip.style.display = "flex";
            }

            renderAnnotationsList([]);
            updateCurrentTimeDisplay();
        }

        function createNewPostGameSession() {
            resetPostGameBlankSessionState();
            const url = new URL(window.location.href);
            url.searchParams.set("new", "1");
            window.history.replaceState({}, "", url.toString());

            const picker =
                document.getElementById("pg-local-video-input") ||
                document.getElementById("postgameVideoInput") ||
                document.querySelector('input[type="file"][accept*="video"]') ||
                document.querySelector('input[type="file"]');
            if (picker) {
                picker.value = "";
                picker.click();
            }
        }

        async function savePostgameSessionToDb(extraPayload = {}, { alertOnError = true } = {}) {
            try {
                const videoFilename = resolvePostgameVideoFilename();
                const sortedAnnotations = (
                    Array.isArray(extraPayload.annotations)
                        ? extraPayload.annotations.slice()
                        : (Array.isArray(window.postgameAnnotations) ? window.postgameAnnotations.slice() : currentAnnotations.slice())
                ).sort((a, b) => (parseFloat(a.start_time) || 0) - (parseFloat(b.start_time) || 0));

                const recordCount = sortedAnnotations.length;
                const isNew = Boolean(window.postgameIsNewSession && !window.postgameActiveSessionId);
                const sessionId = isNew
                    ? ""
                    : (
                        extraPayload.session_id ||
                        window.postgameActiveSessionId ||
                        ""
                    ).toString().trim();

                const sessionName = (
                    extraPayload.session_name ||
                    getSessionName() ||
                    (videoFilename ? `PostGame_${videoFilename}` : "")
                ).toString().trim();

                const payload = Object.assign(
                    {
                        mode: "Post Game Mode",
                        mode_slug: "postgame",
                        is_new_session: isNew,
                        session_id: sessionId || undefined,
                        session_name: sessionName || undefined,
                        video_filename: videoFilename,
                        annotations: sortedAnnotations,
                        record_count: recordCount,
                        notations_count: recordCount,
                    },
                    extraPayload
                );

                const res = await fetch("/postgame-mode/save-session-db", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    credentials: "same-origin",
                    body: JSON.stringify(payload),
                });

                const rawText = await res.text();
                let data = {};
                try {
                    data = JSON.parse(rawText);
                } catch (_) {
                    throw new Error(`HTTP ${res.status} non-JSON response`);
                }

                if (!res.ok || data.error || data.success === false) {
                    throw new Error(data.error || `HTTP ${res.status}`);
                }

                hydratePostgameSessionState({
                    id: data.session_id || sessionId,
                    session_name: data.session_name || sessionName,
                    video_filename: data.video_filename || videoFilename,
                    annotations: Array.isArray(data.annotations) ? data.annotations : sortedAnnotations,
                });

                return data;
            } catch (err) {
                const msg = (err && err.message) ? err.message : String(err);
                if (alertOnError) {
                    alert("Error saving session: " + msg);
                }
                throw err;
            }
        }

        async function saveAndExportPostGameJson() {
            const videoFilename = resolvePostgameVideoFilename();
            const sessionName = getSessionName() || (videoFilename ? `PostGame_${videoFilename}` : "");
            const sortedAnnotations = (Array.isArray(currentAnnotations) ? currentAnnotations.slice() : [])
                .sort((a, b) => (parseFloat(a.start_time) || 0) - (parseFloat(b.start_time) || 0));
            const recordCount = sortedAnnotations.length;

            const blob = new Blob(
                [JSON.stringify({
                    video_filename: videoFilename,
                    session_name: sessionName,
                    record_count: recordCount,
                    notations_count: recordCount,
                    annotations: sortedAnnotations,
                }, null, 2)],
                { type: "application/json" }
            );
            const downloadUrl = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = downloadUrl;
            link.download = `${videoFilename || "session"}_transcript.json`;
            document.body.appendChild(link);
            link.click();
            link.remove();
            URL.revokeObjectURL(downloadUrl);

            try {
                const data = await savePostgameSessionToDb({
                    video_filename: videoFilename,
                    session_name: sessionName,
                    annotations: sortedAnnotations,
                    record_count: recordCount,
                    notations_count: recordCount,
                });
                const savedCount = (data && typeof data.record_count === "number")
                    ? data.record_count
                    : ((data && typeof data.notations_count === "number") ? data.notations_count : recordCount);
                setStatusMessage(`Exported JSON and saved ${savedCount} annotation record(s) to DB.`);
            } catch (_) {
                setStatusMessage("Exported JSON file.");
            }
        }

        (function initAnnotatorSession() {
            const video = document.getElementById("pg-video-player");
            const fileInput = document.getElementById("pg-local-video-input");
            const reattachStrip = document.getElementById("pg-reattach-strip");

            if (isInitialNewSession) {
                resetPostGameBlankSessionState();
                urlParams.delete("new");
                const cleanQuery = urlParams.toString();
                const cleanUrl = window.location.pathname + (cleanQuery ? "?" + cleanQuery : "");
                window.history.replaceState({}, "", cleanUrl);
            }

            const filename = getVideoFilename();
            setHeadingSessionLabel(getSessionName() || (filename && filename !== "Load Same Local Video" ? filename : "New Post Game Session"));
            updateReattachBannerText(filename);

            if (video) {
                video.addEventListener("timeupdate", updateCurrentTimeDisplay);
                video.addEventListener("loadedmetadata", updateCurrentTimeDisplay);
                video.addEventListener("error", function () {
                    const code = video.error ? video.error.code : 0;
                    const msgs = {
                        1: "Video loading was aborted.",
                        2: "A stream read issue occurred while reading the video.",
                        3: "Unable to decode this video stream (codec or file issue).",
                        4: "This video container or codec is not supported by your browser player.",
                    };
                    setStatusMessage(`${msgs[code] || "Video playback error."} (Code ${code || "unknown"})`);
                });
            }

            if (fileInput) {
                fileInput.addEventListener("change", function () {
                    if (fileInput.files && fileInput.files.length) {
                        const selectedFile = fileInput.files[0];
                        if (selectedFile && typeof selectedFile.name === "string" && selectedFile.name.trim()) {
                            setVideoFilename(selectedFile.name.trim());
                        }
                        attachLocalVideoFile(selectedFile);
                    }
                });
            }

            const cached = filename && filename !== "Load Same Local Video" ? PG_BLOB_STORE.get(filename) : null;
            if (cached) {
                attachLocalVideoFile(cached);
            } else if (reattachStrip) {
                reattachStrip.style.display = "flex";
            }

            renderAnnotationsList(currentAnnotations);
            updateCurrentTimeDisplay();
        })();

        function clearFullSession() {
            if (confirm("Are you sure you want to completely flush all loaded dataframes and generated files?")) {
                fetch('/system/reset-session', { method: 'POST' })
                    .then(res => res.json())
                    .then(() => {
                        alert("Cache context cleared successfully.");
                        window.location.reload();
                    });
            }
        }
</script>
</body>
</html>
"""



SOCCER_INTERFACE_HTML = """<!DOCTYPE html> 
<html lang="en"> 
<head> 
<meta charset="UTF-8"> 
<meta name="viewport" content="width=device-width, initial-scale=1.0"> 
<title>Audio Voice Logger</title> 
""" + SHARED_CSS + """ 
<style>
  :root {
    --primary-color: #2563eb;
    --primary-hover: #1d4ed8;
    --success-color: #16a34a;
    --danger-color: #dc2626;
    --info-color: #0284c7;
    --purple-color: #7c3aed;

    /* EvalBricks 4-Color Palette */
    --eb-brick: #ea580c;
    --eb-brick-hover: #c2410c;
    --eb-cobalt: #2563eb;
    --eb-cobalt-hover: #1d4ed8;
    --eb-amber: #f59e0b;
    --eb-amber-hover: #d97706;
    --eb-emerald: #10b981;
    --eb-emerald-hover: #059669;

    --dark-bg: #0b1120;
    --card-bg: #111827;
    --surface-elevated: #1e293b;
    --border-subtle: rgba(148, 163, 184, 0.18);
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
  }

  h1, h2, h3, h4 {
    margin-top: 0;
    color: #ffffff;
  }

  /* Primary Action Buttons (EvalBricks 4-Color Scheme) */
  .btn-record {
    background: var(--eb-brick);
    color: #ffffff;
  }

  .btn-record:hover:not(:disabled) {
    background: var(--eb-brick-hover);
  }

  .btn-stop {
    background: var(--eb-emerald);
    color: #ffffff;
  }

  .btn-stop:hover:not(:disabled) {
    background: var(--eb-emerald-hover);
  }

  .btn-process {
    background: var(--eb-amber);
    color: #0f172a;
  }

  .btn-process:hover:not(:disabled) {
    background: var(--eb-amber-hover);
    color: #ffffff;
  }

  .btn-save {
    background: var(--eb-cobalt);
    color: #ffffff;
  }

  .btn-save:hover:not(:disabled) {
    background: var(--eb-cobalt-hover);
  }

  .btn-save-processed {
    background: var(--purple-color);
    color: #ffffff;
  }

  #status {
    margin: 20px 0;
    font-weight: bold;
    color: var(--text-muted);
    text-align: center;
  }

  .flex-container {
    display: grid;
    grid-template-columns: 1fr;
    gap: 20px;
    margin-top: 20px;
  }

  @media (min-width: 768px) {
    .flex-container {
      grid-template-columns: 1fr 1fr;
    }
  }

  .history-container {
    width: 100%;
    text-align: left;
  }

  .history-list {
    background: var(--card-bg);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 0;
    list-style: none;
    max-height: 300px;
    overflow-y: auto;
    color: var(--text-main);
  }

  .history-item {
    padding: 12px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 13px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: var(--text-main);
  }

  .history-item:last-child {
    border-bottom: none;
  }

  .timestamp {
    color: var(--text-muted);
    font-weight: bold;
    margin-right: 5px;
    font-size: 11px;
    flex-shrink: 0;
  }

  .transcript-text {
    flex-grow: 1;
    margin: 0 10px;
    color: #f1f5f9;
  }

  .score-badge {
    background: rgba(16, 185, 129, 0.16);
    color: #6ee7b7;
    border: 1px solid rgba(52, 211, 153, 0.4);
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: bold;
    flex-shrink: 0;
  }
</style>
</head> 
<body> 
""" + SHARED_NAV + """
""" + SESSION_TOP_BAR_HTML + """
<div class="container">
    <h1 style="text-align:center; color:#ffffff;">Voice Recorder Logger</h1>
    <p style="text-align:center; color:var(--text-muted, #94a3b8);">Click "Start Recording" to open your mic, and "Stop & Process" to transcribe.</p>
    <div class="btn-group">
        <button id="start-btn" class="btn-record">Start Recording</button>
        <button id="stop-btn" class="btn-stop" disabled>Stop & Process</button>
    </div>
    <div class="btn-group" style="border-top: 1px solid var(--border-subtle, rgba(148, 163, 184, 0.18)); padding-top: 20px;">
        <button id="process-btn" class="btn-process" {% if not has_raw %}disabled{% endif %}>Split & Process Rows</button>
        <button id="export-btn" class="btn-save" {% if not has_raw %}disabled{% endif %}>Export Raw CSV</button>
        <!-- Testing Modes -->
        <!--<button id="export-processed-btn" class="btn-save-processed" {% if not has_processed %}disabled{% endif %}>Export Processed CSV</button> -->
    </div>
    <div id="status">Status: Idle</div>
    <div class="flex-container">
        <div class="history-container">
            <h3 style="color: #fdba74;">Raw Transcripts:</h3>
            <ul id="history-list" class="history-list" style="border-left: 3px solid var(--eb-brick, #ea580c);">
                {% if has_raw %}
                    {% for row in raw_records %}
                        <li class="history-item"><span class="timestamp">[{{ row.Timestamp }}]</span> <span class="transcript-text">{{ row.Transcript }}</span></li>
                    {% endfor %}
                {% else %}
                    <li class="history-item" id="empty-state" style="color: var(--text-muted, #94a3b8); text-align:center; display:block;">No raw records yet.</li>
                {% endif %}
            </ul>
        </div>
        <div class="history-container">
            <h3 style="color: #6ee7b7;">Processed Lines:</h3>
            <ul id="processed-list" class="history-list" style="border-left: 3px solid var(--eb-emerald, #10b981);">
                {% if has_processed %}
                    {% for row in processed_records %}
                        <li class="history-item">
                            <span class="timestamp">[{{ row.Timestamp }}]</span>
                            <span class="transcript-text">{{ row.Transcript }}</span>
                            <span class="score-badge">Score: {{ row.Score }}</span>
                        </li>
                    {% endfor %}
                {% else %}
                    <li class="history-item" id="empty-processed" style="color: var(--text-muted, #94a3b8); text-align:center; display:block;">No split data yet.</li>
                {% endif %}
            </ul>
        </div>
    </div>
</div>
<script> 
let mediaRecorder; 
let audioChunks = []; 
const startBtn = document.getElementById('start-btn'); 
const stopBtn = document.getElementById('stop-btn'); 
const processBtn = document.getElementById('process-btn'); 
const exportBtn = document.getElementById('export-btn'); 
const exportProcessedBtn = document.getElementById('export-processed-btn'); 
const statusDiv = document.getElementById('status'); 
const historyList = document.getElementById('history-list'); 
const processedList = document.getElementById('processed-list'); 
let sessionRecords = {{ raw_records_json|safe }}; 
let processedRecords = {{ processed_records_json|safe }}; 

function appendToSessionDOM(timestamp, transcript) {
    const emptyState = document.getElementById('empty-state'); 
    if (emptyState) emptyState.remove(); 
    sessionRecords.push({ Timestamp: timestamp, Transcript: transcript }); 
    exportBtn.disabled = false; 
    processBtn.disabled = false; 
    const li = document.createElement('li'); 
    li.className = 'history-item'; 
    li.innerHTML = `<span class="timestamp">[${timestamp}]</span> <span class="transcript-text">${transcript}</span>`; 
    historyList.insertBefore(li, historyList.firstChild); 
    fetch('/soccer-grade/sync-raw', {method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ data: sessionRecords }) }); 
} 

processBtn.addEventListener('click', async () => {
    if (!Array.isArray(sessionRecords) || sessionRecords.length === 0) return;

    const existingProcessed = Array.isArray(processedRecords) ? processedRecords : [];
    const processedKeys = new Set(
        existingProcessed.map(r => {
            const ts = String((r && r.Timestamp) || '').trim();
            const txt = String((r && r.Transcript) || '').trim().toLowerCase();
            return `${ts}::${txt}`;
        })
    );
    const processedTextsOnly = new Set(
        existingProcessed
            .map(r => String((r && r.Transcript) || '').trim().toLowerCase())
            .filter(Boolean)
    );

    const newRawRows = sessionRecords.filter(r => {
        const ts = String((r && r.Timestamp) || '').trim();
        const txt = String((r && r.Transcript) || '').trim().toLowerCase();
        const exactKey = `${ts}::${txt}`;
        const alreadyProcessed = processedKeys.has(exactKey) || (txt && processedTextsOnly.has(txt));
        return !alreadyProcessed;
    });

    if (newRawRows.length === 0) {
        statusDiv.style.color = 'orange';
        statusDiv.innerText = "Status: No new raw rows to process!";
        return;
    }

    processBtn.disabled = true;
    statusDiv.style.color = '';
    statusDiv.innerText = `Status: Processing ${newRawRows.length} new transcript(s)...`;

    try {
        const response = await fetch('/soccer-grade/split-dataframe', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            credentials: 'same-origin',
            body: JSON.stringify({
                raw_rows: newRawRows.map(r => [r.Timestamp || '', r.Transcript || ''])
            })
        });

        const result = await response.json();
        if (response.ok && result.status === 'success') {
            const newlyProcessed = Array.isArray(result.processed_records) ? result.processed_records : [];
            processedRecords = existingProcessed.concat(newlyProcessed);

            newlyProcessed.forEach(row => {
                const li = document.createElement('li');
                li.className = 'history-item';
                li.innerHTML = `
                    <span class="timestamp">[${row.Timestamp || ''}]</span>
                    <span class="transcript-text">${row.Transcript || ''}</span>
                    <span class="score-badge">Score: ${row.Score ?? 0}</span>
                `;
                processedList.appendChild(li);
            });

            if (newlyProcessed.length > 0) {
                exportProcessedBtn.disabled = false;
                statusDiv.style.color = 'green';
                statusDiv.innerText = "Status: New rows processed and appended!";
            } else {
                statusDiv.style.color = 'orange';
                statusDiv.innerText = "Status: No new unprocessed rows to process.";
            }
        } else {
            statusDiv.style.color = 'red';
            statusDiv.innerText = "Status: " + ((result && result.message) || "Error processing rows.");
        }
    } catch (err) {
        console.error("Error processing rows:", err);
        statusDiv.style.color = 'red';
        statusDiv.innerText = "Status: Request failed - " + (err && err.message ? err.message : String(err));
    } finally {
        processBtn.disabled = false;
    }
});


async function downloadCSV(records, filename, isProcessed = false) {
    if (!records || records.length === 0) return;
    let csvContent = isProcessed ? "Timestamp,Transcript,Score\\n" : "Timestamp,Transcript\\n"; 
    records.forEach(row => {
        let text = row.Transcript || ""; 
        let time = row.Timestamp || ""; 
        let cleanTranscript = text.replace(/"/g, '""'); 
        if (isProcessed) {
            let score = row.Score !== undefined ? row.Score : 0;
            csvContent += `"${time}","${cleanTranscript}",${score}\\n`;
        } else {
            csvContent += `"${time}","${cleanTranscript}"\\n`; 
        }
    }); 
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' }); 
    const url = URL.createObjectURL(blob); 
    const link = document.createElement("a"); 
    link.setAttribute("href", url); 
    link.setAttribute("download", filename); 
    document.body.appendChild(link); 
    link.click(); 
    document.body.removeChild(link); 
} 

exportBtn.addEventListener('click', () => downloadCSV(sessionRecords, 'voice_history.csv', false)); 
exportProcessedBtn.addEventListener('click', () => downloadCSV(processedRecords, 'processed_voice_data.csv', true)); 

startBtn.addEventListener('click', async () => {
    audioChunks = []; 
    statusDiv.innerText = "Status: Requesting microphone access..."; 
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true }); 
        mediaRecorder = new MediaRecorder(stream); 
        mediaRecorder.ondataavailable = event => { audioChunks.push(event.data); }; 
        mediaRecorder.onstop = async () => {
            statusDiv.innerText = "Status: Transcribing audio file..."; 
            const audioBlob = new Blob(audioChunks, { type: mediaRecorder.mimeType || 'audio/webm' }); 
            const formData = new FormData(); 
            formData.append('audio_data', audioBlob, 'recording.webm'); 
            fetch('/soccer-grade/process-audio', { method: 'POST', body: formData }) 
            .then(response => response.json()) 
            .then(data => {
                if (data.status === 'success') {
                    statusDiv.style.color = 'green'; 
                    statusDiv.innerText = "Transcribed successfully!"; 
                    appendToSessionDOM(data.timestamp, data.transcript); 
                } else {
                    statusDiv.style.color = 'red'; 
                    statusDiv.innerText = data.message; 
                } 
            }); 
        }; 
        mediaRecorder.start(); 
        statusDiv.innerText = "Status: Recording... speak now."; 
        startBtn.disabled = true; 
        stopBtn.disabled = false; 
    } catch (err) {
        statusDiv.style.color = 'red'; 
        statusDiv.innerText = "Status: Microphone access denied."; 
    } 
}); 

stopBtn.addEventListener('click', () => {
    mediaRecorder.stop(); 
    mediaRecorder.stream.getTracks().forEach(track => track.stop()); 
    startBtn.disabled = false; 
    stopBtn.disabled = true; 
}); 
</script> 
</body> 
</html>"""

UPLOAD_PAGE_HTML = """<!DOCTYPE html> 
<html lang="en"> 
<head> 
<meta charset="UTF-8"> 
<meta name="viewport" content="width=device-width, initial-scale=1.0"> 
<title>Data Upload Manager</title> 
""" + SHARED_CSS + """ 
<!-- use this style if TEST Mode -->
<!--<style> 
 .data-block, .upload-block {background: #f1f3f5; border-radius: 8px; padding: 15px; margin-bottom: 20px; max-height: 250px; overflow-y: auto; } 
 .upload-block { background: #e3f2fd; border: 1px solid #90caf9; } 
 .upload-flex-grid {display: grid; grid-template-columns: 1fr; gap: 20px; margin-top: 20px; } 
 @media(min-width: 768px) { .upload-flex-grid { grid-template-columns: 1fr 1fr; } } 
 .upload-zone {border: 2px dashed var(--primary-color); padding: 25px; text-align: center; background: #f8f9fa; border-radius: 8px; } 
 .upload-zone.override { border-color: var(--danger-color); background: #fff5f5; } 
 .upload-zone input[type="file"] { margin: 15px 0; width: 100%; } 
 .upload-zone button { width: 100%; } 
 .badge-alert { background: var(--danger-color); color: white; padding: 3px 6px; font-size: 11px; font-weight: bold; border-radius: 4px; display: inline-block; } 
</style> -->
<!-- ignore this style if TEST Mode -->
<style>
  :root {
    /* Core 4 EvalBricks Accent Colors & Shades */
    --eb-brick: #ea580c;
    --eb-brick-hover: #c2410c;
    --eb-brick-deep: #9a3412;
    --eb-brick-soft: rgba(234, 88, 12, 0.16);
    --eb-brick-tint: #fdba74;

    --eb-cobalt: #2563eb;
    --eb-cobalt-hover: #1d4ed8;
    --eb-cobalt-deep: #1e40af;
    --eb-cobalt-soft: rgba(37, 99, 235, 0.18);
    --eb-cobalt-tint: #93c5fd;

    --eb-amber: #f59e0b;
    --eb-amber-hover: #d97706;
    --eb-amber-deep: #b45309;
    --eb-amber-soft: rgba(245, 158, 11, 0.16);
    --eb-amber-tint: #fcd34d;

    --eb-emerald: #10b981;
    --eb-emerald-hover: #059669;
    --eb-emerald-deep: #047857;
    --eb-emerald-soft: rgba(16, 185, 129, 0.16);
    --eb-emerald-tint: #6ee7b7;

    /* Aliases mapped to the 4 core accents */
    --primary-color: var(--eb-cobalt);
    --primary-hover: var(--eb-cobalt-hover);
    --danger-color: var(--eb-brick);

    /* Dark Slate Surfaces & Text Neutrals */
    --dark-bg: #0b1120;
    --card-bg: #111827;
    --surface-elevated: #1e293b;
    --border-subtle: rgba(148, 163, 184, 0.18);
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
  }

  h1, h2, h3, h4,
  .page-title,
  .section-heading,
  .history-container h2,
  .history-container h3,
  .history-container h4 {
    margin-top: 0;
    color: #ffffff;
  }

  .data-block,
  .upload-block {
    background: var(--card-bg);
    color: var(--text-main);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 15px;
    margin-bottom: 20px;
    max-height: 250px;
    overflow-y: auto;
    text-align: left;
  }

  .data-block.block-brick {
    border-left: 3px solid var(--eb-cobalt);
  }

  .data-block.block-emerald {
    border-left: 3px solid var(-eb-brick-hover);
  }

  .upload-block {
    background: rgba(37, 99, 235, 0.08);
    border: 1px solid rgba(59, 130, 246, 0.35);
    border-left: 3px solid var(--eb-cobalt);
  }

  .upload-flex-grid {
    box-sizing: border-box;
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 20px;
    margin-top: 20px;
    width: 100%;
    height: 100%;
    align-items: stretch;
  }

  .upload-zone {
    box-sizing: border-box;
    border: 2px dashed rgba(96, 165, 250, 0.55);
    padding: 25px;
    text-align: center;
    background: var(--surface-muted);
    color: var(--text-main);
    border-radius: 8px;
    width: 100%;
    height: 100%;
    min-height: 220px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
  }

  .upload-zone input[type="file"] {
    margin: 15px 0;
    width: 100%;
    color: var(--text-muted);
  }

  .upload-zone button {
    width: 100%;
    background: var(--eb-cobalt);
    color: #ffffff;
  }

  .upload-zone button:hover {
    background: var(--eb-cobalt-hover);
  }

  .upload-zone button.btn-upload-emerald {
    background: var(--eb-emerald);
    color: #ffffff;
  }

  .upload-zone button.btn-upload-emerald:hover {
    background: var(--eb-emerald-hover);
  }

  .badge-alert {
    background: var(--danger-color);
    color: #ffffff;
    padding: 3px 6px;
    font-size: 11px;
    font-weight: bold;
    border-radius: 4px;
    display: inline-block;
  }
</style>
</head> 
<body> 
""" + SHARED_NAV + """
""" + SESSION_TOP_BAR_HTML + """
<div class="container">
    <h2>Data Upload Manager</h2>
    <p style="color: var(--text-muted, #94a3b8);">Manage your imported spreadsheet files separately alongside your captured active voice logs.</p>

    <h3 style="color: #1e40af;">Active Uploaded Positions Spreadsheet Data</h3>
    <div class="upload-block block-brick table-wrap">
        {% if uploaded_data_table %}
            {{ uploaded_data_table|safe }}
        {% else %}
            <span style="color: var(--text-muted, #94a3b8); font-style: italic;">No uploaded spreadsheet records currently loaded.</span>
        {% endif %}
    </div>

    <h3 style="color: #9a3412;">Voice Stream Snapshot (Raw)</h3>
    <div class="data-block block-brick table-wrap">
        {% if raw_data_table %}
            {{ raw_data_table|safe }}
        {% else %}
            <span style="color: var(--text-muted, #94a3b8);">No raw recording logs currently loaded.</span>
        {% endif %}
    </div>

    <h3 style="color: #6ee7b7;">Voice Stream Snapshot (Processed & Exploded) {% if was_overridden %}<span class="badge-alert">Testing Override Active</span>{% endif %}</h3>
    <div class="data-block block-brick table-wrap" {% if was_overridden %}style="border-left: 4px solid var(--danger-color);"{% endif %}>
        {% if processed_data_table %}
            {{ processed_data_table|safe }}
        {% else %}
            <span style="color: var(--text-muted, #94a3b8);">No processed/split comment structures currently loaded.</span>
        {% endif %}
    </div>

    <div class="upload-flex-grid">
        <div class="upload-zone">
            <form action="/upload-manager/submit-file" method="POST" enctype="multipart/form-data">
                <label style="font-weight:bold; display:block; color: #fcd34d;">Ideal Skills and Traits</label>
                <span style="font-size: 11px; color: var(--text-muted, #94a3b8); display:block;">Create positions and what type of player should fill them</span>
                <span style="font-size: 11px; color: var(--text-muted, #94a3b8); display:block;">csv file with 'Position' and 'Description' as columns</span>
                <input type="file" name="uploaded_csv" accept=".csv" required>
                <button type="submit" class="btn-upload-emerald">Upload Position Descriptions</button>
            </form>
        </div>
        <!-- TESTING MODE -->
        <!-- <div class="upload-zone override">
            <form action="/upload-manager/override-processed" method="POST" enctype="multipart/form-data">
                <label style="font-weight:bold; display:block; color:#fca5a5;">Sandbox Testing Mock</label>
                <span style="font-size: 11px; color: var(--text-muted, #94a3b8); display:block;">Forces override of Processed & Exploded frame</span>
                <span style="font-size: 11px; color: var(--text-muted, #94a3b8); display:block;">Create csv file with 'Timestamp', 'Transcript', and 'Score'</span>
                <input type="file" name="mock_processed_csv" accept=".csv" required>
                <button type="submit" style="background: var(--danger-color); color:white;">Inject Test Override</button>
            </form>
        </div> -->
    </div>
</div>
</body> 
</html>"""

LINEUP_PAGE_HTML = """<!DOCTYPE html> 
<html lang="en"> 
<head> 
<meta charset="UTF-8"> 
<meta name="viewport" content="width=device-width, initial-scale=1.0"> 
<title>Create Line Up</title> 
""" + SHARED_CSS + """ 
<style>
  :root {
    --primary-color: #2563eb;
    --primary-hover: #1d4ed8;
    --success-color: #16a34a;
    --danger-color: #dc2626;

    /* EvalBricks 4-Color Palette */
    --eb-brick: #ea580c;
    --eb-brick-hover: #c2410c;
    --eb-cobalt: #2563eb;
    --eb-cobalt-hover: #1d4ed8;
    --eb-amber: #f59e0b;
    --eb-amber-hover: #d97706;
    --eb-emerald: #10b981;
    --eb-emerald-hover: #059669;

    --dark-bg: #0b1120;
    --card-bg: #111827;
    --surface-elevated: #1e293b;
    --border-subtle: rgba(148, 163, 184, 0.18);
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
  }

  h1, h2, h3, h4 {
    margin-top: 0;
    color: #ffffff;
  }

  .placeholder-box {
    border: 2px dashed rgba(245, 158, 11, 0.5);
    background: rgba(245, 158, 11, 0.1);
    color: #fcd34d;
    padding: 20px;
    border-radius: 8px;
    text-align: center;
    margin-bottom: 25px;
  }

  .format-selector {
    display: flex;
    gap: 10px;
    margin: 20px 0;
    justify-content: center;
  }

  .btn-format {
    background: var(--surface-elevated);
    color: #93c5fd;
    border: 2px solid rgba(37, 99, 235, 0.45);
    padding: 10px 20px;
    flex: 1;
    max-width: 150px;
    cursor: pointer;
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.2s ease;
  }

  .btn-format:hover {
    border-color: var(--eb-cobalt);
    color: #ffffff;
  }

  .btn-format.active {
    background: var(--eb-cobalt);
    border-color: var(--eb-cobalt);
    color: #ffffff;
  }

  .btn-execute {
    background: var(--eb-emerald);
    color: #ffffff;
  }

  .btn-execute:hover:not(:disabled) {
    background: var(--eb-emerald-hover);
  }

  .btn-clear-frame {
    background: var(--eb-brick);
    color: #ffffff;
  }

  .btn-clear-frame:hover:not(:disabled) {
    background: var(--eb-brick-hover);
  }

  .llm-response-box {
    background: var(--card-bg);
    color: var(--text-main);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 20px;
    margin-top: 20px;
    min-height: 100px;
  }

  .debug-panel {
    background: var(--surface-elevated);
    color: #e2e8f0;
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 15px;
    font-size: 12px;
    margin-top: 30px;
  }

  .loader {
    display: none;
    text-align: center;
    font-weight: bold;
    color: #fcd34d;
    margin: 20px 0;
  }

  .tactical-container {
    --board-accent: var(--eb-cobalt);
    background-color: var(--card-bg);
    border: 1px solid var(--border-subtle);
    border-top: 4px solid var(--board-accent);
    color: #ffffff;
    font-family: Arial, sans-serif;
    text-align: center;
    padding: 15px;
    border-radius: 8px;
    display: inline-block;
    max-width: 100%;
  }

  .tactical-container.board-emerald {
    --board-accent: var(--eb-emerald);
  }

  .tactical-container.board-amber {
    --board-accent: var(--eb-amber);
  }

  .tactical-container.board-brick {
    --board-accent: var(--eb-brick);
  }

  .tactical-hint {
    font-size: 13px;
    color: var(--text-muted);
  }

  .board-wrapper {
    display: none;
    margin: 20px auto;
    text-align: center;
  }
</style>
</head> 
<body> 
""" + SHARED_NAV + """
""" + SESSION_TOP_BAR_HTML + """
<div class="container">
    <h2>Line Up Builder Workspace</h2>
    <p style="color: var(--text-muted, #94a3b8); text-align: center;">Select a configuration grid below to evaluate tactical alignment blueprints via Mistral AI.</p>

    <h3>1. Select Sport</h3>
    <div class="format-selector sport-selector">
        <button type="button" id="btn-soccer" class="btn-format {% if selected_sport == 'soccer' or not selected_sport %}active{% endif %}" onclick="selectSport(this, 'soccer')">Soccer</button>
        <button type="button" id="btn-basketball" class="btn-format {% if selected_sport == 'basketball' %}active{% endif %}" onclick="selectSport(this, 'basketball')">Basketball</button>
        <button type="button" id="btn-volleyball" class="btn-format {% if selected_sport == 'volleyball' %}active{% endif %}" onclick="selectSport(this, 'volleyball')">Volleyball</button>
    </div>

    <div id="matrix-format-container"></div>

    <!-- Interactive Tactical Boards Container -->
    <div id="tactical-boards-stage">
        <!-- Interactive Soccer Formation Board -->
        <div id="soccer-pitch-wrapper" class="board-wrapper" style="display: block;">
            <div class="tactical-container board-emerald">
                <h3 style="margin-top: 0; color: #6ee7b7;">Interactive Soccer Formation Board (<span id="active-soccer-format-label">7v7</span>)</h3>
                <p class="tactical-hint">Click and drag any player position. Labels update dynamically based on field zones!</p>
                <canvas id="soccerPitchCanvas" width="400" height="617" style="background-color: #2d6a30; border: 3px solid white; box-shadow: 0px 4px 15px rgba(0,0,0,0.5); cursor: pointer; touch-action: none; max-width: 100%;"></canvas>
            </div>
        </div>

        <!-- Interactive Volleyball Court Board -->
        <div id="volleyball-court-wrapper" class="board-wrapper">
            <div class="tactical-container board-amber">
                <h3 style="margin-top: 0; color: #fcd34d;">Interactive Volleyball Court Board (<span id="active-volleyball-format-label">6x6</span>)</h3>
                <p class="tactical-hint">Click and drag any player across the 6 bottom-half court zones. Labels update dynamically by zone/side!</p>
                <canvas id="volleyballCourtCanvas" width="400" height="667" style="background-color: #c88a4b; border: 3px solid white; box-shadow: 0px 4px 15px rgba(0,0,0,0.5); cursor: pointer; touch-action: none; max-width: 100%;"></canvas>
            </div>
        </div>

        <!-- Interactive Full-Court Basketball Board -->
        <div id="basketball-court-wrapper" class="board-wrapper">
            <div class="tactical-container board-brick">
                <h3 style="margin-top: 0; color: #fdba74;">Interactive Basketball Full Court Board (<span id="active-basketball-format-label">5v5</span>)</h3>
                <p class="tactical-hint">Click and drag any player anywhere across the full court. Labels update dynamically by court zone & spacing!</p>
                <canvas id="basketballCourtCanvas" width="400" height="747" style="background-color: #c88a4b; border: 3px solid white; box-shadow: 0px 4px 15px rgba(0,0,0,0.5); cursor: pointer; touch-action: none; max-width: 100%;"></canvas>
            </div>
        </div>
    </div>

    <div class="btn-group">
        <button type="button" id="execute-btn" class="btn-execute" onclick="runTacticalPrompt()">Execute Blueprint Generation</button>
        <button type="button" id="clear-btn" class="btn-clear-frame" onclick="clearBlueprintFrame()">Clear Frame</button>
    </div>
</div>
<div class="loader" id="loading-spinner">Building Formation and Position Descriptions...</div>

<h3>2. Generated Dataframe Array</h3>
<div class="llm-response-box table-wrap" id="response-anchor" style="overflow-x: auto; padding: 16px; border-radius: 10px; border: 1px solid #e5e7eb; background: #fff;">
    {% if blueprint_table %}
        {{ blueprint_table|safe }}
    {% else %}
        <span style="color:#999; font-style: italic;">No configuration structure generated yet.</span>
    {% endif %}
</div>


    <!-- Separate Container for Extracted Board Positions Table -->
    <div id="board-positions-container" style="margin-top: 25px;">
        <div class="table-wrap" style="border: 2px solid #2e7d32; border-radius: 8px;">
            <table style="width: 100%; border-collapse: collapse;">
                <thead>
                    <tr style="background: #e8f5e9;">
                        <th style="padding: 12px; color: #2e7d32; text-align: left; font-size: 14px;">Active Tactical Board Layout (Extracted Positions)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td id="board-positions-cell" style="padding: 15px; font-family: monospace; font-weight: bold; color: #1b5e20; font-size: 15px; background: #ffffff;">
                            <span style="color: #999; font-style: italic; font-weight: normal;">No board positions extracted yet.</span>
                        </td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>
    
    <div class="debug-panel"> 
        <h4 style="margin:0;">Session Context:</h4> 
        <ul style="margin: 5px 0 0 0; padding-left: 20px;"> 
            <li>Raw Rows Array: {{ raw_count }}</li> 
            <li>Exploded Rows Array: {{ processed_count }}</li> 
            <li>Uploaded Matrix Metrics: {{ uploaded_count }}</li> 
        </ul> 
    </div> 
</div> 
<script>
const SPORT_FORMATS = {
    soccer: {
        options: ['7v7', '9v9', '11v11'],
        defaultFormat: '7v7',
        wrapperId: 'soccer-pitch-wrapper',
        labelId: 'active-soccer-format-label',
        canvasId: 'soccerPitchCanvas',
        dimensions: { width: 68, length: 105 },
        formations: {
            11: [
                {pos: 'GK', x: 34, y: 6, locked: true},
                {pos: 'LDB', x: 12, y: 26},
                {pos: 'CDB', x: 26, y: 24},
                {pos: 'CDB', x: 42, y: 24},
                {pos: 'RDB', x: 56, y: 26},
                {pos: 'LM', x: 18, y: 55},
                {pos: 'CM', x: 34, y: 50},
                {pos: 'RM', x: 50, y: 55},
                {pos: 'LFW', x: 15, y: 78},
                {pos: 'CF', x: 34, y: 80},
                {pos: 'RFW', x: 53, y: 78}
            ],
            9: [
                {pos: 'GK', x: 34, y: 6, locked: true},
                {pos: 'LDB', x: 15, y: 26},
                {pos: 'CDB', x: 34, y: 24},
                {pos: 'RDB', x: 53, y: 26},
                {pos: 'CM', x: 24, y: 52},
                {pos: 'CM', x: 44, y: 52},
                {pos: 'LFW', x: 15, y: 78},
                {pos: 'CF', x: 34, y: 80},
                {pos: 'RFW', x: 53, y: 78}
            ],
            7: [
                {pos: 'GK', x: 34, y: 6, locked: true},
                {pos: 'LDB', x: 22, y: 26},
                {pos: 'RDB', x: 46, y: 26},
                {pos: 'LM', x: 15, y: 55},
                {pos: 'CM', x: 34, y: 52},
                {pos: 'RM', x: 53, y: 55},
                {pos: 'CF', x: 34, y: 80}
            ]
        }
    },
    volleyball: {
        options: ['6x6', '2v2'],
        defaultFormat: '6x6',
        wrapperId: 'volleyball-court-wrapper',
        labelId: 'active-volleyball-format-label',
        canvasId: 'volleyballCourtCanvas',
        dimensions: { width: 9.0, length: 18.0 },
        formations: {
            '6x6': [
                // Front row (near net at y=9, bottom half y=0..9): L->R in court coords is Zone 4, Zone 3, Zone 2
                {pos: 'OH', x: 2.25, y: 7.2, zone: 4},
                {pos: 'MB', x: 4.50, y: 7.2, zone: 3},
                {pos: 'S',  x: 6.75, y: 7.2, zone: 2},
                // Back row (bottom half y=0..4.5): L->R in court coords is Zone 5, Zone 6, Zone 1
                {pos: 'DS',  x: 2.25, y: 2.5, zone: 5},
                {pos: 'L',   x: 4.50, y: 2.5, zone: 6, locked: true},
                {pos: 'OPP', x: 6.75, y: 2.5, zone: 1}
            ],
            '2v2': [
                {pos: 'L', x: 2.5, y: 5.2, zone: 4},
                {pos: 'R', x: 6.5, y: 5.2, zone: 2}
            ]
        }
    },
    basketball: {
        options: ['5v5', '3v3'],
        defaultFormat: '5v5',
        wrapperId: 'basketball-court-wrapper',
        labelId: 'active-basketball-format-label',
        canvasId: 'basketballCourtCanvas',
        // Full court coordinate system: width 15.0m (x: 0..15), length 28.0m (y: 0 = bottom baseline, y: 28 = top baseline)
        dimensions: { width: 15.0, length: 28.0 },
        formations: {
            '5v5': [
                {pos: 'PG', x: 7.5,  y: 12.2, zone: 3},
                {pos: 'SG', x: 12.6, y: 9.0,  zone: 5},
                {pos: 'SF', x: 2.4,  y: 8.8,  zone: 4},
                {pos: 'PF', x: 10.2, y: 4.2,  zone: 2},
                {pos: 'C',  x: 6.2,  y: 2.8,  zone: 1}
            ],
            '3v3': [
                {pos: 'G', x: 7.5,  y: 11.5, zone: 3},
                {pos: 'W', x: 12.5, y: 6.5,  zone: 5},
                {pos: 'B', x: 6.0,  y: 3.0,  zone: 1}
            ]
        }
    }
};

let currentPlayers = [];
let selectedPlayer = null;
let activeBoardSport = null;
let activeBoardFormat = null;
let selectedSportName = "{{ selected_sport|safe }}" || "soccer";
let selectedFormatName = "{{ selected_format|safe }}" || "7v7";

function hideAllBoards() {
    document.querySelectorAll('.board-wrapper').forEach(el => {
        el.style.display = 'none';
    });
}

function renderFormatButtons(sportType, activeFormat) {
    const container = document.getElementById('matrix-format-container');
    const sportCfg = SPORT_FORMATS[sportType];
    if (!container || !sportCfg) return;

    const validFormat = sportCfg.options.includes(activeFormat) ? activeFormat : sportCfg.defaultFormat;
    selectedFormatName = validFormat;

    const buttonsHtml = sportCfg.options.map(fmt => {
        const safeId = `btn-${fmt.replace(/[^a-zA-Z0-9_-]/g, '')}`;
        const activeClass = fmt === validFormat ? 'active' : '';
        return `<button type="button" id="${safeId}" class="btn-format ${activeClass}" onclick="selectFormat(this, '${fmt}')">${fmt}</button>`;
    }).join('');

    container.innerHTML = `
        <h3>1. Select Roster Matrix Format</h3>
        <div class="format-selector">${buttonsHtml}</div>
    `;
}

function computeVolleyballZone(x, y) {
    // 6 zones on bottom half (0 <= y <= 9):
    // Front half (y > 4.5): 4 (left), 3 (center), 2 (right)
    // Back half (y <= 4.5): 5 (left), 6 (center), 1 (right)
    const isFront = y > 4.5;
    if (x < 3.0) return isFront ? 4 : 5;
    if (x < 6.0) return isFront ? 3 : 6;
    return isFront ? 2 : 1;
}

function computeBasketballZone(x, y) {
    // 5 unrendered tactical zones across full court (width 15m, length 28m):
    // Z1: Lower Paint / Rim Zone (y <= 6.5, 5.0 <= x <= 10.0)
    // Z2: Upper Paint / Rim Zone (y >= 21.5, 5.0 <= x <= 10.0)
    // Z3: Midcourt / Transition Hub (10.0 < y < 18.0, 4.5 <= x <= 10.5)
    // Z4: Left Wing / Perimeter Flank (x < 5.0)
    // Z5: Right Wing / Perimeter Flank (x >= 10.0)
    if (y <= 6.5 && x >= 5.0 && x <= 10.0) return 1;
    if (y >= 21.5 && x >= 5.0 && x <= 10.0) return 2;
    if (x < 5.0) return 4;
    if (x >= 10.0) return 5;
    return 3;
}

function updatePlayerPositionLabel(p, sportType, formatType) {
    if (!p || p.locked) return;

    if (sportType === 'soccer') {
        if (p.pos === 'GK') return;
        const col = p.x <= 22.66 ? 'left' : (p.x <= 45.33 ? 'center' : 'right');
        const row = p.y <= 35 ? 'defensive' : (p.y <= 70 ? 'middle' : 'attacking');

        if (row === 'attacking') {
            p.pos = col === 'left' ? 'LFW' : (col === 'center' ? 'CF' : 'RFW');
        } else if (row === 'middle') {
            p.pos = col === 'left' ? 'LM' : (col === 'center' ? 'CM' : 'RM');
        } else if (row === 'defensive') {
            p.pos = col === 'left' ? 'LDB' : (col === 'center' ? 'CDB' : 'RDB');
        }
        return;
    }

    if (sportType === 'volleyball') {
        const zone = computeVolleyballZone(p.x, p.y);
        p.zone = zone;

        if (formatType === '2v2') {
            p.pos = p.x < 4.5 ? 'L' : 'R';
            return;
        }

        // 6x6 dynamic role assignment based on front/back row and left/center/right zone
        const isFront = yIsFrontRowVolleyball(p.y);
        const col = p.x < 3.0 ? 'left' : (p.x < 6.0 ? 'center' : 'right');

        if (isFront) {
            if (col === 'left') p.pos = 'OH';
            else if (col === 'center') p.pos = 'MB';
            else p.pos = 'S';
        } else {
            if (col === 'left') p.pos = 'DS';
            else if (col === 'center') p.pos = 'L';
            else p.pos = 'OPP';
        }
        return;
    }

    if (sportType === 'basketball') {
        const zone = computeBasketballZone(p.x, p.y);
        p.zone = zone;

        // Distance from nearest baseline (0m or 28m) so both halves map symmetrically
        const distToBaseline = Math.min(p.y, 28.0 - p.y);

        if (formatType === '3v3') {
            if (distToBaseline <= 5.2 && p.x >= 4.8 && p.x <= 10.2) p.pos = 'B';
            else if (p.x < 4.8 || p.x > 10.2) p.pos = 'W';
            else p.pos = 'G';
            return;
        }

        // 5v5 dynamic role assignment across full court
        if (distToBaseline <= 4.6) {
            p.pos = (p.x >= 5.2 && p.x <= 9.8) ? 'C' : 'PF';
        } else if (distToBaseline <= 9.5) {
            p.pos = (p.x < 5.2) ? 'SF' : (p.x > 9.8 ? 'SG' : 'PF');
        } else {
            p.pos = (p.x >= 4.5 && p.x <= 10.5) ? 'PG' : (p.x < 4.5 ? 'SF' : 'SG');
        }
    }
}

function yIsFrontRowVolleyball(y) {
    return y > 4.5;
}

function drawSoccerPitch() {
    const cfg = SPORT_FORMATS.soccer;
    const canvas = document.getElementById(cfg.canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const { width: pitchWidth, length: pitchLength } = cfg.dimensions;
    const scaleX = canvas.width / pitchWidth;
    const scaleY = canvas.height / pitchLength;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = 'white';
    ctx.fillStyle = 'white';
    ctx.lineWidth = 2;

    ctx.strokeRect(0, 0, canvas.width, canvas.height);
    ctx.beginPath();
    ctx.moveTo(0, canvas.height / 2);
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(canvas.width / 2, canvas.height / 2, 9.15 * scaleX, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(canvas.width / 2, canvas.height / 2, 3, 0, 2 * Math.PI);
    ctx.fill();

    let boxWidthPx = 40.32 * scaleX;
    let boxDepthPx = 16.5 * scaleY;
    let boxX = (canvas.width - boxWidthPx) / 2;
    let goalWidthPx = 18.32 * scaleX;
    let goalDepthPx = 5.5 * scaleY;
    let goalX = (canvas.width - goalWidthPx) / 2;

    ctx.strokeRect(boxX, 0, boxWidthPx, boxDepthPx);
    ctx.strokeRect(goalX, 0, goalWidthPx, goalDepthPx);
    ctx.beginPath();
    ctx.arc(canvas.width / 2, 11 * scaleY, 3, 0, 2 * Math.PI);
    ctx.fill();

    ctx.strokeRect(boxX, canvas.height - boxDepthPx, boxWidthPx, boxDepthPx);
    ctx.strokeRect(goalX, canvas.height - goalDepthPx, goalWidthPx, goalDepthPx);
    ctx.beginPath();
    ctx.arc(canvas.width / 2, canvas.height - (11 * scaleY), 3, 0, 2 * Math.PI);
    ctx.fill();

    drawPlayerBadges(ctx, canvas, scaleX, scaleY);
}

function drawHardwoodFloor(ctx, width, height) {
    // Reused warm maple/oak hardwood gradient & plank detailing
    const baseGrad = ctx.createLinearGradient(0, 0, width, height);
    baseGrad.addColorStop(0, '#d89b5c');
    baseGrad.addColorStop(0.5, '#c88a4b');
    baseGrad.addColorStop(1, '#b8783b');
    ctx.fillStyle = baseGrad;
    ctx.fillRect(0, 0, width, height);

    const plankCount = 18;
    const plankWidth = width / plankCount;
    for (let i = 0; i < plankCount; i++) {
        const px = i * plankWidth;
        ctx.fillStyle = i % 2 === 0
            ? 'rgba(255, 232, 196, 0.07)'
            : 'rgba(92, 50, 16, 0.06)';
        ctx.fillRect(px, 0, plankWidth, height);

        ctx.strokeStyle = 'rgba(110, 62, 22, 0.22)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, height);
        ctx.stroke();

        const jointY = ((i * 73) % Math.max(120, height - 60)) + 30;
        ctx.beginPath();
        ctx.moveTo(px, jointY);
        ctx.lineTo(px + plankWidth, jointY);
        ctx.stroke();
    }
}

function drawVolleyballCourt() {
    const cfg = SPORT_FORMATS.volleyball;
    const canvas = document.getElementById(cfg.canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const { width: courtWidth, length: courtLength } = cfg.dimensions;
    const scaleX = canvas.width / courtWidth;
    const scaleY = canvas.height / courtLength;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Hardwood court floor
    drawHardwoodFloor(ctx, canvas.width, canvas.height);

    // Highlight active bottom half (0..9m) and 6 zones
    const colWidthPx = 3.0 * scaleX;
    const rowHeightPx = 4.5 * scaleY;

    const zonesGrid = [
        [
            { z: 4, x0: 0, yTop: canvas.height - 9.0 * scaleY, w: colWidthPx, h: rowHeightPx },
            { z: 3, x0: colWidthPx, yTop: canvas.height - 9.0 * scaleY, w: colWidthPx, h: rowHeightPx },
            { z: 2, x0: colWidthPx * 2, yTop: canvas.height - 9.0 * scaleY, w: colWidthPx, h: rowHeightPx }
        ],
        [
            { z: 5, x0: 0, yTop: canvas.height - 4.5 * scaleY, w: colWidthPx, h: rowHeightPx },
            { z: 6, x0: colWidthPx, yTop: canvas.height - 4.5 * scaleY, w: colWidthPx, h: rowHeightPx },
            { z: 1, x0: colWidthPx * 2, yTop: canvas.height - 4.5 * scaleY, w: colWidthPx, h: rowHeightPx }
        ]
    ];

    zonesGrid.flat().forEach((zoneBox, idx) => {
        ctx.save();
        ctx.fillStyle = idx % 2 === 0 ? 'rgba(255, 255, 255, 0.08)' : 'rgba(0, 0, 0, 0.05)';
        ctx.fillRect(zoneBox.x0, zoneBox.yTop, zoneBox.w, zoneBox.h);

        ctx.strokeStyle = 'rgba(255, 255, 255, 0.45)';
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1;
        ctx.strokeRect(zoneBox.x0, zoneBox.yTop, zoneBox.w, zoneBox.h);

        ctx.fillStyle = 'rgba(255, 255, 255, 0.65)';
        ctx.font = 'bold 11px Arial';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(`Z${zoneBox.z}`, zoneBox.x0 + 6, zoneBox.yTop + 5);
        ctx.restore();
    });

    // Outer boundary (9m x 18m)
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 2;
    ctx.strokeRect(0, 0, canvas.width, canvas.height);

    // Attack lines at y = 6.0 and y = 12.0 (3m from center line)
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 1.5;
    [6.0, 12.0].forEach(yMeter => {
        const yPx = canvas.height - (yMeter * scaleY);
        ctx.beginPath();
        ctx.moveTo(0, yPx);
        ctx.lineTo(canvas.width, yPx);
        ctx.stroke();
    });
    ctx.restore();

    // Center line & Net at y = 9.0
    const centerYPx = canvas.height - (9.0 * scaleY);
    ctx.save();
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, centerYPx);
    ctx.lineTo(canvas.width, centerYPx);
    ctx.stroke();

    const netHeightPx = 10;
    const netTopPx = centerYPx - (netHeightPx / 2);

    ctx.fillStyle = 'rgba(25, 25, 25, 0.45)';
    ctx.fillRect(0, netTopPx, canvas.width, netHeightPx);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
    ctx.lineWidth = 1;
    for (let x = 8; x < canvas.width; x += 8) {
        ctx.beginPath();
        ctx.moveTo(x, netTopPx);
        ctx.lineTo(x, netTopPx + netHeightPx);
        ctx.stroke();
    }

    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(0, netTopPx);
    ctx.lineTo(canvas.width, netTopPx);
    ctx.stroke();

    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, netTopPx + netHeightPx);
    ctx.lineTo(canvas.width, netTopPx + netHeightPx);
    ctx.stroke();

    ctx.fillStyle = '#222222';
    ctx.fillRect(0, centerYPx - 9, 6, 18);
    ctx.fillRect(canvas.width - 6, centerYPx - 9, 6, 18);
    ctx.restore();

    drawPlayerBadges(ctx, canvas, scaleX, scaleY);
}

function drawBasketballCourt() {
    const cfg = SPORT_FORMATS.basketball;
    const canvas = document.getElementById(cfg.canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const { width: courtWidth, length: courtLength } = cfg.dimensions;
    const scaleX = canvas.width / courtWidth;
    const scaleY = canvas.height / courtLength;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Reused volleyball hardwood floor colors (5 zones are tracked logically without rendering zone boundaries)
    drawHardwoodFloor(ctx, canvas.width, canvas.height);

    ctx.strokeStyle = 'white';
    ctx.fillStyle = 'white';
    ctx.lineWidth = 2;

    // Full-court outer boundary (15m x 28m)
    ctx.strokeRect(0, 0, canvas.width, canvas.height);

    // Half-court line & center circle (y = 14.0m)
    const halfYPx = canvas.height / 2;
    const centerXPx = canvas.width / 2;
    ctx.beginPath();
    ctx.moveTo(0, halfYPx);
    ctx.lineTo(canvas.width, halfYPx);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(centerXPx, halfYPx, 1.8 * scaleX, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(centerXPx, halfYPx, 3, 0, 2 * Math.PI);
    ctx.fill();

    // Key / Paint area, free-throw circle, 3-point arc, backboard & rim for both ends
    const keyWidthPx = 4.9 * scaleX;
    const keyDepthPx = 5.8 * scaleY;
    const keyXPx = (canvas.width - keyWidthPx) / 2;
    const arcRadiusPx = 6.75 * scaleX;
    const backboardWidthPx = 1.8 * scaleX;

    // Bottom end (baseline at y = 0 -> canvas.height)
    const bottomKeyYPx = canvas.height - keyDepthPx;
    ctx.strokeRect(keyXPx, bottomKeyYPx, keyWidthPx, keyDepthPx);
    ctx.beginPath();
    ctx.arc(centerXPx, bottomKeyYPx, 1.8 * scaleX, 0, 2 * Math.PI);
    ctx.stroke();

    const bottomHoopYPx = canvas.height - (1.575 * scaleY);
    ctx.beginPath();
    ctx.arc(centerXPx, bottomHoopYPx, arcRadiusPx, Math.PI + 0.36, 2 * Math.PI - 0.36);
    ctx.stroke();

    const bottomBoardYPx = canvas.height - (1.2 * scaleY);
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(centerXPx - backboardWidthPx / 2, bottomBoardYPx);
    ctx.lineTo(centerXPx + backboardWidthPx / 2, bottomBoardYPx);
    ctx.stroke();

    ctx.strokeStyle = '#ff5722';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(centerXPx, bottomHoopYPx, 0.23 * scaleX, 0, 2 * Math.PI);
    ctx.stroke();

    // Top end (baseline at y = 28 -> 0)
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 2;
    ctx.strokeRect(keyXPx, 0, keyWidthPx, keyDepthPx);
    ctx.beginPath();
    ctx.arc(centerXPx, keyDepthPx, 1.8 * scaleX, 0, 2 * Math.PI);
    ctx.stroke();

    const topHoopYPx = 1.575 * scaleY;
    ctx.beginPath();
    ctx.arc(centerXPx, topHoopYPx, arcRadiusPx, 0.36, Math.PI - 0.36);
    ctx.stroke();

    const topBoardYPx = 1.2 * scaleY;
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(centerXPx - backboardWidthPx / 2, topBoardYPx);
    ctx.lineTo(centerXPx + backboardWidthPx / 2, topBoardYPx);
    ctx.stroke();

    ctx.strokeStyle = '#ff5722';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(centerXPx, topHoopYPx, 0.23 * scaleX, 0, 2 * Math.PI);
    ctx.stroke();

    drawPlayerBadges(ctx, canvas, scaleX, scaleY);
}

function drawPlayerBadges(ctx, canvas, scaleX, scaleY) {
    currentPlayers.forEach(p => {
        const px = p.x * scaleX;
        const py = canvas.height - (p.y * scaleY);

        ctx.beginPath();
        ctx.arc(px, py, 16, 0, 2 * Math.PI);
        ctx.fillStyle = p.pos === 'L' ? '#fff3cd' : 'white';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = 'black';
        ctx.stroke();

        ctx.fillStyle = 'black';
        ctx.font = 'bold 10px Arial';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(p.pos, px, py);
    });
}

function renderBoard(sportType, formatValue) {
    hideAllBoards();
    activeBoardSport = null;
    activeBoardFormat = null;

    if (sportType === 'soccer') {
        const cfg = SPORT_FORMATS.soccer;
        const match = String(formatValue).match(/7|9|11/);
        const formatNum = match ? parseInt(match[0], 10) : 7;
        const wrapper = document.getElementById(cfg.wrapperId);
        const label = document.getElementById(cfg.labelId);
        if (!wrapper) return;

        wrapper.style.display = 'block';
        if (label) label.textContent = `${formatNum}v${formatNum}`;
        currentPlayers = JSON.parse(JSON.stringify(cfg.formations[formatNum] || cfg.formations[7]));
        activeBoardSport = 'soccer';
        activeBoardFormat = String(formatNum);
        setTimeout(drawSoccerPitch, 30);
        return;
    }

    if (sportType === 'volleyball') {
        const cfg = SPORT_FORMATS.volleyball;
        const normalizedFormat = cfg.options.includes(formatValue) ? formatValue : cfg.defaultFormat;
        const wrapper = document.getElementById(cfg.wrapperId);
        const label = document.getElementById(cfg.labelId);
        if (!wrapper) return;

        wrapper.style.display = 'block';
        if (label) label.textContent = normalizedFormat;
        currentPlayers = JSON.parse(JSON.stringify(cfg.formations[normalizedFormat] || cfg.formations[cfg.defaultFormat]));
        currentPlayers.forEach(p => {
            p.zone = computeVolleyballZone(p.x, p.y);
        });
        activeBoardSport = 'volleyball';
        activeBoardFormat = normalizedFormat;
        setTimeout(drawVolleyballCourt, 30);
        return;
    }

    if (sportType === 'basketball') {
        const cfg = SPORT_FORMATS.basketball;
        const normalizedFormat = cfg.options.includes(formatValue) ? formatValue : cfg.defaultFormat;
        const wrapper = document.getElementById(cfg.wrapperId);
        const label = document.getElementById(cfg.labelId);
        if (!wrapper) return;

        wrapper.style.display = 'block';
        if (label) label.textContent = normalizedFormat;
        currentPlayers = JSON.parse(JSON.stringify(cfg.formations[normalizedFormat] || cfg.formations[cfg.defaultFormat]));
        currentPlayers.forEach(p => {
            p.zone = computeBasketballZone(p.x, p.y);
        });
        activeBoardSport = 'basketball';
        activeBoardFormat = normalizedFormat;
        setTimeout(drawBasketballCourt, 30);
    }
}

function redrawActiveBoard() {
    if (activeBoardSport === 'soccer') {
        drawSoccerPitch();
    } else if (activeBoardSport === 'volleyball') {
        drawVolleyballCourt();
    } else if (activeBoardSport === 'basketball') {
        drawBasketballCourt();
    }
}

function bindCanvasDrag(canvasId, sportType) {
    const canvas = document.getElementById(canvasId);
    const cfg = SPORT_FORMATS[sportType];
    if (!canvas || !cfg) return;

    const { width: worldWidth, length: worldLength } = cfg.dimensions;

    function getWorldCoords(clientX, clientY) {
        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / worldWidth;
        const scaleY = canvas.height / worldLength;
        const x = (clientX - rect.left) * (canvas.width / rect.width);
        const y = (clientY - rect.top) * (canvas.height / rect.height);
        return { x, y, scaleX, scaleY };
    }

    function startDrag(clientX, clientY) {
        if (activeBoardSport !== sportType) return;
        const { x, y, scaleX, scaleY } = getWorldCoords(clientX, clientY);

        currentPlayers.forEach(p => {
            const px = p.x * scaleX;
            const py = canvas.height - (p.y * scaleY);
            if (Math.hypot(x - px, y - py) < 22) {
                selectedPlayer = p;
            }
        });
    }

    function moveDrag(clientX, clientY) {
        if (!selectedPlayer || activeBoardSport !== sportType) return;
        const { x, y, scaleX, scaleY } = getWorldCoords(clientX, clientY);

        const minY = sportType === 'basketball' ? 0.5 : 0.4;
        const maxY = sportType === 'volleyball'
            ? 8.6
            : (sportType === 'basketball' ? (worldLength - 0.5) : (worldLength - 3));
        const padX = sportType === 'basketball' ? 0.5 : 0.4;

        selectedPlayer.x = Math.max(padX, Math.min(worldWidth - padX, x / scaleX));
        selectedPlayer.y = Math.max(minY, Math.min(maxY, (canvas.height - y) / scaleY));

        updatePlayerPositionLabel(selectedPlayer, sportType, activeBoardFormat);
        redrawActiveBoard();
    }

    canvas.addEventListener('mousedown', (e) => startDrag(e.clientX, e.clientY));
    canvas.addEventListener('mousemove', (e) => moveDrag(e.clientX, e.clientY));
    window.addEventListener('mouseup', () => { selectedPlayer = null; });

    canvas.addEventListener('touchstart', (e) => {
        if (e.touches.length === 1) {
            startDrag(e.touches[0].clientX, e.touches[0].clientY);
            e.preventDefault();
        }
    }, { passive: false });

    canvas.addEventListener('touchmove', (e) => {
        if (e.touches.length === 1) {
            moveDrag(e.touches[0].clientX, e.touches[0].clientY);
            e.preventDefault();
        }
    }, { passive: false });

    window.addEventListener('touchend', () => { selectedPlayer = null; });
}

function autoSyncBoards() {
    const activeSport = document.querySelector('.sport-selector .btn-format.active');
    const sportName = activeSport ? activeSport.textContent.trim().toLowerCase() : (selectedSportName || 'soccer');
    selectedSportName = sportName;

    const activeFormatBtn = document.querySelector('#matrix-format-container .btn-format.active');
    const formatText = activeFormatBtn ? activeFormatBtn.textContent.trim() : selectedFormatName;

    renderFormatButtons(sportName, formatText);
    renderBoard(sportName, selectedFormatName);
}

function selectSport(button, sportType) {
    document.querySelectorAll('.sport-selector .btn-format').forEach(btn => btn.classList.remove('active'));
    button.classList.add('active');
    selectedSportName = sportType;

    const sportCfg = SPORT_FORMATS[sportType];
    if (sportCfg && !sportCfg.options.includes(selectedFormatName)) {
        selectedFormatName = sportCfg.defaultFormat;
    }

    renderFormatButtons(sportType, selectedFormatName);
    renderBoard(sportType, selectedFormatName);

    fetch('/create-lineup/select-sport', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sport_type: sportType })
    });
}

function selectFormat(clickedButton, formatValue) {
    const parentSelector = clickedButton.closest('.format-selector');
    if (parentSelector) {
        parentSelector.querySelectorAll('.btn-format').forEach(btn => btn.classList.remove('active'));
    }
    clickedButton.classList.add('active');
    selectedFormatName = formatValue;

    renderBoard(selectedSportName, formatValue);

    fetch('/create-lineup/select-format', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ format_type: formatValue })
    });
}

function applyResponsiveTableStyles(table, container) {
    const width = window.innerWidth || document.documentElement.clientWidth || 1024;
    const isMobile = width < 640;
    const isDesktop = width >= 1280;

    if (container) {
        container.style.overflowX = "auto";
        container.style.padding = isMobile ? "10px" : isDesktop ? "18px" : "14px";
        container.style.borderRadius = "10px";
        container.style.border = "1px solid #e5e7eb";
        container.style.background = "#fff";
    }

    if (!table) return;
    table.style.width = "100%";
    table.style.minWidth = isMobile ? "100%" : "680px";
    table.style.borderCollapse = "collapse";
    table.style.tableLayout = isMobile ? "fixed" : "auto";

    const fontSize = isMobile ? "12px" : isDesktop ? "14px" : "13px";
    const cellPad = isMobile ? "10px 10px" : isDesktop ? "14px 18px" : "12px 14px";

    table.querySelectorAll("th, td").forEach((cell, idx) => {
        cell.style.fontSize = fontSize;
        cell.style.padding = cellPad;
        cell.style.lineHeight = isMobile ? "1.45" : "1.55";
        cell.style.textAlign = "left";
        cell.style.verticalAlign = "top";
        cell.style.overflowWrap = "anywhere";
        cell.style.wordBreak = "break-word";
        cell.style.whiteSpace = "normal";

        const isFirstCol = cell.cellIndex === 0;
        if (isFirstCol) {
            cell.style.width = isMobile ? "34%" : "26%";
            cell.style.minWidth = isMobile ? "0" : "190px";
            if (cell.tagName === "TD") {
                cell.style.fontWeight = "500";
                cell.style.color = "#1f2937";
            }
        } else if (cell.tagName === "TD") {
            cell.style.color = "#4b5563";
        }

        if (idx === 0 && isMobile) {
            table.style.minWidth = "0";
        }
    });
}

function normalizeTacticRow(row) {
    if (!row || typeof row !== "object") {
        return {
            Position: "",
            "Narrative Description Summary": "",
        };
    }

    const positionVal = row.Position ?? row.position ?? row.role ?? "";
    const summaryVal =
        row["Narrative Description Summary"] ??
        row.Description ??
        row.description ??
        row.summary ??
        "";

    return {
        Position: positionVal === null || positionVal === undefined ? "" : String(positionVal),
        "Narrative Description Summary":
            summaryVal === null || summaryVal === undefined
                ? ""
                : typeof summaryVal === "object"
                    ? JSON.stringify(summaryVal)
                    : String(summaryVal),
    };
}

function renderBlueprintStatus(container, message, isError = false) {
    container.replaceChildren();
    const span = document.createElement("span");
    span.style.display = "block";
    span.style.padding = "12px";
    span.style.fontStyle = isError ? "normal" : "italic";
    span.style.fontWeight = isError ? "600" : "400";
    span.style.color = isError ? "#c0392b" : "#666";
    span.textContent = String(message ?? "");
    container.appendChild(span);
}

function renderTacticsTable(container, tacticsList) {
    container.replaceChildren();

    if (!Array.isArray(tacticsList) || tacticsList.length === 0) {
        renderBlueprintStatus(container, "No configuration structure generated.", false);
        return;
    }

    const normalizedRows = tacticsList.map(normalizeTacticRow);
    const columns = ["Position", "Narrative Description Summary"];

    tacticsList.forEach((rawRow) => {
        if (rawRow && typeof rawRow === "object") {
            Object.keys(rawRow).forEach((key) => {
                if (
                    key !== "Position" &&
                    key !== "position" &&
                    key !== "role" &&
                    key !== "Narrative Description Summary" &&
                    key !== "Description" &&
                    key !== "description" &&
                    key !== "summary" &&
                    !columns.includes(key)
                ) {
                    columns.push(key);
                }
            });
        }
    });

    const table = document.createElement("table");
    table.className = "data-table blueprint-table";

    const thead = document.createElement("thead");
    const headerRow = document.createElement("tr");
    columns.forEach((col) => {
        const th = document.createElement("th");
        th.textContent = col;
        th.style.fontWeight = "600";
        th.style.color = "#111827";
        th.style.borderBottom = "1px solid #e5e7eb";
        headerRow.appendChild(th);
    });
    thead.appendChild(headerRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    normalizedRows.forEach((normRow, rowIdx) => {
        const rawRow = tacticsList[rowIdx] || {};
        const tr = document.createElement("tr");
        if (rowIdx < normalizedRows.length - 1) {
            tr.style.borderBottom = "1px solid #f1f5f9";
        }

        columns.forEach((col) => {
            const td = document.createElement("td");
            const val =
                col === "Position" || col === "Narrative Description Summary"
                    ? normRow[col]
                    : rawRow[col] === null || rawRow[col] === undefined
                        ? ""
                        : typeof rawRow[col] === "object"
                            ? JSON.stringify(rawRow[col])
                            : String(rawRow[col]);
            td.textContent = val;
            tr.appendChild(td);
        });

        tbody.appendChild(tr);
    });

    table.appendChild(tbody);
    container.appendChild(table);
    applyResponsiveTableStyles(table, container);
}

window.addEventListener("resize", () => {
    const responseAnchor = document.getElementById("response-anchor");
    if (!responseAnchor) return;
    const table = responseAnchor.querySelector("table.blueprint-table");
    if (table) {
        applyResponsiveTableStyles(table, responseAnchor);
    }
});

function getActiveBoardPlayers() {
    const activeSport = (typeof selectedSportName !== "undefined" && selectedSportName) || "soccer";
    const cfg = (typeof SPORT_FORMATS !== "undefined" && SPORT_FORMATS[activeSport]) || null;
    if (!cfg || !cfg.wrapperId) {
        return Array.isArray(currentPlayers) ? currentPlayers : [];
    }
    const wrapper = document.getElementById(cfg.wrapperId);
    if (wrapper && wrapper.style.display !== "none" && Array.isArray(currentPlayers)) {
        return currentPlayers;
    }
    return Array.isArray(currentPlayers) ? currentPlayers : [];
}

async function runTacticalPrompt() {
    const activeFormat = (typeof selectedFormatName !== "undefined" && selectedFormatName) || "";
    if (!activeFormat) {
        alert("Please choose a lineup layout format.");
        return;
    }

    const activeSport = (typeof selectedSportName !== "undefined" && selectedSportName) || "soccer";
    const runButton = document.getElementById("execute-btn");
    const spinner = document.getElementById("loading-spinner");
    const responseAnchor = document.getElementById("response-anchor");
    const boardPositionsCell = document.getElementById("board-positions-cell");

    if (runButton) runButton.disabled = true;
    if (spinner) spinner.style.display = "block";
    if (responseAnchor) {
        renderBlueprintStatus(responseAnchor, "Generating blueprint dataframe...", false);
    }

    const boardPlayersPayload = getActiveBoardPlayers();

    try {
        const response = await fetch("/create-lineup/generate-tactics", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            credentials: "same-origin",
            body: JSON.stringify({
                sport: activeSport,
                format_type: activeFormat,
                board_players: boardPlayersPayload,
            }),
        });

        const data = await response.json();

        if (!response.ok || !data || data.status !== "success") {
            const errMsg = (data && data.message) || `Request failed (${response.status})`;
            if (responseAnchor) {
                renderBlueprintStatus(responseAnchor, `Error: ${errMsg}`, true);
            }
            return;
        }

        if (boardPositionsCell && typeof data.board_summary_html === "string" && data.board_summary_html.trim()) {
            boardPositionsCell.innerHTML = data.board_summary_html;
        }

        if (responseAnchor) {
            renderTacticsTable(responseAnchor, data.tactics);
        }
    } catch (err) {
        console.error("Error running tactical prompt:", err);
        if (responseAnchor) {
            const msg = err && err.message ? err.message : String(err);
            renderBlueprintStatus(responseAnchor, `Error: ${msg}`, true);
        }
    } finally {
        if (spinner) spinner.style.display = "none";
        if (runButton) runButton.disabled = false;
    }
}
function clearBlueprintFrame() {
    fetch('/create-lineup/clear-blueprint', { method: 'POST' })
    .then(res => res.json())
    .then(data => {
        if (data.status === 'success') {
            document.getElementById('response-anchor').innerHTML = '<span style="color:#999; font-style: italic;">No configuration structure generated yet.</span>';
            const cell = document.getElementById('board-positions-cell');
            if (cell) cell.innerHTML = '<span style="color: #999; font-style: italic; font-weight: normal;">No board positions extracted yet.</span>';
        }
    });
}

document.addEventListener('DOMContentLoaded', () => {
    bindCanvasDrag('soccerPitchCanvas', 'soccer');
    bindCanvasDrag('volleyballCourtCanvas', 'volleyball');
    bindCanvasDrag('basketballCourtCanvas', 'basketball');
    autoSyncBoards();
});

window.addEventListener('load', autoSyncBoards);
setTimeout(autoSyncBoards, 50);
</script>
</body> 
</html>"""


ANALYTICS_PAGE_HTML = """<!DOCTYPE html> 
<html lang="en"> 
<head> 
<meta charset="UTF-8"> 
<meta name="viewport" content="width=device-width, initial-scale=1.0"> 
<title>Analytics & Reports</title> 
""" + SHARED_CSS + """ 
<style>
  :root {
    /* Core 4 EvalBricks Accent Colors & Shades */
    --eb-brick: #ea580c;
    --eb-brick-hover: #c2410c;
    --eb-brick-deep: #9a3412;
    --eb-brick-soft: rgba(234, 88, 12, 0.16);
    --eb-brick-tint: #fdba74;

    --eb-cobalt: #2563eb;
    --eb-cobalt-hover: #1d4ed8;
    --eb-cobalt-deep: #1e40af;
    --eb-cobalt-soft: rgba(37, 99, 235, 0.18);
    --eb-cobalt-tint: #93c5fd;

    --eb-amber: #f59e0b;
    --eb-amber-hover: #d97706;
    --eb-amber-deep: #b45309;
    --eb-amber-soft: rgba(245, 158, 11, 0.16);
    --eb-amber-tint: #fcd34d;

    --eb-emerald: #10b981;
    --eb-emerald-hover: #059669;
    --eb-emerald-deep: #047857;
    --eb-emerald-soft: rgba(16, 185, 129, 0.16);
    --eb-emerald-tint: #6ee7b7;

    /* Aliases mapped to the 4 core accents */
    --primary-color: var(--eb-cobalt);
    --primary-hover: var(--eb-cobalt-hover);
    --danger-color: var(--eb-brick);

    /* Dark Slate Surfaces & Text Neutrals */
    --dark-bg: #0b1120;
    --card-bg: #111827;
    --surface-elevated: #1e293b;
    --border-subtle: rgba(148, 163, 184, 0.18);
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
  }

  h1, h2, h3, h4 {
    margin-top: 0;
    color: #ffffff;
  }

  .section-box {
    background: var(--card-bg);
    color: var(--text-main);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 25px;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3);
  }

  .metric-banner {
    background: var(--surface-elevated);
    color: var(--text-main);
    border: 1px solid var(--border-subtle);
    border-top: 4px solid var(--eb-cobalt);
    padding: 20px;
    border-radius: 10px;
    margin-bottom: 25px;
    text-align: left;
  }

  .metric-banner button {
    width: 100%;
    margin-top: 10px;
    background: var(--eb-cobalt);
    color: #ffffff;
  }

  .metric-banner button:hover {
    background: var(--eb-cobalt-hover);
  }

  .btn-analytics-run {
    background: var(--eb-emerald) !important;
    color: #ffffff !important;
  }

  .btn-analytics-run:hover {
    background: var(--eb-emerald-hover) !important;
  }

  .btn-analytics-clear {
    background: var(--eb-brick) !important;
    color: #ffffff !important;
  }

  .btn-analytics-clear:hover {
    background: var(--eb-brick-hover) !important;
  }

  @media (min-width: 768px) {
    .metric-banner {
      display: flex;
      align-items: center;
      justify-content: space-between;
    }

    .metric-banner button {
      width: auto;
      margin-top: 0;
    }
  }

  .badge-alert {
    background: var(--eb-brick-soft);
    color: var(--eb-brick-tint);
    border: 1px solid var(--eb-brick);
    padding: 2px 6px;
    font-size: 10px;
    font-weight: bold;
    border-radius: 4px;
  }
</style>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.27.0/plotly.min.js"></script>
</head> 
<body> 
""" + SHARED_NAV + """
""" + SESSION_TOP_BAR_HTML + """
<div class="container">
    <h2>Analytics & Unified Data Reporting</h2>

    <div class="metric-banner">
        <div>
            <strong style="color: #ffffff;">Player-to-Position Evaluation System</strong>
            <p style="margin:5px 0 0 0; font-size:12px; color: var(--text-muted, #94a3b8);">Calculate Matching and Metrics.</p>
        </div>
        <div class="btn-group" style="margin: 0;">
            <form action="/analytics/compute-metrics" method="POST" style="display:inline-block; margin:0;">
                <button type="submit" class="btn-analytics-run">Initiate Analytics Processing</button>
            </form>
            <form action="/analytics/clear-metrics" method="POST" style="display:inline-block; margin:0;">
                <button type="submit" class="btn-analytics-clear">Clear Frame</button>
            </form>
        </div>
    </div>

    {% if position_rankings_json %}
    <script src="https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js"></script>

    <div class="section-box" style="border-left: 4px solid var(--eb-emerald, #10b981); background: var(--card-bg, #111827); border-radius: 12px; padding: 24px; box-shadow: 0 10px 25px rgba(0,0,0,0.35); text-align: left;">
        <!-- Header & Slide Controls -->
        <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 18px;">
            <div>
                <h3 style="color: #ffffff; margin: 0; font-size: 1.35rem;">🎯 Position Fit Intelligence Deck</h3>
                <p style="color: var(--text-muted, #94a3b8); margin: 4px 0 0 0; font-size: 0.9rem;">Sorted by Confidence Score per position • Filter candidates or export position slides</p>
            </div>
            <div style="display: flex; gap: 8px; align-items: center;">
                <button onclick="prevSlide()" style="padding: 8px 14px; border-radius: 8px; border: 1px solid rgba(148, 163, 184, 0.25); background: var(--surface-elevated, #1e293b); color: #f8fafc; cursor: pointer; font-weight: 600;">◀ Prev</button>
                <span id="slide-counter" style="font-size: 0.9rem; font-weight: 600; color: #e2e8f0; min-width: 70px; text-align: center;">1 / 1</span>
                <button onclick="nextSlide()" style="padding: 8px 14px; border-radius: 8px; border: 1px solid rgba(148, 163, 184, 0.25); background: var(--surface-elevated, #1e293b); color: #f8fafc; cursor: pointer; font-weight: 600;">Next ▶</button>
                <button onclick="exportCurrentSlide()" style="padding: 8px 16px; border-radius: 8px; border: none; background: var(--eb-emerald, #10b981); color: #ffffff; cursor: pointer; font-weight: 600;">📸 Export Position Slide</button>
            </div>
        </div>

        <!-- Position Pill Selector -->
        <div id="position-pills" style="display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px;"></div>

        <!-- Filter Bar -->
        <div style="display: flex; flex-wrap: wrap; gap: 14px; align-items: center; background: var(--surface-elevated, #1e293b); padding: 12px 16px; border-radius: 10px; margin-bottom: 20px; border: 1px solid rgba(148, 163, 184, 0.18);">
            <input type="text" id="player-search" placeholder="🔍 Filter by Player (e.g., Player 20)..." oninput="renderSlide()"
                   style="flex: 1; min-width: 200px; padding: 8px 12px; border-radius: 8px; border: 1px solid rgba(148, 163, 184, 0.28); background: #0f172a; color: #f8fafc; font-size: 0.92rem;">

            <div style="display: flex; align-items: center; gap: 10px;">
                <label for="min-score-slider" style="font-size: 0.9rem; font-weight: 600; color: #e2e8f0;">Min Confidence:</label>
                <input type="range" id="min-score-slider" min="0.50" max="0.90" step="0.01" value="0.65" oninput="updateScoreLabel(); renderSlide();">
                <span id="min-score-val" style="font-weight: 700; color: #6ee7b7; min-width: 45px;">0.65</span>
            </div>

            <label style="font-size: 0.9rem; color: #fcd34d; display: flex; align-items: center; gap: 6px; cursor: pointer;">
                <input type="checkbox" id="top-n-toggle" onchange="renderSlide()"> Top 10 Only
            </label>
        </div>

        <!-- Exportable Position Slide Canvas -->
        <div id="position-slide-card" style="background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: #f8fafc; border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 14px; padding: 28px; box-shadow: 0 10px 25px rgba(0, 0, 0, 0.35);">
            <div style="display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 1px solid rgba(255,255,255,0.12); padding-bottom: 16px; margin-bottom: 20px;">
                <div>
                    <span style="text-transform: uppercase; letter-spacing: 1.5px; font-size: 0.75rem; color: #93c5fd; font-weight: 700;">Position Depth Chart</span>
                    <h2 id="slide-position-title" style="margin: 4px 0 0 0; font-size: 1.65rem; color: #ffffff;">Position Name</h2>
                </div>
                <div style="text-align: right;">
                    <span id="slide-candidate-count" style="background: rgba(37, 99, 235, 0.22); color: #93c5fd; border: 1px solid rgba(96, 165, 250, 0.4); padding: 6px 12px; border-radius: 20px; font-size: 0.85rem; font-weight: 600;">0 Candidates</span>
                </div>
            </div>

            <!-- Ranked Candidate Bars -->
            <div id="slide-rankings-list" style="display: flex; flex-direction: column; gap: 10px; max-height: 540px; overflow-y: auto; padding-right: 6px;"></div>
        </div>
    </div>

    <script>
        const positionRankings = {{ position_rankings_json|safe }};
        const positions = Object.keys(positionRankings);
        let currentSlideIdx = 0;

        function updateScoreLabel() {
            document.getElementById('min-score-val').textContent = parseFloat(document.getElementById('min-score-slider').value).toFixed(2);
        }

        function renderPills() {
            const pillContainer = document.getElementById('position-pills');
            if (!pillContainer) return;
            pillContainer.innerHTML = '';
            positions.forEach((pos, idx) => {
                const btn = document.createElement('button');
                btn.type = 'button';
                btn.textContent = pos;
                const isActive = idx === currentSlideIdx;
                btn.style.cssText = `
                    padding: 6px 14px;
                    border-radius: 20px;
                    font-size: 0.85rem;
                    font-weight: 600;
                    cursor: pointer;
                    transition: all 0.15s;
                    flex: 0 0 auto;
                    min-width: auto;
                    border: 1px solid ${isActive ? '#2563eb' : 'rgba(148, 163, 184, 0.28)'};
                    background: ${isActive ? '#2563eb' : '#1e293b'};
                    color: ${isActive ? '#ffffff' : '#93c5fd'};
                `;
                btn.onclick = () => {
                    currentSlideIdx = idx;
                    renderPills();
                    renderSlide();
                };
                pillContainer.appendChild(btn);
            });
        }

        function renderSlide() {
            if (!positions.length) return;
            const pos = positions[currentSlideIdx];
            const query = document.getElementById('player-search').value.trim().toLowerCase();
            const minScore = parseFloat(document.getElementById('min-score-slider').value);
            const topOnly = document.getElementById('top-n-toggle').checked;

            document.getElementById('slide-position-title').textContent = pos;
            document.getElementById('slide-counter').textContent = `${currentSlideIdx + 1} / ${positions.length}`;

            // Ensure sorted descending by confidence score
            let candidates = [...positionRankings[pos]].sort((a, b) => b.score - a.score);

            // Apply filters
            candidates = candidates.filter(c =>
                c.score >= minScore &&
                (!query || c.player.toLowerCase().includes(query))
            );
            if (topOnly) candidates = candidates.slice(0, 10);

            document.getElementById('slide-candidate-count').textContent = `${candidates.length} Matching Players`;

            const listEl = document.getElementById('slide-rankings-list');
            listEl.innerHTML = '';

            if (!candidates.length) {
                listEl.innerHTML = `<div style="text-align:center; padding: 32px; color: #94a3b8;">No players match the current filter threshold.</div>`;
                return;
            }

            candidates.forEach((item, rankIdx) => {
                const pct = Math.min(100, Math.max(0, (item.score * 100))).toFixed(1);
                const tierColor = item.score >= 0.80 ? '#10b981' : (item.score >= 0.75 ? '#2563eb' : '#f59e0b');
                const row = document.createElement('div');
                row.style.cssText = `
                    display: grid; grid-template-columns: 42px 160px 1fr 75px; align-items: center; gap: 12px;
                    background: rgba(255, 255, 255, 0.05); padding: 10px 14px; border-radius: 10px;
                    border-left: 4px solid ${tierColor};
                `;
                row.innerHTML = `
                    <span style="font-weight: 800; color: ${tierColor}; font-size: 0.95rem;">#${rankIdx + 1}</span>
                    <span style="font-weight: 600; color: #f1f5f9; font-size: 0.95rem;">${item.player}</span>
                    <div style="background: rgba(255,255,255,0.1); height: 10px; border-radius: 999px; overflow: hidden;">
                        <div style="width: ${pct}%; height: 100%; background: ${tierColor}; border-radius: 999px;"></div>
                    </div>
                    <span style="font-family: monospace; font-weight: 700; font-size: 0.95rem; text-align: right; color: #ffffff;">${item.score.toFixed(4)}</span>
                `;
                listEl.appendChild(row);
            });
        }

        function prevSlide() {
            currentSlideIdx = (currentSlideIdx - 1 + positions.length) % positions.length;
            renderPills();
            renderSlide();
        }

        function nextSlide() {
            currentSlideIdx = (currentSlideIdx + 1) % positions.length;
            renderPills();
            renderSlide();
        }

        function exportCurrentSlide() {
            const card = document.getElementById('position-slide-card');
            const posName = positions[currentSlideIdx].replace(/[^a-z0-9]/gi, '_').toLowerCase();
            html2canvas(card, { scale: 2, backgroundColor: '#0f172a' }).then(canvas => {
                const link = document.createElement('a');
                link.download = `position_slide_${posName}.png`;
                link.href = canvas.toDataURL('image/png');
                link.click();
            });
        }

        renderPills();
        renderSlide();
    </script>
    {% endif %}


        
    {% if barchart_data_json %} 
    <div class="section-box" style="border-left: 4px solid #17a2b8;"> 
        <h3 style="color:#17a2b8;">📈 Top 3 Candidate Comparisons</h3> 
        <div class="responsive-grid" id="bar-charts-container"></div> 
        <script> 
            const barchartData = {{ barchart_data_json|safe }}; 
            const container = document.getElementById('bar-charts-container'); 
            barchartData.forEach((data, index) => {
                const card = document.createElement('div'); 
                card.className = 'plot-card'; 
                card.innerHTML = ` 
                    <h4>Top Fits: ${data.position}</h4> 
                    <div class="chart-container"> 
                        <canvas id="chart-${index}"></canvas> 
                    </div> 
                `; 
                container.appendChild(card); 
                
                const ctx = document.getElementById(`chart-${index}`).getContext('2d'); 
                new Chart(ctx, {
                    type: 'bar', 
                    data: {
                        labels: data.players, 
                        datasets: [{
                            label: 'Confidence Score', 
                            data: data.scores, 
                            backgroundColor: '#17a2b8', 
                            borderColor: '#117a8b', 
                            borderWidth: 1 
                        }] 
                    }, 
                    options: {
                        responsive: true, 
                        maintainAspectRatio: false, 
                        scales: { y: { beginAtZero: true, max: 1.0 } }, 
                        plugins: { legend: { display: false } } 
                    } 
                }); 
            }); 
        </script> 
    </div> 
    {% endif %} 
     

    {% if sankey_json %}
    <div class="section-box" style="border-left: 4px solid #17a2b8; height: auto; overflow: visible; margin-bottom: 24px;">
        <h3 style="color:#17a2b8;">🌊 Player-to-Position Flow Sankey</h3>
        <div id="sankey-drilldown-toolbar" style="display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 12px;">
            <button
                type="button"
                id="reset-sankey-btn"
                onclick="resetSankeyDrillDown()"
                style="display: none; padding: 6px 12px; border-radius: 6px; border: 1px solid #cbd5e1; background: #f8fafc; color: #0f172a; font-weight: 600; cursor: pointer;"
            >
                ↺ Reset Sankey View
            </button>
            <span id="sankey-drilldown-status" style="font-size: 13px; color: #475569;">
                Click a player node or flow on the Sankey chart to drill down to that player.
            </span>
        </div>
        <div id="sankey-chart-container" style="width: 100%; height: auto; min-height: 950px;"></div>
        <script>
            (function () {
                const plotId = "sankey-chart-container";
                const sankeyPayload = {{ sankey_json|safe }};
    
                function deepClone(obj) {
                    return JSON.parse(JSON.stringify(obj));
                }
    
                const fullTraces = deepClone(sankeyPayload.data || []);
                const fullLayout = deepClone(sankeyPayload.layout || {});
                let activePlayerIndex = null;
                let activePlayerLabel = null;
    
                function getLabels(trace) {
                    if (!trace) return [];
                    if (trace.node && Array.isArray(trace.node.label)) return trace.node.label;
                    if (Array.isArray(trace.label)) return trace.label;
                    return [];
                }
    
                function updateToolbar() {
                    const btn = document.getElementById("reset-sankey-btn");
                    const status = document.getElementById("sankey-drilldown-status");
                    if (btn) {
                        btn.style.display = activePlayerIndex !== null ? "inline-flex" : "none";
                    }
                    if (status) {
                        status.textContent = activePlayerIndex !== null
                            ? `Drilled down to ${activePlayerLabel} — click "Reset Sankey View" to restore all players.`
                            : "Click a player node or flow on the Sankey chart to drill down to that player.";
                    }
                }
    
                function buildFilteredTraces(playerIdx) {
                    return fullTraces.map((trace) => {
                        if (!trace || trace.type !== "sankey" || !trace.link) {
                            return deepClone(trace);
                        }
    
                        const cloned = deepClone(trace);
                        const labels = getLabels(fullTraces.find((t) => t && t.type === "sankey") || trace);
                        const sources = cloned.link.source || [];
                        const targets = cloned.link.target || [];
    
                        const keptLinkIndices = [];
                        for (let i = 0; i < sources.length; i++) {
                            if (sources[i] === playerIdx || targets[i] === playerIdx) {
                                keptLinkIndices.push(i);
                            }
                        }
    
                        const usedNodeIndices = new Set();
                        keptLinkIndices.forEach((idx) => {
                            usedNodeIndices.add(sources[idx]);
                            usedNodeIndices.add(targets[idx]);
                        });
    
                        const sortedNodes = Array.from(usedNodeIndices).sort((a, b) => a - b);
                        const indexMap = new Map(sortedNodes.map((oldIdx, newIdx) => [oldIdx, newIdx]));
    
                        const filteredLabels = sortedNodes.map((idx) => labels[idx]);
                        cloned.label = filteredLabels;
                        cloned.node = {
                            ...(cloned.node || {}),
                            label: filteredLabels,
                            ...(Array.isArray(cloned.node && cloned.node.color)
                                ? { color: sortedNodes.map((idx) => cloned.node.color[idx]) }
                                : {}),
                            ...(Array.isArray(cloned.node && cloned.node.customdata)
                                ? { customdata: sortedNodes.map((idx) => cloned.node.customdata[idx]) }
                                : {}),
                        };
    
                        cloned.link = {
                            ...cloned.link,
                            source: keptLinkIndices.map((i) => indexMap.get(sources[i])),
                            target: keptLinkIndices.map((i) => indexMap.get(targets[i])),
                            value: keptLinkIndices.map((i) => (cloned.link.value || [])[i]),
                            ...(Array.isArray(cloned.link.color)
                                ? { color: keptLinkIndices.map((i) => cloned.link.color[i]) }
                                : {}),
                            ...(Array.isArray(cloned.link.customdata)
                                ? { customdata: keptLinkIndices.map((i) => cloned.link.customdata[i]) }
                                : {}),
                        };
    
                        return cloned;
                    });
                }
    
                function applyPlayerDrillDown(playerIdx) {
                    const baseTrace = fullTraces.find((t) => t && t.type === "sankey");
                    const labels = getLabels(baseTrace);
                    if (typeof playerIdx !== "number" || playerIdx < 0 || playerIdx >= labels.length) {
                        return;
                    }
    
                    activePlayerIndex = playerIdx;
                    activePlayerLabel = labels[playerIdx] || `Player ${playerIdx + 1}`;
                    updateToolbar();
    
                    Plotly.react(plotId, buildFilteredTraces(playerIdx), deepClone(fullLayout), { responsive: true });
                }
    
                window.resetSankeyDrillDown = function resetSankeyDrillDown() {
                    activePlayerIndex = null;
                    activePlayerLabel = null;
                    updateToolbar();
                    Plotly.react(plotId, deepClone(fullTraces), deepClone(fullLayout), { responsive: true });
                };
    
                function attachClickListener() {
                    const plotEl = document.getElementById(plotId);
                    if (!plotEl || typeof plotEl.on !== "function") return;
    
                    plotEl.on("plotly_click", (eventData) => {
                        if (!eventData || !Array.isArray(eventData.points) || !eventData.points.length) return;
                        const pt = eventData.points[0];
                        const baseTrace = fullTraces.find((t) => t && t.type === "sankey");
                        const labels = getLabels(baseTrace);
    
                        // Node click vs link click
                        if (typeof pt.pointNumber === "number" && !pt.source) {
                            const clickedNodeIdx =
                                activePlayerIndex !== null
                                    ? (() => {
                                          const filteredTrace = buildFilteredTraces(activePlayerIndex).find(
                                              (t) => t && t.type === "sankey"
                                          );
                                          const filteredLabels = getLabels(filteredTrace);
                                          const clickedLabel = filteredLabels[pt.pointNumber];
                                          return labels.indexOf(clickedLabel);
                                      })()
                                    : pt.pointNumber;
    
                            if (clickedNodeIdx >= 0 && /player/i.test(String(labels[clickedNodeIdx] || ""))) {
                                applyPlayerDrillDown(clickedNodeIdx);
                            }
                        } else if (pt.source && typeof pt.source.pointNumber === "number") {
                            const srcLabel = pt.source.label || labels[pt.source.pointNumber];
                            const tgtLabel = pt.target && (pt.target.label || labels[pt.target.pointNumber]);
                            const matchedLabel = /player/i.test(String(srcLabel || ""))
                                ? srcLabel
                                : /player/i.test(String(tgtLabel || ""))
                                    ? tgtLabel
                                    : null;
                            if (matchedLabel) {
                                const origIdx = labels.indexOf(matchedLabel);
                                if (origIdx >= 0) applyPlayerDrillDown(origIdx);
                            }
                        }
                    });
                }
    
                Plotly.newPlot(plotId, deepClone(fullTraces), deepClone(fullLayout), { responsive: true }).then(() => {
                    attachClickListener();
                    updateToolbar();
                });
            })();
        </script>
    </div>
    {% endif %}

    
    {% if wordcloud_data %} 
    <div class="section-box" style="border-left: 4px solid #9467bd;"> 
        <h3 style="color:#9467bd;">📊 High-Speed Data Visualizations</h3> 
        <div class="responsive-grid"> 
            {% for wc in wordcloud_data %} 
            <div class="plot-card"> 
                <h4>Word Cloud for {{ wc.player }}</h4> 
                <img src="data:image/png;base64,{{ wc.img }}" alt="Word Cloud for {{ wc.player }}"> 
            </div> 
            {% endfor %} 
        </div> 
    </div> 
    {% endif %} 
    
    <div class="section-box" style="border-left: 4px solid var(--eb-brick-tint);"> 
        <h3>1. Live Voice Stream Ingestion (Raw Logs)</h3> 
        <div class="table-wrap"> 
            {% if raw_table %} 
                {{ raw_table|safe }} 
            {% else %} 
                <span style="color:#999; font-style:italic;">No active voice capture rows cached.</span> 
            {% endif %} 
        </div> 
    </div> 
    
    <div class="section-box" style="border-left: 4px solid var(--eb-cobalt);"> 
        <h3>2. Exploded Roster Logs {% if was_overridden %}<span class="badge-alert">Testing Override Active</span>{% endif %}</h3> 
        <div class="table-wrap"> 
            {% if processed_table %} 
                {{ processed_table|safe }} 
            {% else %} 
                <span style="color:#999; font-style:italic;">No entity layers parsed out yet.</span> 
            {% endif %} 
        </div> 
    </div> 
    
    <div class="section-box" style="border-left: 4px solid var(--eb-cobalt-soft);"> 
        <h3>3. Ingested External Metrics Spreadsheet</h3> 
        <div class="table-wrap"> 
            {% if uploaded_table %} 
                {{ uploaded_table|safe }} 
            {% else %} 
                <span style="color:#999; font-style:italic;">No metrics spreadsheets ingested yet.</span> 
            {% endif %} 
        </div> 
    </div> 
    
    <div class="section-box" style="border-left: 4px solid #ffc107;"> 
        <h3>4. Generated Tactical Blueprint Frame</h3> 
        <div class="table-wrap"> 
            {% if blueprint_table %} 
                {{ blueprint_table|safe }} 
            {% else %} 
                <span style="color:#999; font-style:italic;">No tactical lineup configurations compiled yet.</span> 
            {% endif %} 
        </div> 
    </div> 
</div> 
</body> 
</html>"""


# =====================================================================
# # SECTION 2: UTILITIES & VECTOR EMBEDDINGS ENGINES                        #
# =====================================================================

def get_mistral_embeddings(texts):
    if not texts:
        return []
    url = "https://api.mistral.ai/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    # Ensure every item is a non-empty string
    cleaned_texts = [str(t).strip() if pd.notna(t) and str(t).strip() else " " for t in texts]
    payload = {
        "model": "mistral-embed",
        "input": cleaned_texts
    }
    for attempt in range(3):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            data = response.json().get("data", [])
            # Sort by index to guarantee exact row alignment
            data_sorted = sorted(data, key=lambda x: x["index"])
            return [item["embedding"] for item in data_sorted]
        except Exception as e:
            print(f"Mistral batch embedding attempt {attempt + 1} failed: {e}")
            time.sleep(1 + attempt)
    return [[0.0] * 1024 for _ in cleaned_texts]




def fix_misspelled_position_header(df):
    target = "position"
    best_col = None
    max_matches = 0
    for col in df.columns:
        col_str = str(col).lower().strip()
        if col_str == target:
            return df
        matches = sum(1 for char in target if char in col_str)
        if matches > max_matches and len(col_str) >= 4:
            max_matches = matches
            best_col = col
    if best_col is not None and max_matches >= 5:
        df.rename(columns={best_col: "Position"}, inplace=True)
    return df


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
