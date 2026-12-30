# Copyright (c) [2026] [Eleonora Panini - UniMoRe]. All rights reserved.
# This code is for portfolio purposes only and may not be copied, 
# distributed, or reused without written permission.
import os
import json
from functools import lru_cache
import pandas as pd
from dotenv import load_dotenv
from fastapi import Request
from groq import Groq
#from ipywidgets import interact, FloatSlider
import nicegui
from nicegui import ui, app, run , client
#from nicegui_toolkit import inject_layout_tool
import asyncio           
import logging
from huggingface_hub import HfApi, hf_hub_download
import io
from io import BytesIO
import json
import re
import uuid
import base64
import datetime
import threading
import random
from fractions import Fraction
from math import isfinite
#inject_layout_tool()
import numpy as np
import matplotlib.pyplot as plt
#from google import types
import sys
import asyncio
import csv
DATASET_REPO_ID = "CosmoEduLab/Cosmo_login" 
DATASET_FILENAME = "app_data.json"
LOCAL_DATA_FILE = "app_data.json"
_rho_rs_cache = {}
_cluster_calc_cache = {}

load_dotenv()

MODULES_LOCKED = True

def are_advanced_modules_locked() -> bool:
    """Restituisce True per gli studenti quando MODULES_LOCKED=True;
    per l'admin rispetta la scelta fatta al login (o dal toggle in Home)."""
    if not MODULES_LOCKED:
        return False
    try:
        is_admin = (app.storage.user.get('name') or '').lower() == 'admin'
        if is_admin and app.storage.user.get('admin_unlock_m34', False):
            return False
    except Exception:
        pass
    return True

    
@app.get('/.well-known/appspecific/com.chrome.devtools.json')
async def chrome_devtools_stub():
    return {}

logging.getLogger("nicegui").setLevel(logging.ERROR)
client.Client.DEFAULT_JS_TIMEOUT = 3600

def fig_to_base64(fig):
    """Converts a matplotlib figure to a base64 encoded string."""
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig) 
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('utf-8')


HF_TOKEN = os.getenv("HF_TOKEN")



_data_lock = threading.Lock()

_local_generator = None
_local_lock = threading.Lock()
#LOCAL_MODEL_NAME = "google/flan-t5-large"

#HUGGINGFACE_MODEL = "tiiuae/falcon-7b-instruct"

GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ADMIN_RESET_CODE = os.getenv("ADMIN_RESET_CODE", "CosmoAdmin2026")

DATA_FILE = 'app_data.json'

app_data = {'users': {}, 'reflection_log': [], 'ai_chat_log': [], 'research_log': []}

if getattr(sys, 'frozen', False):
    ASSET_DIR = sys._MEIPASS
    # Cartella SEMPRE scrivibile su qualsiasi Windows (anche PC scolastici senza admin)
    USER_DIR = os.path.join(
        os.environ.get('LOCALAPPDATA', os.path.expanduser('~')),
        'Cosmo-Edu-Lab'
    )
    os.makedirs(USER_DIR, exist_ok=True)
else:
    ASSET_DIR = os.path.dirname(os.path.abspath(__file__))
    USER_DIR = ASSET_DIR

BASE_DIR = ASSET_DIR 


DATA_DIR = os.path.join(ASSET_DIR, "data")
dataset_path = os.path.join(ASSET_DIR, 'dataset')
GALAXY_DATA_PATH = os.path.join(ASSET_DIR, "galaxy_data")
GALAXY_IMG_PATH = os.path.join(ASSET_DIR, "galaxy_img")
GALAXY_TABLES_PATH = os.path.join(ASSET_DIR, "galaxy_tables")
CLUSTER_DATA_PATH = os.path.join(ASSET_DIR, "cluster_data")
CLUSTER_IMG_PATH = os.path.join(ASSET_DIR, "cluster_img")
CLUSTER_TABLES_PATH = os.path.join(ASSET_DIR, "cluster_tables")
GALAXY_SPECTRA_PATH = os.path.join(ASSET_DIR, "galaxy_spectra/csv_converted")
GALAXY_LINE_PATH = os.path.join(ASSET_DIR, "galaxy_spectra/lambda_obs")
PLANETS_IMG_PATH = os.path.join(ASSET_DIR, "planet_image")
GAL_SDSS_PATH = os.path.join(DATA_DIR, "SDSS_30.csv")
STAR_GAIA_PATH = os.path.join(DATA_DIR, "Gaia_20000.csv")
MIST_PATH = os.path.join(ASSET_DIR, "iso_fe0.01")
SDSS_MORPHO_PATH = os.path.join(DATA_DIR, "sdss_gal_morfo.txt")


SUBMISSIONS_PATH = os.path.join(USER_DIR, "student_submissions")
if not os.path.exists(SUBMISSIONS_PATH):
    os.makedirs(SUBMISSIONS_PATH, exist_ok=True)

LOCAL_DATA_FILE = os.path.join(USER_DIR, 'app_data.json')

DATA_FILE = LOCAL_DATA_FILE
RESEARCH_CSV_FILE = os.path.join(USER_DIR, 'research_log.csv')
_cloud_sync_timer = None

import socket

def _get_machine_id() -> str:
    if os.getenv("SPACE_ID"):
        return "hf_space"
    mid_file = os.path.join(USER_DIR, 'machine_id.txt')
    if os.path.exists(mid_file):
        try:
            val = open(mid_file, 'r', encoding='utf-8').read().strip()
            if val:
                return val
        except Exception:
            pass
    host = re.sub(r'[^A-Za-z0-9_-]', '', socket.gethostname() or 'pc')[:16]
    mid = f"{host}_{uuid.uuid4().hex[:6]}"
    try:
        with open(mid_file, 'w', encoding='utf-8') as f:
            f.write(mid)
    except Exception:
        pass
    return mid

MACHINE_ID = _get_machine_id()
LOCAL_NODE_LOG_FILE = os.path.join(USER_DIR, f'node_log_{MACHINE_ID}.json')
MERGED_CSV_FILE = os.path.join(USER_DIR, 'cosmo_all_research_logs.csv')
MERGED_JSON_FILE = os.path.join(USER_DIR, 'cosmo_all_research_data.json')
HF_SYNC_CACHE_DIR = os.path.join(USER_DIR, '.hf_sync_cache')
os.makedirs(HF_SYNC_CACHE_DIR, exist_ok=True)
_dirty_users = set()

def mark_user_dirty(username: str):
    if username:
        with _data_lock:
            _dirty_users.add(username)

def sync_users_from_cloud():
    """Aggiorna la lista utenti dal Cloud senza perdere gli eventi locali."""
    if not HF_TOKEN:
        return
    try:
        remote_path = hf_hub_download(
            repo_id=DATASET_REPO_ID,
            filename=DATASET_FILENAME,
            repo_type="dataset",
            token=HF_TOKEN,
            local_dir=HF_SYNC_CACHE_DIR,
        )
        with open(remote_path, 'r', encoding='utf-8') as f:
            remote_data = json.load(f)
        with _data_lock:
            merged_users = dict(remote_data.get('users', {}))
            for u in _dirty_users:
                if u in app_data.get('users', {}):
                    merged_users[u] = app_data['users'][u]
            app_data['users'] = merged_users
    except Exception as e:
        print(f"⚠️ User sync skipped: {e}")

def load_data():
    global app_data

    if HF_TOKEN:
        try:
            print("☁️ Attempting to download data from Cloud...", end=" ")
            file_path = hf_hub_download(
                repo_id=DATASET_REPO_ID,
                filename=DATASET_FILENAME,
                repo_type="dataset",
                token=HF_TOKEN,
                local_dir=USER_DIR,
            )
            with open(file_path, 'r', encoding='utf-8') as f:
                downloaded_data = json.load(f)
                app_data.clear()
                app_data.update(downloaded_data)
                app_data.setdefault('users', {})
                app_data.setdefault('reflection_log', [])
                app_data.setdefault('ai_chat_log', [])
                app_data.setdefault('research_log', [])
            print("✅ Success!")
            return
        except Exception as e:
            print(f"⚠️ Cloud failed ({e}). Falling back to local.")

    if os.path.exists(LOCAL_DATA_FILE):
        try:
            with open(LOCAL_DATA_FILE, 'r', encoding='utf-8') as f:
                local_data = json.load(f)
                app_data.clear()
                app_data.update(local_data)
                app_data.setdefault('users', {})
                app_data.setdefault('reflection_log', [])
                app_data.setdefault('ai_chat_log', [])
                app_data.setdefault('research_log', [])
            print("🏠 Data loaded from local disk.")
        except Exception as e:
            print(f"❌ Error loading local data: {e}")


def _write_local_files():
    with _data_lock:
        try:
            with open(LOCAL_DATA_FILE, 'w', encoding='utf-8') as f:
                json.dump(app_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"❌ Error saving local data: {e}")

        try:
            rows = app_data.get('research_log', [])
            fieldnames = ['timestamp', 'user', 'session_id', 'module', 'tab', 'event_type', 'object', 'details_json']
            with open(RESEARCH_CSV_FILE, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for r in rows:
                    writer.writerow({
                        'timestamp': r.get('timestamp', ''),
                        'user': r.get('user', ''),
                        'session_id': r.get('session_id', ''),
                        'module': r.get('module', ''),
                        'tab': r.get('tab', ''),
                        'event_type': r.get('event_type', ''),
                        'object': r.get('object', ''),
                        'details_json': json.dumps(r.get('details', {}), ensure_ascii=False),
                    })
        except Exception as e:
            print(f"❌ Error saving local CSV: {e}")


def _upload_to_cloud_now():
    if not HF_TOKEN:
        return
    try:
        api = HfApi(token=HF_TOKEN)

        # 1. Carica il log dedicato di QUESTO PC/server dentro logs/ (mai sovrascritture tra PC!)
        with _data_lock:
            node_events = list(app_data.get('research_log', []))
            with open(LOCAL_NODE_LOG_FILE, 'w', encoding='utf-8') as f:
                json.dump({
                    'machine_id': MACHINE_ID,
                    'updated_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'research_log': node_events,
                    'ai_chat_log': list(app_data.get('ai_chat_log', [])),
                }, f, ensure_ascii=False, indent=2)

        api.upload_file(
            path_or_fileobj=LOCAL_NODE_LOG_FILE,
            path_in_repo=f"logs/node_log_{MACHINE_ID}.json",
            repo_id=DATASET_REPO_ID,
            repo_type="dataset",
            commit_message=f"Sync node log {MACHINE_ID} {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )

        # 2. Merge sicuro di users e reflection_log prima di salvare app_data.json
        try:
            remote_path = hf_hub_download(
                repo_id=DATASET_REPO_ID,
                filename=DATASET_FILENAME,
                repo_type="dataset",
                token=HF_TOKEN,
                local_dir=HF_SYNC_CACHE_DIR,
            )
            with open(remote_path, 'r', encoding='utf-8') as f:
                remote_data = json.load(f)
            with _data_lock:
                merged_users = dict(remote_data.get('users', {}))
                for u in list(_dirty_users):
                    if u in app_data.get('users', {}):
                        merged_users[u] = app_data['users'][u]
                for u, pw in app_data.get('users', {}).items():
                    if u not in merged_users:
                        merged_users[u] = pw
                app_data['users'] = merged_users
                _dirty_users.clear()

                seen_ref = set(remote_data.get('reflection_log', []))
                merged_ref = list(remote_data.get('reflection_log', []))
                for item in app_data.get('reflection_log', []):
                    if item not in seen_ref:
                        merged_ref.append(item)
                        seen_ref.add(item)
                app_data['reflection_log'] = merged_ref
            _write_local_files()
        except Exception:
            pass

        api.upload_file(
            path_or_fileobj=LOCAL_DATA_FILE,
            path_in_repo=DATASET_FILENAME,
            repo_id=DATASET_REPO_ID,
            repo_type="dataset",
            commit_message=f"Sync app_data {MACHINE_ID} {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        print(f"☁️ Synced node {MACHINE_ID} + app_data with Cloud.")
    except Exception as e:
        print(f"⚠️ Cloud sync error: {e}")


def collect_all_research_events() -> list:
    """Raccoglie e fonde i log di TUTTI i PC locali + HF Space dal dataset Cloud."""
    all_events = []
    seen_keys = set()

    def _add_events(events_list, source_machine):
        for r in events_list or []:
            key = (
                r.get('timestamp', ''),
                r.get('user', ''),
                r.get('session_id', ''),
                r.get('event_type', ''),
                r.get('module', ''),
                r.get('tab', ''),
                r.get('object', ''),
                json.dumps(r.get('details', {}), sort_keys=True, ensure_ascii=False),
            )
            if key not in seen_keys:
                seen_keys.add(key)
                row = dict(r)
                row.setdefault('machine_id', source_machine)
                all_events.append(row)

    # 1. Eventi locali correnti
    with _data_lock:
        _add_events(app_data.get('research_log', []), MACHINE_ID)

    # 2. Scarica tutti i file logs/node_log_*.json dal dataset Hugging Face
    if HF_TOKEN:
        try:
            api = HfApi(token=HF_TOKEN)
            remote_files = api.list_repo_files(repo_id=DATASET_REPO_ID, repo_type="dataset")
            log_files = [f for f in remote_files if f.startswith("logs/node_log_") and f.endswith(".json")]
            for rf in log_files:
                try:
                    p = hf_hub_download(
                        repo_id=DATASET_REPO_ID,
                        filename=rf,
                        repo_type="dataset",
                        token=HF_TOKEN,
                        local_dir=HF_SYNC_CACHE_DIR,
                    )
                    with open(p, 'r', encoding='utf-8') as f:
                        payload = json.load(f)
                    _add_events(payload.get('research_log', []), payload.get('machine_id', rf))
                except Exception as inner_e:
                    print(f"⚠️ Could not read {rf}: {inner_e}")
        except Exception as e:
            print(f"⚠️ Cloud log merge error: {e}")

    all_events.sort(key=lambda x: x.get('timestamp', ''))
    return all_events


def build_merged_research_csv() -> tuple[str, int]:
    """Crea un unico CSV tabellare con i log fusi di tutti i PC e restituisce (percorso, numero_eventi)."""
    events = collect_all_research_events()
    fieldnames = ['timestamp', 'machine_id', 'user', 'session_id', 'module', 'tab', 'event_type', 'object', 'details_json']
    with open(MERGED_CSV_FILE, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in events:
            writer.writerow({
                'timestamp': r.get('timestamp', ''),
                'machine_id': r.get('machine_id', ''),
                'user': r.get('user', ''),
                'session_id': r.get('session_id', ''),
                'module': r.get('module', ''),
                'tab': r.get('tab', ''),
                'event_type': r.get('event_type', ''),
                'object': r.get('object', ''),
                'details_json': json.dumps(r.get('details', {}), ensure_ascii=False),
            })
    return MERGED_CSV_FILE, len(events)


def build_merged_research_json() -> tuple[str, int, int]:
    """Crea un unico JSON con eventi fusi di tutti i PC, chat AI e riflessioni."""
    events = collect_all_research_events()
    ai_chats = []
    seen_ai = set()
    def _add_ai(items, source_machine):
        for c in items or []:
            k = (c.get('timestamp', ''), c.get('user', ''), c.get('question', ''))
            if k not in seen_ai:
                seen_ai.add(k)
                row = dict(c)
                row.setdefault('machine_id', source_machine)
                ai_chats.append(row)
    with _data_lock:
        _add_ai(app_data.get('ai_chat_log', []), MACHINE_ID)
    if HF_TOKEN:
        try:
            api = HfApi(token=HF_TOKEN)
            remote_files = api.list_repo_files(repo_id=DATASET_REPO_ID, repo_type="dataset")
            for rf in remote_files:
                if rf.startswith("logs/node_log_") and rf.endswith(".json"):
                    try:
                        p = hf_hub_download(
                            repo_id=DATASET_REPO_ID, filename=rf, repo_type="dataset",
                            token=HF_TOKEN, local_dir=HF_SYNC_CACHE_DIR
                        )
                        with open(p, 'r', encoding='utf-8') as f:
                            payload = json.load(f)
                        _add_ai(payload.get('ai_chat_log', []), payload.get('machine_id', rf))
                    except Exception:
                        pass
        except Exception as e:
            print(f"⚠️ Cloud AI merge error: {e}")
    ai_chats.sort(key=lambda x: x.get('timestamp', ''))
    merged_payload = {
        'exported_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'reflection_log': list(app_data.get('reflection_log', [])),
        'ai_chat_log': ai_chats,
        'research_log': events,
    }
    with open(MERGED_JSON_FILE, 'w', encoding='utf-8') as f:
        json.dump(merged_payload, f, ensure_ascii=False, indent=2)
    return MERGED_JSON_FILE, len(events), len(ai_chats)

def save_data(immediate_cloud: bool = True):
    global _cloud_sync_timer
    _write_local_files()
    if not HF_TOKEN:
        return
    if immediate_cloud:
        threading.Thread(target=_upload_to_cloud_now, daemon=True).start()
    else:
        with _data_lock:
            if _cloud_sync_timer is None or not _cloud_sync_timer.is_alive():
                _cloud_sync_timer = threading.Timer(45.0, _upload_to_cloud_now)
                _cloud_sync_timer.daemon = True
                _cloud_sync_timer.start()


def log_research_event(event_type: str, module: str, tab: str = "", obj: str = "", details: dict = None, immediate_cloud: bool = False):
    try:
        user = app.storage.user.get('name', 'Guest')
        sess_id = app.storage.user.get('session_id')
        if not sess_id:
            sess_id = uuid.uuid4().hex[:8]
            app.storage.user['session_id'] = sess_id
    except Exception:
        user = 'Guest'
        sess_id = 'server'

    entry = {
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'user': user,
        'session_id': sess_id,
        'module': module,
        'tab': tab,
        'event_type': event_type,
        'object': str(obj or ''),
        'details': details or {},
    }
    with _data_lock:
        app_data.setdefault('research_log', []).append(entry)
    save_data(immediate_cloud=immediate_cloud)


def download_submissions_from_cloud():
    
    if HF_TOKEN:
        try:
            api = HfApi(token=HF_TOKEN)
          
            all_files = api.list_repo_files(repo_id=DATASET_REPO_ID, repo_type="dataset")
            
         
            submission_files = [f for f in all_files if f.startswith("Exercises/")]
            
            for remote_file in submission_files:
                hf_hub_download(
                    repo_id=DATASET_REPO_ID,
                    filename=remote_file,
                    local_dir=SUBMISSIONS_PATH,
                    repo_type="dataset",
                    token=HF_TOKEN
                )
            print("✅ Exercises synchronized from Cloud.")
        except Exception as e:
            print(f"⚠️ Error during initial synchronization of exercises: {e}")