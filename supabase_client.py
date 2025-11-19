import os
import logging
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

logger = logging.getLogger("personashield.supabase")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "personashield-files")

if not SUPABASE_URL or not SUPABASE_KEY:
    logger.warning("Supabase credentials are not fully configured. Some features may not work.")

_supabase_client: Optional[Client] = None


def get_client() -> Client:
    global _supabase_client
    if _supabase_client is None:
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError("Supabase URL/KEY not configured in environment.")
        _supabase_client = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _supabase_client


def upload_file(bucket: str, local_path: str) -> Optional[str]:
    """Upload a file to Supabase storage and return its public URL.

    This is synchronous but safe to call from async contexts via threadpool.
    """
    try:
        client = get_client()
        file_name = os.path.basename(local_path)
        with open(local_path, "rb") as f:
            path_in_bucket = file_name
            res = client.storage.from_(bucket).upload(path_in_bucket, f, {'upsert': True})
        if res.get("error"):
            logger.error("Supabase upload error: %s", res["error"])
            return None
        public_url = client.storage.from_(bucket).get_public_url(path_in_bucket)
        return public_url
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to upload file to Supabase: %s", exc)
        return None


def insert_scan_record(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        client = get_client()
        result = client.table("scan_records").insert(data).execute()
        return getattr(result, "data", None)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to insert scan record: %s", exc)
        return None


def insert_threat_event(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        client = get_client()
        result = client.table("threat_events").insert(data).execute()
        return getattr(result, "data", None)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to insert threat event: %s", exc)
        return None


def get_scan_history(limit: int = 100) -> List[Dict[str, Any]]:
    try:
        client = get_client()
        result = client.table("scan_records").select("*").order("created_at", desc=True).limit(limit).execute()
        return getattr(result, "data", []) or []
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to fetch scan history: %s", exc)
        return []


def get_latest_events(limit: int = 50) -> List[Dict[str, Any]]:
    try:
        client = get_client()
        result = client.table("threat_events").select("*").order("created_at", desc=True).limit(limit).execute()
        return getattr(result, "data", []) or []
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to fetch latest events: %s", exc)
        return []
