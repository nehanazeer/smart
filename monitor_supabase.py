import logging
import mimetypes
import os
import time
from typing import Any, Dict

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from scanner_supabase import scan_image, scan_voice
from supabase_client import insert_scan_record, insert_threat_event

WATCHED_DIR = os.path.join(os.path.dirname(__file__), "watched")

logger = logging.getLogger("personashield.monitor")

DEBOUNCE_SECONDS = 2.0


class PersonaShieldEventHandler(FileSystemEventHandler):
    def __init__(self) -> None:
        super().__init__()
        self._last_seen: Dict[str, float] = {}

    def on_created(self, event):  # type: ignore[override]
        if event.is_directory:
            return
        path = event.src_path
        self._handle_new_file(path)

    def _handle_new_file(self, path: str) -> None:
        now = time.time()
        last = self._last_seen.get(path, 0)
        if now - last < DEBOUNCE_SECONDS:
            return
        self._last_seen[path] = now

        time.sleep(DEBOUNCE_SECONDS)

        mime, _ = mimetypes.guess_type(path)
        mime = mime or ""

        try:
            if mime.startswith("image/"):
                result = scan_image(path)
                scan_type = "image"
            elif mime.startswith("audio/"):
                result = scan_voice(path)
                scan_type = "voice"
            else:
                return

            threat_score = float(result.get("threat_score", 0.0))
            classification = result.get("classification")

            record_data: Dict[str, Any] = {
                "scan_type": scan_type,
                "file_url": result.get("file_url"),
                "threat_score": threat_score,
                "classification": classification,
                "result": result.get("result"),
                "explainability": result.get("explainability"),
            }

            insert_scan_record(record_data)
            insert_threat_event(record_data)

            logger.info(
                "auto_scan completed | type=%s | file=%s | score=%.2f | class=%s | success",
                scan_type,
                path,
                threat_score,
                classification,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("auto_scan failed for %s: %s", path, exc)


def start_monitor() -> None:
    if not os.path.exists(WATCHED_DIR):
        os.makedirs(WATCHED_DIR, exist_ok=True)

    event_handler = PersonaShieldEventHandler()
    observer = Observer()
    observer.schedule(event_handler, WATCHED_DIR, recursive=False)

    observer.start()
    logger.info("PersonaShield monitor started on %s", WATCHED_DIR)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
    start_monitor()
