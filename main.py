import logging
import os
import tempfile
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from scanner_supabase import scan_image, scan_text, scan_voice
from supabase_client import get_scan_history

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("personashield.api")

app = FastAPI(title="PersonaShield – Smart Cyber Protector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/ping")
async def ping() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/scan/image")
async def scan_image_endpoint(file: UploadFile = File(...)) -> JSONResponse:  # type: ignore[assignment]
    tmp_dir = tempfile.mkdtemp(prefix="personashield_img_")
    tmp_path = os.path.join(tmp_dir, file.filename)
    try:
        content = await file.read()
        with open(tmp_path, "wb") as f:
            f.write(content)

        result = scan_image(tmp_path)
        logger.info(
            "API scan_image | file=%s | score=%.2f | class=%s",
            file.filename,
            float(result.get("threat_score", 0.0)),
            result.get("classification"),
        )
        return JSONResponse(result)
    except Exception as exc:  # noqa: BLE001
        logger.exception("API scan_image failed for %s: %s", file.filename, exc)
        return JSONResponse(
            status_code=500,
            content={"error": "Image scan failed", "details": str(exc)},
        )


@app.post("/scan/text")
async def scan_text_endpoint(payload: Dict[str, Any]) -> JSONResponse:
    try:
        text: Optional[str] = payload.get("text")
        if not text:
            return JSONResponse(status_code=400, content={"error": "Missing 'text' field"})

        result = scan_text(text)
        logger.info(
            "API scan_text | score=%.2f | class=%s",
            float(result.get("threat_score", 0.0)),
            result.get("classification"),
        )
        return JSONResponse(result)
    except Exception as exc:  # noqa: BLE001
        logger.exception("API scan_text failed: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"error": "Text scan failed", "details": str(exc)},
        )


@app.post("/scan/voice")
async def scan_voice_endpoint(file: UploadFile = File(...)) -> JSONResponse:  # type: ignore[assignment]
    tmp_dir = tempfile.mkdtemp(prefix="personashield_voice_")
    tmp_path = os.path.join(tmp_dir, file.filename)
    try:
        content = await file.read()
        with open(tmp_path, "wb") as f:
            f.write(content)

        result = scan_voice(tmp_path)
        logger.info(
            "API scan_voice | file=%s | score=%.2f | class=%s",
            file.filename,
            float(result.get("threat_score", 0.0)),
            result.get("classification"),
        )
        return JSONResponse(result)
    except Exception as exc:  # noqa: BLE001
        logger.exception("API scan_voice failed for %s: %s", file.filename, exc)
        return JSONResponse(
            status_code=500,
            content={"error": "Voice scan failed", "details": str(exc)},
        )


@app.get("/history")
async def history(limit: int = 100) -> List[Dict[str, Any]]:
    try:
        records = get_scan_history(limit=limit)
        logger.info("API history | count=%d", len(records))
        return records
    except Exception as exc:  # noqa: BLE001
        logger.exception("API history failed: %s", exc)
        return []


# To run: uvicorn main:app --reload
