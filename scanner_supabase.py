import logging
from datetime import datetime
from typing import Any, Dict, Optional

from supabase_client import SUPABASE_BUCKET, insert_scan_record, upload_file
from utils import (
    analyze_sentiment,
    classify_threat,
    combine_risk_vectors,
    compute_image_risk_vector,
    compute_text_risk_vector,
    compute_voice_risk_vector,
    detect_emotional_manipulation,
    detect_faces,
    detect_impersonation,
    error_level_analysis,
    extract_metadata,
    extract_mfcc,
    generate_explainability_report,
    simple_face_verify,
    simple_voice_clone_estimate,
)

logger = logging.getLogger("personashield.scanner")


def _build_base_record(
    scan_type: str,
    file_url: Optional[str],
    threat_score: float,
    classification: str,
    result: Dict[str, Any],
    explainability: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "scan_type": scan_type,
        "file_url": file_url,
        "threat_score": threat_score,
        "classification": classification,
        "result": result,
        "explainability": explainability,
        "created_at": datetime.utcnow().isoformat() + "Z",
    }


def scan_image(file_path: str) -> Dict[str, Any]:
    file_url: Optional[str] = None
    try:
        ela_res = error_level_analysis(file_path)
        meta_res = extract_metadata(file_path)
        faces_res = detect_faces(file_path)
        verify_res = simple_face_verify(file_path)

        image_results = {
            "ela": ela_res,
            "metadata": meta_res,
            "faces": faces_res,
            "verify": verify_res,
        }
        image_vector = compute_image_risk_vector(image_results)

        combined = combine_risk_vectors(image=image_vector, text=None, voice=None)
        threat_score = combined["score"]
        classification = combined["classification"]

        file_url = upload_file(SUPABASE_BUCKET, file_path)

        all_results = {
            "image_results": image_results,
            "image_vector": image_vector,
            "combined": combined,
        }
        explainability = generate_explainability_report(all_results)

        record = _build_base_record(
            scan_type="image",
            file_url=file_url,
            threat_score=threat_score,
            classification=classification,
            result=all_results,
            explainability=explainability,
        )
        insert_scan_record(record)

        logger.info(
            "scan_image completed | file=%s | score=%.2f | class=%s | success", file_path, threat_score, classification
        )

        return {
            "file_url": file_url,
            "threat_score": threat_score,
            "classification": classification,
            "result": all_results,
            "explainability": explainability,
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("scan_image failed for %s: %s", file_path, exc)
        return {
            "file_url": file_url,
            "threat_score": 0.0,
            "classification": classify_threat(0.0),
            "result": {"error": str(exc)},
            "explainability": {"summary": "Image scan failed.", "details": {}},
        }


def scan_text(text_input: str) -> Dict[str, Any]:
    try:
        sent_res = analyze_sentiment(text_input)
        imp_res = detect_impersonation(text_input)
        manip_res = detect_emotional_manipulation(text_input)

        text_results = {
            "sentiment": sent_res,
            "impersonation": imp_res,
            "manipulation": manip_res,
        }
        text_vector = compute_text_risk_vector(text_results)
        combined = combine_risk_vectors(image=None, text=text_vector, voice=None)

        threat_score = combined["score"]
        classification = combined["classification"]

        all_results = {
            "text_results": text_results,
            "text_vector": text_vector,
            "combined": combined,
        }
        explainability = generate_explainability_report(all_results)

        record = _build_base_record(
            scan_type="text",
            file_url=None,
            threat_score=threat_score,
            classification=classification,
            result=all_results,
            explainability=explainability,
        )
        insert_scan_record(record)

        logger.info(
            "scan_text completed | score=%.2f | class=%s | success", threat_score, classification
        )

        return {
            "file_url": None,
            "threat_score": threat_score,
            "classification": classification,
            "result": all_results,
            "explainability": explainability,
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("scan_text failed: %s", exc)
        return {
            "file_url": None,
            "threat_score": 0.0,
            "classification": classify_threat(0.0),
            "result": {"error": str(exc)},
            "explainability": {"summary": "Text scan failed.", "details": {}},
        }


def scan_voice(file_path: str) -> Dict[str, Any]:
    file_url: Optional[str] = None
    try:
        mfcc_res = extract_mfcc(file_path)
        clone_res = simple_voice_clone_estimate(file_path)

        voice_results = {
            "mfcc": mfcc_res,
            "clone": clone_res,
        }
        voice_vector = compute_voice_risk_vector(voice_results)
        combined = combine_risk_vectors(image=None, text=None, voice=voice_vector)

        threat_score = combined["score"]
        classification = combined["classification"]

        file_url = upload_file(SUPABASE_BUCKET, file_path)

        all_results = {
            "voice_results": voice_results,
            "voice_vector": voice_vector,
            "combined": combined,
        }
        explainability = generate_explainability_report(all_results)

        record = _build_base_record(
            scan_type="voice",
            file_url=file_url,
            threat_score=threat_score,
            classification=classification,
            result=all_results,
            explainability=explainability,
        )
        insert_scan_record(record)

        logger.info(
            "scan_voice completed | file=%s | score=%.2f | class=%s | success", file_path, threat_score, classification
        )

        return {
            "file_url": file_url,
            "threat_score": threat_score,
            "classification": classification,
            "result": all_results,
            "explainability": explainability,
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("scan_voice failed for %s: %s", file_path, exc)
        return {
            "file_url": file_url,
            "threat_score": 0.0,
            "classification": classify_threat(0.0),
            "result": {"error": str(exc)},
            "explainability": {"summary": "Voice scan failed.", "details": {}},
        }


def scan_multimodal(
    image_path: Optional[str] = None,
    audio_path: Optional[str] = None,
    text: Optional[str] = None,
) -> Dict[str, Any]:
    file_url: Optional[str] = None
    try:
        image_results = None
        image_vector = None
        text_results = None
        text_vector = None
        voice_results = None
        voice_vector = None

        if image_path:
            ela_res = error_level_analysis(image_path)
            meta_res = extract_metadata(image_path)
            faces_res = detect_faces(image_path)
            verify_res = simple_face_verify(image_path)
            image_results = {
                "ela": ela_res,
                "metadata": meta_res,
                "faces": faces_res,
                "verify": verify_res,
            }
            image_vector = compute_image_risk_vector(image_results)

        if text:
            sent_res = analyze_sentiment(text)
            imp_res = detect_impersonation(text)
            manip_res = detect_emotional_manipulation(text)
            text_results = {
                "sentiment": sent_res,
                "impersonation": imp_res,
                "manipulation": manip_res,
            }
            text_vector = compute_text_risk_vector(text_results)

        if audio_path:
            mfcc_res = extract_mfcc(audio_path)
            clone_res = simple_voice_clone_estimate(audio_path)
            voice_results = {
                "mfcc": mfcc_res,
                "clone": clone_res,
            }
            voice_vector = compute_voice_risk_vector(voice_results)

        combined = combine_risk_vectors(
            image=image_vector,
            text=text_vector,
            voice=voice_vector,
        )

        threat_score = combined["score"]
        classification = combined["classification"]

        # Prioritize image URL if exists, else audio
        if image_path:
            file_url = upload_file(SUPABASE_BUCKET, image_path)
        elif audio_path:
            file_url = upload_file(SUPABASE_BUCKET, audio_path)

        all_results = {
            "image_results": image_results,
            "image_vector": image_vector,
            "text_results": text_results,
            "text_vector": text_vector,
            "voice_results": voice_results,
            "voice_vector": voice_vector,
            "combined": combined,
        }

        explainability = generate_explainability_report(all_results)

        record = _build_base_record(
            scan_type="multimodal",
            file_url=file_url,
            threat_score=threat_score,
            classification=classification,
            result=all_results,
            explainability=explainability,
        )
        insert_scan_record(record)

        logger.info(
            "scan_multimodal completed | score=%.2f | class=%s | success", threat_score, classification
        )

        return {
            "file_url": file_url,
            "threat_score": threat_score,
            "classification": classification,
            "result": all_results,
            "explainability": explainability,
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("scan_multimodal failed: %s", exc)
        return {
            "file_url": file_url,
            "threat_score": 0.0,
            "classification": classify_threat(0.0),
            "result": {"error": str(exc)},
            "explainability": {"summary": "Multimodal scan failed.", "details": {}},
        }
