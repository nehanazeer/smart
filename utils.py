import logging
from typing import Any, Dict, List, Optional

import librosa
import numpy as np
from PIL import Image, ExifTags
import cv2
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from mtcnn.mtcnn import MTCNN

logger = logging.getLogger("personashield.utils")

try:
    import torch  # type: ignore[import]
    from facenet_pytorch import InceptionResnetV1  # type: ignore[import]
    _face_embed_model = InceptionResnetV1(pretrained="vggface2").eval()
except Exception as exc:  # noqa: BLE001
    logger.warning("Face embedding model initialization failed: %s", exc)
    _face_embed_model = None

try:
    sentiment_analyzer = SentimentIntensityAnalyzer()
except Exception as exc:  # noqa: BLE001
    logger.warning("Sentiment analyzer initialization failed: %s", exc)
    sentiment_analyzer = None

try:
    face_cascade = cv2.CascadeClassifier(  # type: ignore[attr-defined]
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # type: ignore[attr-defined]
    )
    if face_cascade.empty():  # type: ignore[call-arg]
        face_cascade = None
except Exception as exc:  # noqa: BLE001
    logger.warning("OpenCV face cascade initialization failed: %s", exc)
    face_cascade = None

try:
    deep_face_detector = MTCNN()
except Exception as exc:  # noqa: BLE001
    logger.warning("MTCNN face detector initialization failed: %s", exc)
    deep_face_detector = None


# ---------- IMAGE ANALYSIS ----------


def error_level_analysis(img_path: str) -> Dict[str, Any]:
    try:
        img = Image.open(img_path).convert("RGB")
        img_np = np.array(img).astype("float32")
        noise = np.abs(img_np - np.mean(img_np)) / 255.0
        ela_score = float(np.clip(noise.mean() * 2.0, 0.0, 1.0))
        return {"ela_score": ela_score, "confidence": 0.6}
    except Exception as exc:  # noqa: BLE001
        logger.exception("error_level_analysis failed: %s", exc)
        return {"ela_score": 0.0, "confidence": 0.0, "error": str(exc)}


def extract_metadata(img_path: str) -> Dict[str, Any]:
    try:
        img = Image.open(img_path)
        exif_data = {}
        if hasattr(img, "_getexif") and img._getexif():  # type: ignore[attr-defined]
            raw_exif = img._getexif()  # type: ignore[attr-defined]
            for tag, value in raw_exif.items():
                decoded = ExifTags.TAGS.get(tag, str(tag))
                exif_data[decoded] = str(value)
        return {"metadata": exif_data, "has_metadata": bool(exif_data), "confidence": 0.7}
    except Exception as exc:  # noqa: BLE001
        logger.exception("extract_metadata failed: %s", exc)
        return {"metadata": {}, "has_metadata": False, "confidence": 0.0, "error": str(exc)}


def detect_faces(img_path: str) -> Dict[str, Any]:
    # Placeholder: approximate face presence using brightness/contrast heuristics
    try:
        if deep_face_detector is not None:  # type: ignore[name-defined]
            img_rgb = Image.open(img_path).convert("RGB")
            img_arr = np.array(img_rgb)
            detections = deep_face_detector.detect_faces(img_arr)  # type: ignore[call-arg]
            faces_detected = int(len(detections))
            if faces_detected > 0:
                avg_conf = float(
                    sum(float(d.get("confidence", 0.0)) for d in detections) / faces_detected
                )
            else:
                avg_conf = 0.0
            presence_score = float(np.clip(faces_detected / 3.0 + avg_conf * 0.5, 0.0, 1.0))
            confidence = float(np.clip(avg_conf, 0.5, 1.0)) if faces_detected > 0 else 0.6
            boxes: List[Dict[str, Any]] = []
            for det in detections:
                box = det.get("box", [0, 0, 0, 0])
                boxes.append(
                    {
                        "x": int(box[0]),
                        "y": int(box[1]),
                        "w": int(box[2]),
                        "h": int(box[3]),
                        "confidence": float(det.get("confidence", 0.0)),
                    }
                )
            return {
                "faces_detected": faces_detected,
                "presence_score": presence_score,
                "confidence": confidence,
                "detections": boxes,
            }
        if face_cascade is not None:  # type: ignore[name-defined]
            img_bgr = cv2.imread(img_path)  # type: ignore[call-arg]
            if img_bgr is None:
                raise ValueError("Failed to read image for face detection")
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)  # type: ignore[attr-defined]
            faces = face_cascade.detectMultiScale(  # type: ignore[attr-defined]
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
            )
            faces_detected = int(len(faces))
            presence_score = float(np.clip(faces_detected / 3.0, 0.0, 1.0))
            confidence = 0.8 if faces_detected > 0 else 0.6
            return {
                "faces_detected": faces_detected,
                "presence_score": presence_score,
                "confidence": confidence,
            }
        img = Image.open(img_path).convert("L")
        arr = np.array(img).astype("float32") / 255.0
        mean_val = float(arr.mean())
        std_val = float(arr.std())
        presence_score = np.clip((std_val * 2.0 + (0.5 - abs(0.5 - mean_val))), 0.0, 1.0)
        num_faces_est = int(round(presence_score * 3))
        return {
            "faces_detected": max(num_faces_est, 0),
            "presence_score": presence_score,
            "confidence": 0.5,
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("detect_faces failed: %s", exc)
        return {"faces_detected": 0, "presence_score": 0.0, "confidence": 0.0, "error": str(exc)}


def simple_face_verify(img_path: str) -> Dict[str, Any]:
    # Demo: compare image with itself, always high similarity
    try:
        if _face_embed_model is not None and deep_face_detector is not None:  # type: ignore[name-defined]
            img_rgb = Image.open(img_path).convert("RGB")
            img_arr = np.array(img_rgb)
            detections = deep_face_detector.detect_faces(img_arr)  # type: ignore[call-arg]
            num_faces = len(detections)
            if num_faces == 0:
                return {
                    "similarity": 0.0,
                    "is_same_person": False,
                    "confidence": 0.0,
                    "num_faces": 0,
                }

            def _crop_to_tensor(det: Dict[str, Any]):
                box = det.get("box", [0, 0, img_arr.shape[1], img_arr.shape[0]])
                x, y, w, h = box
                x = max(0, int(x))
                y = max(0, int(y))
                w = max(1, int(w))
                h = max(1, int(h))
                face = img_rgb.crop((x, y, x + w, y + h)).resize((160, 160))
                face_np = np.asarray(face).astype("float32") / 255.0
                face_np = (face_np - 0.5) / 0.5
                tensor = torch.from_numpy(face_np).permute(2, 0, 1).unsqueeze(0)  # type: ignore[name-defined]
                return tensor

            tensors = []
            for det in detections[:2]:
                tensors.append(_crop_to_tensor(det))

            with torch.no_grad():  # type: ignore[name-defined]
                embeddings = _face_embed_model(torch.cat(tensors, dim=0)).cpu().numpy()

            if embeddings.shape[0] == 1:
                e = embeddings[0]
                norm = float(np.linalg.norm(e) + 1e-8)
                similarity = 0.99
                return {
                    "similarity": float(similarity),
                    "is_same_person": True,
                    "confidence": 0.6,
                    "num_faces": 1,
                    "embedding_norm": norm,
                }

            e1, e2 = embeddings[0], embeddings[1]
            denom = (np.linalg.norm(e1) * np.linalg.norm(e2)) + 1e-8
            cos_sim = float(np.clip(np.dot(e1, e2) / denom, -1.0, 1.0))
            similarity = float(np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0))
            is_same = similarity >= 0.75
            confidence = float(np.clip(abs(cos_sim), 0.0, 1.0))

            return {
                "similarity": similarity,
                "is_same_person": is_same,
                "confidence": confidence,
                "num_faces": num_faces,
                "cosine_similarity": cos_sim,
            }

        similarity = 0.98
        return {"similarity": similarity, "is_same_person": True, "confidence": 0.5}
    except Exception as exc:  # noqa: BLE001
        logger.exception("simple_face_verify failed: %s", exc)
        return {"similarity": 0.0, "is_same_person": False, "confidence": 0.0, "error": str(exc)}


def compute_image_risk_vector(results: Dict[str, Any]) -> Dict[str, Any]:
    ela = results.get("ela", {})
    meta = results.get("metadata", {})
    faces = results.get("faces", {})
    verify = results.get("verify", {})

    ela_score = float(ela.get("ela_score", 0.0))
    ela_conf = float(ela.get("confidence", 0.0))
    has_meta = bool(meta.get("has_metadata", False))
    faces_detected = int(faces.get("faces_detected", 0))
    presence_score = float(faces.get("presence_score", 0.0))
    face_conf = float(faces.get("confidence", 0.0))
    similarity = float(verify.get("similarity", 0.0))
    verify_conf = float(verify.get("confidence", 0.0))

    tamper_risk = ela_score * ela_conf
    privacy_risk = (1.0 if faces_detected > 0 else 0.0) * face_conf
    face_impersonation_risk = similarity * verify_conf
    impersonation_risk = face_impersonation_risk
    metadata_risk = 0.3 if has_meta else 0.0

    # Weighted combination, producing 0-1
    risk_raw = (
        tamper_risk * 0.35
        + privacy_risk * 0.35
        + impersonation_risk * 0.2
        + metadata_risk * 0.1
    )

    image_confidence = np.clip(ela_conf * 0.4 + face_conf * 0.4 + 0.2, 0.0, 1.0)
    image_score = float(np.clip(risk_raw * 100.0, 0.0, 100.0))

    face_impersonation_flag = bool(face_impersonation_risk >= 0.5)

    return {
        "score": image_score,
        "confidence": float(image_confidence),
        "subscores": {
            "tamper_risk": tamper_risk,
            "privacy_risk": privacy_risk,
            "impersonation_risk": impersonation_risk,
            "face_impersonation_risk": face_impersonation_risk,
            "face_impersonation_flag": face_impersonation_flag,
            "metadata_risk": metadata_risk,
            "presence_score": presence_score,
            "faces_detected": faces_detected,
        },
    }


# ---------- TEXT ANALYSIS ----------


def analyze_sentiment(text: str) -> Dict[str, Any]:
    try:
        if sentiment_analyzer is not None:
            scores = sentiment_analyzer.polarity_scores(text)
            compound = float(scores.get("compound", 0.0))
            sentiment = float(np.clip((compound + 1.0) / 2.0, 0.0, 1.0))
            confidence = float(min(abs(compound), 1.0))
            return {"sentiment": sentiment, "confidence": confidence, "raw": scores}
        lowered = text.lower()
        negative_words = ["hate", "kill", "angry", "stupid", "worthless"]
        positive_words = ["love", "great", "happy", "nice", "support"]
        neg_score = sum(word in lowered for word in negative_words)
        pos_score = sum(word in lowered for word in positive_words)
        total = neg_score + pos_score or 1
        sentiment_value = (pos_score - neg_score) / total
        sentiment_value = float(np.clip((sentiment_value + 1) / 2, 0.0, 1.0))
        return {"sentiment": sentiment_value, "confidence": 0.6}
    except Exception as exc:  # noqa: BLE001
        logger.exception("analyze_sentiment failed: %s", exc)
        return {"sentiment": 0.5, "confidence": 0.0, "error": str(exc)}


def detect_impersonation(text: str) -> Dict[str, Any]:
    try:
        lowered = text.lower()
        cues = ["i am your", "this is bank", "official support", "security team"]
        score = float(any(cue in lowered for cue in cues))
        return {"impersonation_score": score, "confidence": 0.5}
    except Exception as exc:  # noqa: BLE001
        logger.exception("detect_impersonation failed: %s", exc)
        return {"impersonation_score": 0.0, "confidence": 0.0, "error": str(exc)}


def detect_emotional_manipulation(text: str) -> Dict[str, Any]:
    try:
        lowered = text.lower()
        cues = ["right now", "immediately", "urgent", "or else", "last chance"]
        score = float(sum(cue in lowered for cue in cues))
        score = float(np.clip(score / 3.0, 0.0, 1.0))
        return {"manipulation_score": score, "confidence": 0.6}
    except Exception as exc:  # noqa: BLE001
        logger.exception("detect_emotional_manipulation failed: %s", exc)
        return {"manipulation_score": 0.0, "confidence": 0.0, "error": str(exc)}


def compute_text_risk_vector(results: Dict[str, Any]) -> Dict[str, Any]:
    sent = results.get("sentiment", {})
    imp = results.get("impersonation", {})
    manip = results.get("manipulation", {})

    sentiment = float(sent.get("sentiment", 0.5))
    sent_conf = float(sent.get("confidence", 0.0))
    impersonation_score = float(imp.get("impersonation_score", 0.0))
    imp_conf = float(imp.get("confidence", 0.0))
    manipulation_score = float(manip.get("manipulation_score", 0.0))
    manip_conf = float(manip.get("confidence", 0.0))

    toxicity_risk = (1.0 - sentiment) * sent_conf
    impersonation_risk = impersonation_score * imp_conf
    manipulation_risk = manipulation_score * manip_conf

    risk_raw = (
        toxicity_risk * 0.4
        + impersonation_risk * 0.3
        + manipulation_risk * 0.3
    )

    text_conf = np.clip(sent_conf * 0.4 + imp_conf * 0.3 + manip_conf * 0.3, 0.0, 1.0)
    text_score = float(np.clip(risk_raw * 100.0, 0.0, 100.0))

    return {
        "score": text_score,
        "confidence": float(text_conf),
        "subscores": {
            "toxicity_risk": toxicity_risk,
            "impersonation_risk": impersonation_risk,
            "manipulation_risk": manipulation_risk,
        },
    }


# ---------- VOICE ANALYSIS ----------


def extract_mfcc(audio_path: str) -> Dict[str, Any]:
    try:
        y, sr = librosa.load(audio_path, sr=None)
        if y.size == 0:
            raise ValueError("Empty audio signal")

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y)
        rms = librosa.feature.rms(y=y)

        duration = float(len(y) / float(sr))

        stats = {
            "mfcc_mean": mfcc.mean(axis=1).tolist(),
            "mfcc_std": mfcc.std(axis=1).tolist(),
            "centroid_mean": float(centroid.mean()),
            "bandwidth_mean": float(bandwidth.mean()),
            "rolloff_mean": float(rolloff.mean()),
            "zcr_mean": float(zcr.mean()),
            "rms_mean": float(rms.mean()),
            "duration": duration,
        }
        return {"features": stats, "confidence": 0.75}
    except Exception as exc:  # noqa: BLE001
        logger.exception("extract_mfcc failed: %s", exc)
        return {"features": {}, "confidence": 0.0, "error": str(exc)}


def simple_voice_clone_estimate(audio_path: str) -> Dict[str, Any]:
    try:
        y, sr = librosa.load(audio_path, sr=None)
        if y.size == 0:
            raise ValueError("Empty audio signal")

        duration = len(y) / float(sr)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y)
        rms = librosa.feature.rms(y=y)

        centroid_std = float(centroid.std())
        zcr_mean = float(zcr.mean())
        rms_mean = float(rms.mean())
        dyn_range = float(y.max() - y.min())

        flat_spectrum = float(1.0 - np.tanh(centroid_std / 1000.0))
        low_dynamic_range = float(1.0 - np.tanh(dyn_range * 10.0))
        noisy_signal = float(np.clip(zcr_mean * 5.0, 0.0, 1.0))

        base_score = (
            flat_spectrum * 0.4
            + low_dynamic_range * 0.4
            + noisy_signal * 0.2
        )

        dur_factor = float(np.clip(duration / 5.0, 0.0, 1.0))
        loudness_factor = float(np.clip(rms_mean * 10.0, 0.0, 1.0))

        clone_score = float(np.clip(base_score * 0.7 + (1.0 - loudness_factor) * 0.3, 0.0, 1.0))
        confidence = 0.6 if duration >= 3.0 else 0.4

        return {
            "clone_score": clone_score,
            "confidence": confidence,
            "duration": duration,
            "features": {
                "centroid_std": centroid_std,
                "zcr_mean": zcr_mean,
                "rms_mean": rms_mean,
                "dyn_range": dyn_range,
                "dur_factor": dur_factor,
            },
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("simple_voice_clone_estimate failed: %s", exc)
        return {"clone_score": 0.0, "confidence": 0.0, "error": str(exc)}


def compute_voice_risk_vector(results: Dict[str, Any]) -> Dict[str, Any]:
    mfcc_res = results.get("mfcc", {})
    clone = results.get("clone", {})

    clone_score = float(clone.get("clone_score", 0.0))
    clone_conf = float(clone.get("confidence", 0.0))
    features = mfcc_res.get("features", {})
    has_features = bool(features)
    mfcc_conf = float(mfcc_res.get("confidence", 0.0))

    duration = float(features.get("duration", 0.0) or 0.0)
    zcr_mean = float(features.get("zcr_mean", 0.0) or 0.0)
    rms_mean = float(features.get("rms_mean", 0.0) or 0.0)

    clone_risk = clone_score * clone_conf

    duration_penalty = float(0.0 if duration >= 2.0 else (1.0 - duration / 2.0))
    noise_factor = float(np.clip(zcr_mean * 5.0, 0.0, 1.0))
    loudness_factor = float(np.clip(rms_mean * 10.0, 0.0, 1.0))

    quality_risk = (
        (noise_factor * 0.5 + (1.0 - loudness_factor) * 0.5) * mfcc_conf
        if has_features
        else 0.0
    )

    risk_raw = clone_risk * 0.6 + quality_risk * 0.4
    risk_raw = float(np.clip(risk_raw + duration_penalty * 0.1, 0.0, 1.0))
    voice_conf = np.clip(clone_conf * 0.5 + mfcc_conf * 0.5, 0.0, 1.0)
    voice_score = float(np.clip(risk_raw * 100.0, 0.0, 100.0))

    return {
        "score": voice_score,
        "confidence": float(voice_conf),
        "subscores": {
            "clone_risk": clone_risk,
            "quality_risk": quality_risk,
            "duration": duration,
            "zcr_mean": zcr_mean,
            "rms_mean": rms_mean,
            "duration_penalty": duration_penalty,
        },
    }


# ---------- SHARED / THREAT SCORING ----------


def classify_threat(score: float) -> str:
    if score < 10:
        return "Safe"
    if score < 30:
        return "Low"
    if score < 60:
        return "Medium"
    if score < 85:
        return "High"
    return "Critical"


def combine_risk_vectors(
    image: Optional[Dict[str, Any]] = None,
    text: Optional[Dict[str, Any]] = None,
    voice: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    vectors: List[Dict[str, Any]] = []
    weights: List[float] = []

    if image is not None:
        vectors.append(image)
        weights.append(0.4)
    if text is not None:
        vectors.append(text)
        weights.append(0.35)
    if voice is not None:
        vectors.append(voice)
        weights.append(0.25)

    if not vectors:
        return {"score": 0.0, "confidence": 0.0, "classification": classify_threat(0.0)}

    scores = np.array([v.get("score", 0.0) for v in vectors], dtype="float32")
    confs = np.array([v.get("confidence", 0.0) for v in vectors], dtype="float32")
    w = np.array(weights, dtype="float32")

    # Normalize weights
    if w.sum() == 0:
        w = np.ones_like(w) / len(w)
    else:
        w = w / w.sum()

    combined_score = float(np.clip((scores * w).sum(), 0.0, 100.0))
    combined_conf = float(np.clip((confs * w).sum(), 0.0, 1.0))

    return {
        "score": combined_score,
        "confidence": combined_conf,
        "classification": classify_threat(combined_score),
        "components": {
            "image": image,
            "text": text,
            "voice": voice,
        },
    }


def generate_explainability_report(all_results: Dict[str, Any]) -> Dict[str, Any]:
    image_vec = all_results.get("image_vector")
    text_vec = all_results.get("text_vector")
    voice_vec = all_results.get("voice_vector")
    combined = all_results.get("combined")

    reasons: List[str] = []

    if image_vec and image_vec.get("score", 0) > 40:
        reasons.append("Image shows signs of tampering or privacy risk.")
    if text_vec and text_vec.get("score", 0) > 40:
        reasons.append("Text contains cues of impersonation, manipulation, or toxicity.")
    if voice_vec and voice_vec.get("score", 0) > 40:
        reasons.append("Voice exhibits characteristics consistent with cloning or suspicious quality.")

    if not reasons:
        reasons.append("No strong threat indicators detected; overall risk driven by weak signals.")

    return {
        "summary": " ".join(reasons),
        "details": {
            "image_vector": image_vec,
            "text_vector": text_vec,
            "voice_vector": voice_vec,
            "combined": combined,
        },
    }
