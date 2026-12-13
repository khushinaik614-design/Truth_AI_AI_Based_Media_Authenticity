"""
TruthLens AI - Flask Backend Server
Serves the REST API for authentication, AI image detection, AI video detection,
dashboard analytics, history management, and forensic report downloads,
as well as the static frontend web pages.
"""

import json
import os
import uuid
from pathlib import Path

from flask import Flask, Response, g, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from auth import auth_bp, login_required
from database import (
    create_detection_record,
    delete_detection_record,
    get_dashboard_stats,
    get_detection_by_id,
    init_db,
    query_history,
)
from image_detector import ModelUnavailableError, image_detector
from video_detector import video_detector

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
UPLOAD_DIR = BASE_DIR / "uploads"
MODELS_DIR = BASE_DIR / "models"

ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "mov", "webm"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_VIDEO_BYTES = 50 * 1024 * 1024  # 50 MB

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_VIDEO_BYTES + (2 * 1024 * 1024)
app.register_blueprint(auth_bp)

# Ensure SQLite tables exist at startup
init_db()


@app.after_request
def add_cors_headers(response):
    """Allow local frontend origins to talk to the API cleanly."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    return response


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    return (
        jsonify(
            {
                "error": "Uploaded file exceeds the maximum allowed server limit (50 MB for videos, 15 MB for images)."
            }
        ),
        413,
    )


def _get_extension(filename: str) -> str:
    """Return lowercase extension without dot, or empty string."""
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[1].strip().lower()


def _save_upload(file_storage, prefix: str) -> tuple[str, Path, int]:
    """Safely save an uploaded file with a UUID prefix and return (original_name, path, byte_size)."""
    original_name = secure_filename(file_storage.filename or "") or f"{prefix}_upload"
    unique_name = f"{prefix}_{uuid.uuid4().hex}_{original_name}"
    dest_path = UPLOAD_DIR / unique_name
    file_storage.save(str(dest_path))
    size_bytes = dest_path.stat().st_size
    return original_name, dest_path, size_bytes


def _safe_remove_file(path: Path) -> None:
    """Delete a file from disk if it exists, ignoring filesystem errors."""
    try:
        if path.exists() and path.is_file():
            path.unlink()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Health & Model Status
# ---------------------------------------------------------------------------


@app.route("/api/health", methods=["GET"])
def api_health():
    """Report backend status and pretrained AI model readiness."""
    model_status = image_detector.get_status()
    return (
        jsonify(
            {
                "status": "ok" if model_status["ready"] else "degraded",
                "model": model_status,
            }
        ),
        200,
    )


# ---------------------------------------------------------------------------
# Image & Video AI Detection Endpoints
# ---------------------------------------------------------------------------


@app.route("/api/detect/image", methods=["POST"])
@login_required
def api_detect_image():
    """Validate an uploaded image, analyze it with the pretrained AI model, and persist result."""
    if "file" not in request.files:
        return jsonify({"error": "No image file provided in the 'file' field."}), 400

    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Please select an image file to upload."}), 400

    ext = _get_extension(uploaded.filename)
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return (
            jsonify(
                {
                    "error": "Unsupported image format. Allowed formats: JPG, JPEG, PNG, WEBP."
                }
            ),
            400,
        )

    original_name, saved_path, file_size = _save_upload(uploaded, "img")

    if file_size == 0:
        _safe_remove_file(saved_path)
        return jsonify({"error": "Uploaded image file is empty."}), 400

    if file_size > MAX_IMAGE_BYTES:
        _safe_remove_file(saved_path)
        return jsonify({"error": "Image exceeds the 15 MB maximum file size."}), 413

    # Verify image integrity using Pillow before passing to AI model
    try:
        with Image.open(saved_path) as check_img:
            check_img.verify()
    except (UnidentifiedImageError, OSError, ValueError):
        _safe_remove_file(saved_path)
        return (
            jsonify(
                {
                    "error": "Uploaded file is not a valid or readable image."
                }
            ),
            400,
        )

    try:
        result = image_detector.analyze_image(str(saved_path))
    except ModelUnavailableError as exc:
        _safe_remove_file(saved_path)
        return (
            jsonify(
                {
                    "error": "AI detection model is currently unavailable.",
                    "details": str(exc),
                }
            ),
            503,
        )
    except Exception as exc:
        _safe_remove_file(saved_path)
        return jsonify({"error": f"Failed to analyze image: {exc}"}), 500

    record = create_detection_record(
        user_id=g.current_user["id"],
        media_type="image",
        file_name=original_name,
        stored_filename=saved_path.name,
        file_size=file_size,
        verdict=result["verdict"],
        confidence=result["confidence"],
        ai_probability=result["ai_probability"],
        real_probability=result["real_probability"],
        model_name=result["model_name"],
        analysis_details=result["analysis_details"],
    )

    return jsonify({"message": "Image analysis complete.", "detection": record}), 200


@app.route("/api/detect/video", methods=["POST"])
@login_required
def api_detect_video():
    """Validate an uploaded video, extract frames, run AI frame analysis, and persist result."""
    if "file" not in request.files:
        return jsonify({"error": "No video file provided in the 'file' field."}), 400

    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Please select a video file to upload."}), 400

    ext = _get_extension(uploaded.filename)
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return (
            jsonify(
                {
                    "error": "Unsupported video format. Allowed formats: MP4, MOV, WEBM."
                }
            ),
            400,
        )

    original_name, saved_path, file_size = _save_upload(uploaded, "vid")

    if file_size == 0:
        _safe_remove_file(saved_path)
        return jsonify({"error": "Uploaded video file is empty."}), 400

    if file_size > MAX_VIDEO_BYTES:
        _safe_remove_file(saved_path)
        return jsonify({"error": "Video exceeds the 50 MB maximum file size."}), 413

    try:
        result = video_detector.analyze_video(str(saved_path))
    except ModelUnavailableError as exc:
        _safe_remove_file(saved_path)
        return (
            jsonify(
                {
                    "error": "AI detection model is currently unavailable.",
                    "details": str(exc),
                }
            ),
            503,
        )
    except ValueError as exc:
        _safe_remove_file(saved_path)
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        _safe_remove_file(saved_path)
        return jsonify({"error": f"Failed to analyze video: {exc}"}), 500

    record = create_detection_record(
        user_id=g.current_user["id"],
        media_type="video",
        file_name=original_name,
        stored_filename=saved_path.name,
        file_size=file_size,
        verdict=result["verdict"],
        confidence=result["confidence"],
        ai_probability=result["ai_probability"],
        real_probability=result["real_probability"],
        model_name=result["model_name"],
        analysis_details=result["analysis_details"],
    )

    return jsonify({"message": "Video analysis complete.", "detection": record}), 200


# ---------------------------------------------------------------------------
# Dashboard, History, and Report Download Endpoints
# ---------------------------------------------------------------------------


@app.route("/api/dashboard", methods=["GET"])
@login_required
def api_dashboard():
    """Return user statistics and recent detection records."""
    stats = get_dashboard_stats(g.current_user["id"])
    return jsonify(stats), 200


@app.route("/api/history", methods=["GET"])
@login_required
def api_history():
    """Return searchable and filterable detection history for the logged-in user."""
    search = request.args.get("search", "")
    media_type = request.args.get("media_type", "all").lower()
    verdict = request.args.get("verdict", "all")
    items = query_history(
        user_id=g.current_user["id"],
        search=search,
        media_type=media_type,
        verdict=verdict,
    )
    return jsonify({"items": items, "total": len(items)}), 200


@app.route("/api/history/<int:detection_id>", methods=["GET"])
@login_required
def api_history_detail(detection_id: int):
    """Fetch complete details for a single detection record."""
    record = get_detection_by_id(g.current_user["id"], detection_id)
    if not record:
        return jsonify({"error": "Detection record not found."}), 404
    return jsonify({"detection": record}), 200


@app.route("/api/history/<int:detection_id>", methods=["DELETE"])
@login_required
def api_history_delete(detection_id: int):
    """Delete a detection record owned by the logged-in user."""
    stored_filename = delete_detection_record(g.current_user["id"], detection_id)
    if stored_filename is None:
        return jsonify({"error": "Detection record not found."}), 404

    _safe_remove_file(UPLOAD_DIR / stored_filename)
    return jsonify({"message": "Detection record deleted."}), 200


@app.route("/api/report/<int:detection_id>", methods=["GET"])
@login_required
def api_download_report(detection_id: int):
    """Download a structured TXT or JSON forensic report for a detection record."""
    record = get_detection_by_id(g.current_user["id"], detection_id)
    if not record:
        return jsonify({"error": "Detection record not found."}), 404

    fmt = request.args.get("format", "txt").lower()
    base_slug = secure_filename(Path(record["file_name"]).stem) or f"detection_{detection_id}"

    if fmt == "json":
        # Strip base64 thumbnails from exported JSON to keep report clean and readable
        export_record = json.loads(json.dumps(record))
        frames = export_record.get("analysis_details", {}).get("frames")
        if isinstance(frames, list):
            for frame in frames:
                frame.pop("thumbnail", None)
        body = json.dumps(export_record, indent=2)
        return Response(
            body,
            mimetype="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="TruthLens_Report_{base_slug}_{detection_id}.json"'
            },
        )

    # Human-readable forensic TXT report
    details = record.get("analysis_details", {})
    lines = [
        "====================================================================",
        "               TRUTHLENS AI - MEDIA FORENSIC REPORT                 ",
        "====================================================================",
        f"Report ID        : #{record['id']}",
        f"Analyzed By      : {g.current_user['full_name']} ({g.current_user['email']})",
        f"Date (UTC)       : {record['created_at']}",
        f"Media Type       : {record['media_type'].upper()}",
        f"File Name        : {record['file_name']}",
        f"File Size        : {record['file_size']} bytes",
        f"AI Model         : {record['model_name']}",
        "--------------------------------------------------------------------",
        f"OVERALL VERDICT  : {record['verdict']}",
        f"Confidence Score : {record['confidence']}%",
        f"AI Probability   : {record['ai_probability']}%",
        f"Real Probability : {record['real_probability']}%",
        "--------------------------------------------------------------------",
        "SUMMARY:",
        details.get("summary", "N/A"),
        "",
        "TECHNICAL DETAILS:",
    ]

    if record["media_type"] == "image":
        forensics = details.get("forensics", {})
        exif = details.get("exif", {})
        lines.extend(
            [
                f"  Dimensions         : {details.get('dimensions', 'Unknown')}",
                f"  Image Format       : {details.get('format', 'Unknown')}",
                f"  Processing Time    : {details.get('processing_time_ms', 0)} ms",
                f"  Regional Spread    : {details.get('regional_spread_percent', 0)}%",
                f"  ELA Mean Diff      : {forensics.get('ela_mean_diff', 'N/A')}",
                f"  Laplacian Variance : {forensics.get('laplacian_variance', 'N/A')}",
                f"  EXIF Present       : {exif.get('has_exif', False)}",
                f"  EXIF Software      : {exif.get('software') or 'None detected'}",
                f"  EXIF Camera        : {exif.get('camera_make') or ''} {exif.get('camera_model') or ''}".strip(),
            ]
        )
        regional = details.get("regional_analysis") or []
        if regional:
            lines.append("")
            lines.append("REGIONAL CONSISTENCY BREAKDOWN:")
            for reg in regional:
                lines.append(
                    f"  - {reg['region']:<12}: AI {reg['ai_probability']}% | Real {reg['real_probability']}%"
                )
    else:
        lines.extend(
            [
                f"  Resolution         : {details.get('resolution', 'Unknown')}",
                f"  FPS                : {details.get('fps', 0)}",
                f"  Duration           : {details.get('duration_seconds', 0)} s",
                f"  Frames Analyzed    : {details.get('frames_analyzed', 0)}",
                f"  AI-Flagged Frames  : {details.get('ai_flagged_frames', 0)}",
                f"  Real-Flagged Frames: {details.get('real_flagged_frames', 0)}",
                f"  Processing Time    : {details.get('processing_time_ms', 0)} ms",
            ]
        )
        frames = details.get("frames") or []
        if frames:
            lines.append("")
            lines.append("FRAME-BY-FRAME ANALYSIS:")
            for fr in frames:
                lines.append(
                    f"  - Sample #{fr['sample_number']:02d} (Frame {fr['frame_index']} @ {fr['timestamp_formatted']}): "
                    f"{fr['verdict']} | Confidence {fr['confidence']}% "
                    f"(AI {fr['ai_probability']}% / Real {fr['real_probability']}%)"
                )

    lines.extend(
        [
            "",
            "--------------------------------------------------------------------",
            details.get("disclaimer", ""),
            "====================================================================",
        ]
    )

    return Response(
        "\n".join(lines),
        mimetype="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="TruthLens_Report_{base_slug}_{detection_id}.txt"'
        },
    )


# ---------------------------------------------------------------------------
# Frontend Static Page Routes
# ---------------------------------------------------------------------------


@app.route("/")
def serve_index():
    """Serve the landing page."""
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.route("/<path:filename>")
def serve_frontend_files(filename: str):
    """Serve HTML pages, CSS, JS, and assets from the frontend directory."""
    if filename.startswith("api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    target = FRONTEND_DIR / filename
    if target.exists() and target.is_file():
        return send_from_directory(str(FRONTEND_DIR), filename)
    return send_from_directory(str(FRONTEND_DIR), "index.html")


if __name__ == "__main__":
    host = os.environ.get("TRUTHLENS_HOST", "127.0.0.1")
    port = int(os.environ.get("TRUTHLENS_PORT", "5000"))
    print(f"Starting TruthLens AI server on http://{host}:{port}")
    app.run(host=host, port=port, debug=False)
