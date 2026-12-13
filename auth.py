"""
Authentication and user profile management for TruthLens AI.
Provides secure password hashing (Werkzeug), signed bearer tokens (itsdangerous),
account registration, login, password reset, profile updates, and password changes.
"""

import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from functools import wraps

from flask import Blueprint, g, jsonify, request
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from werkzeug.security import check_password_hash, generate_password_hash

from database import get_db_connection, serialize_user, utc_now_iso

auth_bp = Blueprint("auth", __name__, url_prefix="/api/auth")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SECRET_KEY_FILE = os.path.join(BASE_DIR, ".secret_key")
TOKEN_MAX_AGE_SECONDS = 60 * 60 * 24 * 7  # 7 days

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _load_or_create_secret_key() -> str:
    """Read secret key from env or local file so tokens remain valid across server restarts."""
    env_key = os.environ.get("TRUTHLENS_SECRET_KEY")
    if env_key:
        return env_key

    if os.path.exists(SECRET_KEY_FILE):
        with open(SECRET_KEY_FILE, "r", encoding="utf-8") as fh:
            key = fh.read().strip()
            if key:
                return key

    new_key = secrets.token_hex(32)
    with open(SECRET_KEY_FILE, "w", encoding="utf-8") as fh:
        fh.write(new_key)
    return new_key


SECRET_KEY = _load_or_create_secret_key()
_serializer = URLSafeTimedSerializer(SECRET_KEY, salt="truthlens-auth-token")


def create_access_token(user_id: int, email: str) -> str:
    """Generate a signed, time-limited authentication token."""
    return _serializer.dumps({"uid": user_id, "email": email})


def verify_access_token(token: str):
    """Validate token signature and expiry; returns payload dict or None."""
    try:
        return _serializer.loads(token, max_age=TOKEN_MAX_AGE_SECONDS)
    except (BadSignature, SignatureExpired):
        return None


def _extract_bearer_token() -> str:
    """Read Bearer token from the Authorization header or query parameter (for downloads)."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    query_token = request.args.get("token", "").strip()
    return query_token


def login_required(fn):
    """Protect an API route by requiring a valid signed user token."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        token = _extract_bearer_token()
        if not token:
            return jsonify({"error": "Authentication required. Please log in."}), 401

        payload = verify_access_token(token)
        if not payload or "uid" not in payload:
            return jsonify({"error": "Session expired or invalid. Please log in again."}), 401

        conn = get_db_connection()
        try:
            row = conn.execute(
                "SELECT * FROM users WHERE id = ?", (payload["uid"],)
            ).fetchone()
        finally:
            conn.close()

        if not row:
            return jsonify({"error": "User account not found."}), 401

        g.current_user = row
        return fn(*args, **kwargs)

    return wrapper


def _validate_password(password: str) -> str | None:
    """Return an error string if password does not meet security rules, else None."""
    if not password or len(password) < 8:
        return "Password must be at least 8 characters long."
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        return "Password must contain at least one letter and one number."
    return None


@auth_bp.route("/signup", methods=["POST"])
def signup():
    """Register a new user account in SQLite."""
    data = request.get_json(silent=True) or {}
    full_name = (data.get("full_name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    organization = (data.get("organization") or "").strip()

    if len(full_name) < 2:
        return jsonify({"error": "Full name must be at least 2 characters."}), 400
    if not EMAIL_REGEX.match(email):
        return jsonify({"error": "Please enter a valid email address."}), 400

    pw_error = _validate_password(password)
    if pw_error:
        return jsonify({"error": pw_error}), 400

    now = utc_now_iso()
    password_hash = generate_password_hash(password)

    conn = get_db_connection()
    try:
        existing = conn.execute(
            "SELECT id FROM users WHERE email = ?", (email,)
        ).fetchone()
        if existing:
            return jsonify({"error": "An account with this email already exists."}), 409

        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO users (full_name, email, password_hash, role, organization, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (full_name, email, password_hash, "Security Analyst", organization, now, now),
        )
        user_id = cursor.lastrowid
        conn.commit()
        user_row = conn.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    finally:
        conn.close()

    token = create_access_token(user_id, email)
    return jsonify(
        {
            "message": "Account created successfully.",
            "token": token,
            "user": serialize_user(user_row),
        }
    ), 201


@auth_bp.route("/login", methods=["POST"])
def login():
    """Authenticate an existing user with email and password."""
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not EMAIL_REGEX.match(email) or not password:
        return jsonify({"error": "Valid email and password are required."}), 400

    conn = get_db_connection()
    try:
        user_row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email,)
        ).fetchone()
    finally:
        conn.close()

    if not user_row or not check_password_hash(user_row["password_hash"], password):
        return jsonify({"error": "Invalid email or password."}), 401

    token = create_access_token(user_row["id"], user_row["email"])
    return jsonify(
        {
            "message": "Login successful.",
            "token": token,
            "user": serialize_user(user_row),
        }
    ), 200


@auth_bp.route("/forgot-password", methods=["POST"])
def forgot_password():
    """
    Generate a 6-digit password reset code valid for 15 minutes.
    Because TruthLens AI runs locally without an external SMTP server, the generated
    temporary reset code is returned in the response for local verification.
    """
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()

    if not EMAIL_REGEX.match(email):
        return jsonify({"error": "Please enter a valid email address."}), 400

    conn = get_db_connection()
    try:
        user_row = conn.execute(
            "SELECT id, email FROM users WHERE email = ?", (email,)
        ).fetchone()
        if not user_row:
            return jsonify({"error": "No account found with that email address."}), 404

        reset_code = f"{secrets.randbelow(900000) + 100000}"
        now_dt = datetime.now(timezone.utc)
        expires_at = (now_dt + timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
        created_at = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Invalidate older unused reset codes for this user
        conn.execute(
            "UPDATE password_resets SET used = 1 WHERE user_id = ? AND used = 0",
            (user_row["id"],),
        )
        conn.execute(
            """
            INSERT INTO password_resets (user_id, reset_code, expires_at, used, created_at)
            VALUES (?, ?, ?, 0, ?)
            """,
            (user_row["id"], reset_code, expires_at, created_at),
        )
        conn.commit()
    finally:
        conn.close()

    return jsonify(
        {
            "message": (
                "Reset code generated (valid for 15 minutes). "
                "Local server mode: no SMTP email server is configured, so use the verification code below."
            ),
            "demo_reset_code": reset_code,
            "expires_in_minutes": 15,
        }
    ), 200


@auth_bp.route("/reset-password", methods=["POST"])
def reset_password():
    """Verify a 6-digit reset code and update the user's password."""
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    reset_code = (data.get("reset_code") or "").strip()
    new_password = data.get("new_password") or ""

    if not EMAIL_REGEX.match(email) or not reset_code:
        return jsonify({"error": "Email and reset verification code are required."}), 400

    pw_error = _validate_password(new_password)
    if pw_error:
        return jsonify({"error": pw_error}), 400

    now_iso = utc_now_iso()
    conn = get_db_connection()
    try:
        user_row = conn.execute(
            "SELECT id FROM users WHERE email = ?", (email,)
        ).fetchone()
        if not user_row:
            return jsonify({"error": "Account not found."}), 404

        reset_row = conn.execute(
            """
            SELECT * FROM password_resets
            WHERE user_id = ? AND reset_code = ? AND used = 0
            ORDER BY id DESC LIMIT 1
            """,
            (user_row["id"], reset_code),
        ).fetchone()

        if not reset_row:
            return jsonify({"error": "Invalid or already used reset code."}), 400

        if reset_row["expires_at"] < now_iso:
            return jsonify({"error": "Reset code has expired. Please request a new one."}), 400

        new_hash = generate_password_hash(new_password)
        conn.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
            (new_hash, now_iso, user_row["id"]),
        )
        conn.execute(
            "UPDATE password_resets SET used = 1 WHERE id = ?",
            (reset_row["id"],),
        )
        conn.commit()
    finally:
        conn.close()

    return jsonify({"message": "Password has been reset successfully. You can now log in."}), 200


@auth_bp.route("/me", methods=["GET"])
@login_required
def get_me():
    """Return the authenticated user's profile."""
    return jsonify({"user": serialize_user(g.current_user)}), 200


@auth_bp.route("/profile", methods=["PUT"])
@login_required
def update_profile():
    """Update the authenticated user's profile details."""
    data = request.get_json(silent=True) or {}
    full_name = (data.get("full_name") or "").strip()
    email = (data.get("email") or g.current_user["email"]).strip().lower()
    role = (data.get("role") or g.current_user["role"]).strip()
    organization = (data.get("organization") or "").strip()

    if len(full_name) < 2:
        return jsonify({"error": "Full name must be at least 2 characters."}), 400
    if not EMAIL_REGEX.match(email):
        return jsonify({"error": "Please enter a valid email address."}), 400
    if not role:
        role = "Security Analyst"

    now = utc_now_iso()
    conn = get_db_connection()
    try:
        conflict = conn.execute(
            "SELECT id FROM users WHERE email = ? AND id != ?",
            (email, g.current_user["id"]),
        ).fetchone()
        if conflict:
            return jsonify({"error": "Another account already uses this email."}), 409

        conn.execute(
            """
            UPDATE users
            SET full_name = ?, email = ?, role = ?, organization = ?, updated_at = ?
            WHERE id = ?
            """,
            (full_name, email, role, organization, now, g.current_user["id"]),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM users WHERE id = ?", (g.current_user["id"],)
        ).fetchone()
    finally:
        conn.close()

    new_token = create_access_token(updated["id"], updated["email"])
    return jsonify(
        {
            "message": "Profile updated successfully.",
            "token": new_token,
            "user": serialize_user(updated),
        }
    ), 200


@auth_bp.route("/change-password", methods=["PUT"])
@login_required
def change_password():
    """Change the authenticated user's password after verifying current password."""
    data = request.get_json(silent=True) or {}
    current_password = data.get("current_password") or ""
    new_password = data.get("new_password") or ""

    if not check_password_hash(g.current_user["password_hash"], current_password):
        return jsonify({"error": "Current password is incorrect."}), 400

    pw_error = _validate_password(new_password)
    if pw_error:
        return jsonify({"error": pw_error}), 400

    if current_password == new_password:
        return jsonify({"error": "New password must be different from your current password."}), 400

    now = utc_now_iso()
    new_hash = generate_password_hash(new_password)
    conn = get_db_connection()
    try:
        conn.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
            (new_hash, now, g.current_user["id"]),
        )
        conn.commit()
    finally:
        conn.close()

    return jsonify({"message": "Password changed successfully."}), 200


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():
    """Confirm logout so client clears its stored token."""
    return jsonify({"message": "Logged out successfully."}), 200
