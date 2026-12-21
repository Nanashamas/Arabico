"""
ArabicDoc Intelligence - Authentication & Session Management Service
====================================================================
Lightweight, secure local authentication backed by SQLite:
- Salted PBKDF2-HMAC-SHA256 password hashing (260,000 iterations) with constant-time verification
  (uses stdlib hashlib/hmac/secrets; zero native compiler dependencies).
- Persistent SQLite session tokens so users stay signed in cleanly across browser refreshes.
"""

import re
import hmac
import hashlib
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple, Dict, Any

from database.db_manager import DatabaseManager
from database.models import User

EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
PBKDF2_ITERATIONS = 260_000
SESSION_TTL_DAYS = 14


class AuthService:
    """Handles user registration, credential verification, and persistent session tokens."""

    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    @staticmethod
    def hash_password(password: str) -> str:
        """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
        salt = secrets.token_hex(16)
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            PBKDF2_ITERATIONS
        )
        return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${dk.hex()}"

    @staticmethod
    def verify_password(password: str, stored_hash: str) -> bool:
        """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
        try:
            algo, iter_str, salt, expected_hex = stored_hash.split("$")
            if algo != "pbkdf2_sha256":
                return False
            dk = hashlib.pbkdf2_hmac(
                "sha256",
                password.encode("utf-8"),
                salt.encode("utf-8"),
                int(iter_str)
            )
            return hmac.compare_digest(dk.hex(), expected_hex)
        except Exception:
            return False

    def sign_up(
        self,
        full_name: str,
        email: str,
        password: str,
        confirm_password: Optional[str] = None
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """
        Register a new user and immediately create a persistent session.
        Returns (success, message, auth_payload).
        """
        clean_name = (full_name or "").strip()
        clean_email = (email or "").strip().lower()

        if len(clean_name) < 2:
            return False, "Please enter your full name (at least 2 characters).", None

        if not EMAIL_PATTERN.match(clean_email):
            return False, "Please enter a valid email address.", None

        if len(password or "") < 6:
            return False, "Password must be at least 6 characters long.", None

        if confirm_password is not None and password != confirm_password:
            return False, "Passwords do not match.", None

        existing = self.db.get_user_by_email(clean_email)
        if existing:
            return False, "An account with this email already exists. Please sign in instead.", None

        try:
            pw_hash = self.hash_password(password)
            user_id = self.db.create_user(clean_name, clean_email, pw_hash)
            user = self.db.get_user_by_id(user_id)
            token = self._issue_session_token(user_id)
            return True, "Account created successfully!", {"user": user, "token": token}
        except sqlite3.IntegrityError:
            return False, "An account with this email already exists.", None
        except Exception as e:
            return False, f"Could not create account: {e}", None

    def sign_in(self, email: str, password: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """
        Authenticate an existing user and issue a persistent session token.
        Returns (success, message, auth_payload).
        """
        clean_email = (email or "").strip().lower()
        if not clean_email or not password:
            return False, "Please enter both your email and password.", None

        user = self.db.get_user_by_email(clean_email)
        if not user or not self.verify_password(password, user.password_hash):
            return False, "Invalid email or password. Please try again.", None

        self.db.cleanup_expired_sessions()
        token = self._issue_session_token(user.id)
        return True, "Signed in successfully!", {"user": user, "token": token}

    def restore_session(self, token: Optional[str]) -> Optional[User]:
        """Restore a signed-in user from a stored session token."""
        if not token:
            return None
        return self.db.get_user_by_session_token(token)

    def sign_out(self, token: Optional[str]) -> None:
        """Revoke the active session token in SQLite."""
        if token:
            self.db.delete_session(token)

    def _issue_session_token(self, user_id: int) -> str:
        """Generate a cryptographically secure session token and store it in SQLite."""
        token = secrets.token_urlsafe(32)
        expires_at = (datetime.now(timezone.utc) + timedelta(days=SESSION_TTL_DAYS)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        self.db.create_session(token, user_id, expires_at)
        return token
