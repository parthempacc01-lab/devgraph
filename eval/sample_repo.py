"""Creates a realistic multi-file Python repository with AST call chains and Git commit history."""

from __future__ import annotations

import json
from pathlib import Path

REPO_FILES: dict[str, str] = {
    "auth/__init__.py": '"""Authentication and session management package."""\n',
    "auth/errors.py": '''"""Authentication exception hierarchy."""


class AuthError(Exception):
    """Base authentication error."""


class ExpiredTokenError(AuthError):
    """Raised when a JWT token has passed its exp claim."""


class InvalidSignatureError(AuthError):
    """Raised when HMAC signature validation fails."""
''',
    "auth/jwt.py": '''"""JWT parsing and signing utilities."""

import hashlib
import hmac
import json
import time

from auth.errors import ExpiredTokenError, InvalidSignatureError


class TokenManager:
    """Manages issuing, decoding, and verifying signed JWT-like tokens."""

    def __init__(self, secret_key: str, ttl_seconds: int = 3600) -> None:
        self.secret_key = secret_key
        self.ttl_seconds = ttl_seconds

    def issue_token(self, user_id: str, role: str = "member") -> str:
        """Issue a signed token with expiry timestamp."""
        payload = {"sub": user_id, "role": role, "exp": int(time.time()) + self.ttl_seconds}
        raw = json.dumps(payload, sort_keys=True)
        sig = hmac.new(self.secret_key.encode(), raw.encode(), hashlib.sha256).hexdigest()
        return f"{raw}.{sig}"

    def parse_token(self, token: str, clock_skew: int = 5) -> dict:
        """Decode token, verify HMAC signature, and enforce expiry with clock skew."""
        if "." not in token:
            raise InvalidSignatureError("Malformed token format")
        raw, sig = token.rsplit(".", 1)
        expected = hmac.new(self.secret_key.encode(), raw.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            raise InvalidSignatureError("Signature mismatch")
        payload = json.loads(raw)
        if int(payload.get("exp", 0)) + clock_skew < int(time.time()):
            raise ExpiredTokenError("Token expired")
        return payload


def verify_bearer_token(manager: TokenManager, auth_header: str) -> dict:
    """Extract and validate a Bearer authorization header."""
    if not auth_header.startswith("Bearer "):
        raise InvalidSignatureError("Missing Bearer prefix")
    token = auth_header.split(" ", 1)[1].strip()
    return manager.parse_token(token)
''',
    "auth/session.py": '''"""Session verification and refresh workflows."""

from auth.jwt import TokenManager, verify_bearer_token


def verify_user(manager: TokenManager, auth_header: str) -> str:
    """Validate incoming request header and return the authenticated user ID."""
    claims = verify_bearer_token(manager, auth_header)
    return str(claims["sub"])


def refresh_session(manager: TokenManager, auth_header: str) -> str:
    """Verify an existing session token and mint a fresh token."""
    user_id = verify_user(manager, auth_header)
    return manager.issue_token(user_id=user_id)
''',
    "rate_limit/limiter.py": '''"""Sliding-window rate limiter with burst allowance."""

import time

from rate_limit.store import RateLimitStore


class RateLimitExceeded(Exception):
    """Raised when a client exceeds the configured request quota."""


class SlidingWindowLimiter:
    """Enforces per-client request quotas using a sliding time window."""

    def __init__(self, store: RateLimitStore, limit: int = 100, window_seconds: int = 60) -> None:
        self.store = store
        self.limit = limit
        self.window_seconds = window_seconds

    def allow_request(self, client_key: str) -> bool:
        """Record a hit and raise RateLimitExceeded if over quota."""
        now = time.time()
        cutoff = now - self.window_seconds
        count = self.store.prune_and_count(client_key, cutoff=cutoff, current_ts=now)
        if count > self.limit:
            raise RateLimitExceeded(f"Quota exceeded for {client_key}")
        return True
''',
    "rate_limit/store.py": '''"""In-memory and Redis-compatible counter storage for rate limiting."""


class RateLimitStore:
    """Stores sorted timestamps per client key."""

    def __init__(self) -> None:
        self._buckets: dict[str, list[float]] = {}

    def prune_and_count(self, client_key: str, cutoff: float, current_ts: float) -> int:
        """Evict expired timestamps older than cutoff and append current timestamp."""
        entries = [ts for ts in self._buckets.get(client_key, []) if ts >= cutoff]
        entries.append(current_ts)
        self._buckets[client_key] = entries
        return len(entries)

    def reset_client(self, client_key: str) -> None:
        """Clear all recorded hits for a client."""
        self._buckets.pop(client_key, None)
''',
    "billing/invoices.py": '''"""Invoice calculation, tax rules, and ledger persistence."""

from db.repository import LedgerRepository
from services.notifications import emit_audit_event


def calculate_tax(subtotal_cents: int, tax_rate: float) -> int:
    """Compute integer tax cents using round-half-up rounding."""
    if subtotal_cents < 0:
        raise ValueError("Subtotal cannot be negative")
    return round(subtotal_cents * tax_rate)


def build_invoice(user_id: str, subtotal_cents: int, tax_rate: float = 0.08) -> dict:
    """Construct an invoice payload with tax and total cents."""
    tax_cents = calculate_tax(subtotal_cents, tax_rate)
    return {
        "user_id": user_id,
        "subtotal_cents": subtotal_cents,
        "tax_cents": tax_cents,
        "total_cents": subtotal_cents + tax_cents,
    }


def finalize_invoice(repo: LedgerRepository, user_id: str, subtotal_cents: int) -> dict:
    """Create invoice, persist ledger entry, and emit an audit event."""
    invoice = build_invoice(user_id=user_id, subtotal_cents=subtotal_cents)
    repo.save_invoice(invoice)
    emit_audit_event(event_type="invoice.finalized", actor=user_id, payload=invoice)
    return invoice
''',
    "billing/checkout.py": '''"""Checkout orchestration linking auth, rate limits, and invoicing."""

from auth.session import verify_user
from billing.invoices import finalize_invoice
from db.repository import LedgerRepository
from rate_limit.limiter import SlidingWindowLimiter


def process_checkout(
    token_manager,
    limiter: SlidingWindowLimiter,
    repo: LedgerRepository,
    auth_header: str,
    amount_cents: int,
) -> dict:
    """Authenticate caller, enforce rate limit, and finalize checkout invoice."""
    user_id = verify_user(token_manager, auth_header)
    limiter.allow_request(f"checkout:{user_id}")
    return finalize_invoice(repo=repo, user_id=user_id, subtotal_cents=amount_cents)
''',
    "db/repository.py": '''"""In-memory repository storing finalized billing invoices."""


class LedgerRepository:
    """Persists billing records and exposes lookup helpers."""

    def __init__(self) -> None:
        self._records: list[dict] = []

    def save_invoice(self, invoice: dict) -> None:
        """Append a finalized invoice dictionary to the ledger."""
        self._records.append(invoice)

    def list_user_invoices(self, user_id: str) -> list[dict]:
        """Return all invoices belonging to a specific user."""
        return [rec for rec in self._records if rec.get("user_id") == user_id]
''',
    "services/notifications.py": '''"""Audit event emission and webhook dispatching."""


def enqueue_webhook(event_type: str, payload: dict) -> dict:
    """Format an outbound webhook delivery envelope."""
    return {"event": event_type, "payload": payload, "status": "queued"}


def emit_audit_event(event_type: str, actor: str, payload: dict) -> dict:
    """Record an audit event and enqueue downstream webhook notification."""
    enriched = {"actor": actor, **payload}
    return enqueue_webhook(event_type=event_type, payload=enriched)
''',
    "api/dependencies.py": '''"""FastAPI dependency injection providers."""

from auth.jwt import TokenManager
from auth.session import verify_user
from db.repository import LedgerRepository


def get_token_manager() -> TokenManager:
    """Provide configured TokenManager instance."""
    return TokenManager(secret_key="local-dev-secret", ttl_seconds=3600)


def get_ledger_repo() -> LedgerRepository:
    """Provide LedgerRepository instance."""
    return LedgerRepository()


def get_current_user(auth_header: str) -> str:
    """Dependency wrapper resolving the authenticated user ID from header."""
    manager = get_token_manager()
    return verify_user(manager, auth_header)
''',
    "api/routes.py": '''"""HTTP route handlers for checkout, session refresh, and invoices."""

from api.dependencies import get_current_user, get_ledger_repo, get_token_manager
from auth.session import refresh_session
from billing.checkout import process_checkout
from rate_limit.limiter import SlidingWindowLimiter
from rate_limit.store import RateLimitStore


def checkout_endpoint(auth_header: str, amount_cents: int) -> dict:
    """Handle POST /checkout requests."""
    manager = get_token_manager()
    repo = get_ledger_repo()
    limiter = SlidingWindowLimiter(store=RateLimitStore())
    return process_checkout(
        token_manager=manager,
        limiter=limiter,
        repo=repo,
        auth_header=auth_header,
        amount_cents=amount_cents,
    )


def refresh_endpoint(auth_header: str) -> dict:
    """Handle POST /auth/refresh requests."""
    manager = get_token_manager()
    new_token = refresh_session(manager, auth_header)
    return {"access_token": new_token}


def list_invoices_endpoint(auth_header: str) -> list[dict]:
    """Handle GET /invoices requests for the current authenticated user."""
    user_id = get_current_user(auth_header)
    repo = get_ledger_repo()
    return repo.list_user_invoices(user_id)
''',
}

SYNTHETIC_COMMITS = [
    {
        "commit_hash": "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
        "short_hash": "a1b2c3d",
        "parent_hashes": ["0000000000000000000000000000000000000001"],
        "author": "Alice Chen",
        "timestamp": "2026-10-12",
        "message": "Fix JWT expiry edge case by adding clock_skew tolerance in parse_token",
        "changed_files": ["auth/jwt.py"],
        "hunks": [
            {
                "file_path": "auth/jwt.py",
                "old_start": 25,
                "old_lines": 5,
                "new_start": 25,
                "new_lines": 12,
                "patch": "@@ -25,5 +25,12 @@\n+    def parse_token(self, token: str, clock_skew: int = 5) -> dict:\n+        if int(payload.get('exp', 0)) + clock_skew < int(time.time()):",
            }
        ],
    },
    {
        "commit_hash": "b2c3d4e5f60718293a4b5c6d7e8f90123456789a",
        "short_hash": "b2c3d4e",
        "parent_hashes": ["a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"],
        "author": "Marcus Patel",
        "timestamp": "2026-10-18",
        "message": "Switch rate limiter from fixed window to sliding window eviction in allow_request",
        "changed_files": ["rate_limit/limiter.py", "rate_limit/store.py"],
        "hunks": [
            {
                "file_path": "rate_limit/limiter.py",
                "old_start": 18,
                "old_lines": 6,
                "new_start": 18,
                "new_lines": 8,
                "patch": "@@ -18,6 +18,8 @@\n+    def allow_request(self, client_key: str) -> bool:\n+        cutoff = now - self.window_seconds",
            },
            {
                "file_path": "rate_limit/store.py",
                "old_start": 9,
                "old_lines": 5,
                "new_start": 9,
                "new_lines": 7,
                "patch": "@@ -9,5 +9,7 @@\n+    def prune_and_count(self, client_key: str, cutoff: float, current_ts: float) -> int:",
            },
        ],
    },
    {
        "commit_hash": "c3d4e5f60718293a4b5c6d7e8f90123456789abc",
        "short_hash": "c3d4e5f",
        "parent_hashes": ["b2c3d4e5f60718293a4b5c6d7e8f90123456789a"],
        "author": "Elena Rostova",
        "timestamp": "2026-10-25",
        "message": "Guard calculate_tax against negative subtotal regression",
        "changed_files": ["billing/invoices.py"],
        "hunks": [
            {
                "file_path": "billing/invoices.py",
                "old_start": 7,
                "old_lines": 3,
                "new_start": 7,
                "new_lines": 6,
                "patch": "@@ -7,3 +7,6 @@\n+    if subtotal_cents < 0:\n+        raise ValueError('Subtotal cannot be negative')",
            }
        ],
    },
    {
        "commit_hash": "d4e5f60718293a4b5c6d7e8f90123456789abcde",
        "short_hash": "d4e5f60",
        "parent_hashes": ["c3d4e5f60718293a4b5c6d7e8f90123456789abc"],
        "author": "Alice Chen",
        "timestamp": "2026-11-02",
        "message": "Emit audit event webhook after persisting invoice in finalize_invoice",
        "changed_files": ["billing/invoices.py", "services/notifications.py"],
        "hunks": [
            {
                "file_path": "billing/invoices.py",
                "old_start": 22,
                "old_lines": 4,
                "new_start": 22,
                "new_lines": 6,
                "patch": "@@ -22,4 +22,6 @@\n+    emit_audit_event(event_type='invoice.finalized', actor=user_id, payload=invoice)",
            },
            {
                "file_path": "services/notifications.py",
                "old_start": 9,
                "old_lines": 4,
                "new_start": 9,
                "new_lines": 5,
                "patch": "@@ -9,4 +9,5 @@\n+def emit_audit_event(event_type: str, actor: str, payload: dict) -> dict:",
            },
        ],
    },
    {
        "commit_hash": "e5f60718293a4b5c6d7e8f90123456789abcdef0",
        "short_hash": "e5f6071",
        "parent_hashes": ["d4e5f60718293a4b5c6d7e8f90123456789abcde"],
        "author": "Marcus Patel",
        "timestamp": "2026-11-14",
        "message": "Enforce Bearer prefix check in verify_bearer_token before parse_token",
        "changed_files": ["auth/jwt.py"],
        "hunks": [
            {
                "file_path": "auth/jwt.py",
                "old_start": 38,
                "old_lines": 4,
                "new_start": 38,
                "new_lines": 6,
                "patch": "@@ -38,4 +38,6 @@\n+    if not auth_header.startswith('Bearer '):\n+        raise InvalidSignatureError('Missing Bearer prefix')",
            }
        ],
    },
]


def materialize_benchmark_repo(target_dir: Path) -> Path:
    """Write benchmark repository files and commit history sidecar to target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in REPO_FILES.items():
        fpath = target_dir / rel_path
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")

    commits_path = target_dir / ".devgraph_commits.json"
    commits_path.write_text(json.dumps(SYNTHETIC_COMMITS, indent=2), encoding="utf-8")
    return target_dir
