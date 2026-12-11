"""Pure-stdlib ThreadingHTTPServer API for bamboo-paper ranking, profiles, rollback, and audit."""

from __future__ import annotations

import json
import os
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .archive_db.contracts import OptimisticLockError, ProfileNotFoundError, StaleCheckpointError
from .archive_db.service import ArchiveDbService
from .folio_intake.contracts import FolioCandidate
from .paper_ranker.service import PaperRankerService
from .rank_audit.service import RankAuditService

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL database status check"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "POST", "path": "/api/paper/rank", "summary": "Score, update, audit, and commit a micro-batch"},
    {"method": "GET", "path": "/api/paper/profiles", "summary": "List normalization profiles and active checkpoint"},
    {"method": "POST", "path": "/api/paper/rollback", "summary": "Atomically roll back profile and checkpoint"},
    {"method": "GET", "path": "/api/paper/audit", "summary": "Retrieve recent commit audit entries and quarantines"},
)


class BambooPaperHttpApp:
    """Testable HTTP application dispatcher decoupled from socket transport."""

    def __init__(self, archive_db: ArchiveDbService | None = None) -> None:
        self._owns_db = archive_db is None
        self._db = archive_db or ArchiveDbService(":memory:")
        self._ranker = PaperRankerService(archive_db=self._db)
        self._audit = RankAuditService(archive_db=self._db)

    @property
    def db(self) -> ArchiveDbService:
        return self._db

    def close(self) -> None:
        if self._owns_db:
            self._db.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route a request directly and return (http_status_code, json_response_dict)."""
        parsed = urllib.parse.urlsplit(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                return self._handle_healthz()
            if upper_method == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}
            if upper_method == "GET" and path == "/api/paper/profiles":
                return self._handle_get_profiles()
            if upper_method == "GET" and path == "/api/paper/audit":
                limit_raw = query.get("limit", ["20"])[0]
                limit = max(1, min(200, int(limit_raw)))
                return self._handle_get_audit(limit)
            if upper_method == "POST" and path == "/api/paper/rank":
                return self._handle_post_rank(payload or {})
            if upper_method == "POST" and path == "/api/paper/rollback":
                return self._handle_post_rollback(payload or {})
            return HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path, "method": upper_method}
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {
                "error": "optimistic_lock_conflict",
                "expected_revision": exc.expected_revision,
                "actual_revision": exc.actual_revision,
                "detail": str(exc),
            }
        except StaleCheckpointError as exc:
            return HTTPStatus.CONFLICT, {
                "error": "stale_checkpoint_rejected",
                "checkpoint_profile_version": exc.checkpoint_profile_version,
                "active_profile_version": exc.active_profile_version,
                "detail": str(exc),
            }
        except ProfileNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "profile_or_checkpoint_not_found", "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

    def _handle_healthz(self) -> tuple[int, dict[str, Any]]:
        active_profile = self._db.get_active_profile()
        active_ckpt = self._db.get_active_checkpoint()
        return HTTPStatus.OK, {
            "status": "ok",
            "service": "bamboo-paper-rank",
            "db_revision": self._db.get_current_revision(),
            "active_profile_version": active_profile.profile_version,
            "active_checkpoint_id": active_ckpt.checkpoint_id,
        }

    def _handle_get_profiles(self) -> tuple[int, dict[str, Any]]:
        return HTTPStatus.OK, {
            "db_revision": self._db.get_current_revision(),
            "active_profile": self._db.get_active_profile().to_dict(),
            "active_checkpoint": self._db.get_active_checkpoint().to_dict(),
            "profiles": [p.to_dict() for p in self._db.list_profiles()],
            "checkpoints": [c.to_dict() for c in self._db.list_checkpoints()],
        }

    def _handle_get_audit(self, limit: int) -> tuple[int, dict[str, Any]]:
        commits = self._db.list_recent_commits(limit=limit)
        quarantines = self._db.list_quarantined_lots(limit=limit)
        rollbacks = self._db.list_rollback_events(limit=limit)
        return HTTPStatus.OK, {
            "db_revision": self._db.get_current_revision(),
            "commit_count": len(commits),
            "quarantined_count": len(quarantines),
            "rollback_count": len(rollbacks),
            "commits": [c.to_dict() for c in commits],
            "quarantined_lots": [q.to_dict() for q in quarantines],
            "rollback_events": [r.to_dict() for r in rollbacks],
        }

    def _handle_post_rank(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_list = body.get("candidates")
        if not isinstance(raw_list, list):
            raise ValueError("'candidates' must be a list of candidate objects")
        candidates = [FolioCandidate.from_dict(item) for item in raw_list]
        batch_id = str(body.get("batch_id", "api-batch"))
        commit_key = str(body.get("commit_key", f"commit-{batch_id}"))
        cutoff_ts = float(body["cutoff_ts"]) if body.get("cutoff_ts") is not None else None
        profile_version = int(body["profile_version"]) if body.get("profile_version") is not None else None
        expected_revision = (
            int(body["expected_revision"]) if body.get("expected_revision") is not None else None
        )
        apply_update = bool(body.get("apply_update", True))
        top_k = int(body["top_k"]) if body.get("top_k") is not None else None
        micro_batch_size = (
            int(body["micro_batch_size"]) if body.get("micro_batch_size") is not None else None
        )
        use_archive_shards = bool(body.get("use_archive_shards", False))

        result = self._ranker.run_batch(
            batch_id=batch_id,
            raw_candidates=candidates,
            cutoff_ts=cutoff_ts,
            profile_version=profile_version,
            apply_update=apply_update,
            top_k=top_k,
            micro_batch_size=micro_batch_size,
            use_archive_shards=use_archive_shards,
        )
        outcome = self._audit.commit_with_audit(
            result,
            commit_key=commit_key,
            expected_revision=expected_revision,
        )
        status_label = "REPLAYED" if outcome.was_replayed else outcome.commit_entry.status
        return HTTPStatus.OK, {
            "status": status_label,
            "was_replayed": outcome.was_replayed,
            "db_revision": outcome.db_revision,
            "profile_version": outcome.commit_entry.profile_version,
            "checkpoint_id": outcome.commit_entry.checkpoint_id,
            "weights_verified": result.weights_verified,
            "resolution_reason": result.resolution_reason,
            "rankings": {
                qid: [row.to_dict() for row in rows] for qid, rows in result.post_rankings.items()
            },
            "audit": outcome.audit.to_dict(),
            "reduction": result.reduction.to_dict(),
            "quarantined_count": len(result.quarantined_records),
        }

    def _handle_post_rollback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "target_profile_version" not in body:
            raise ValueError("'target_profile_version' is required")
        target_ver = int(body["target_profile_version"])
        target_ckpt = (
            str(body["target_checkpoint_id"]) if body.get("target_checkpoint_id") is not None else None
        )
        reason = str(body.get("reason", "api rollback"))
        res = self._db.rollback_to_version(
            target_profile_version=target_ver,
            target_checkpoint_id=target_ckpt,
            reason=reason,
        )
        payload = res.to_dict()
        latest = self._db.list_rollback_events(limit=1)
        payload["rollback_id"] = latest[0].rollback_id if latest else None
        return HTTPStatus.OK, payload


def _make_handler(app: BambooPaperHttpApp) -> type[BaseHTTPRequestHandler]:
    class _BambooPaperHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status, body = app.dispatch("GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("JSON request body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
                return
            status, body = app.dispatch("POST", self.path, parsed)
            self._send_json(status, body)

    return _BambooPaperHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 18490,
    db_path: str | None = None,
) -> tuple[ThreadingHTTPServer, BambooPaperHttpApp]:
    """Instantiate a ThreadingHTTPServer bound to host:port backed by SQLite WAL storage."""
    resolved_db = db_path or os.environ.get("BAMBOO_RANK_DB_PATH", ":memory:")
    app = BambooPaperHttpApp(archive_db=ArchiveDbService(resolved_db))
    server = ThreadingHTTPServer((host, int(port)), _make_handler(app))
    return server, app
