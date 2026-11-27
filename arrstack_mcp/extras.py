"""
quietsnow fork additions: API access to Bazarr, Cleanuparr and Trailarr.

Upstream arrstack-mcp has curated tools for the *arr apps, download clients,
Jellyfin and Seerr, but nothing for Bazarr (subtitles), Cleanuparr (download
queue cleanup) or Trailarr (trailers). Rather than hand-write dozens of tools
per app, each one gets two:

* ``<app>_status`` — a read-only check that the URL and API key work.
* ``<app>_api``    — one call to any endpoint of that app's own REST API.

Guard rails on ``<app>_api`` (all enforced here, before anything is sent):

* The path is relative to the app's API root and may not leave it: no scheme,
  host, ``..``, ``//``, backslashes, query strings or fragments. The request can
  only ever go to the configured URL with the configured key.
* Login, logout, password, API-key and token endpoints are refused, and so is a
  request body that sets any credential-like field (api key, password, token,
  secret, auth). Credentials stay a human job.
* ``DELETE`` is refused unless ``ALLOW_DESTRUCTIVE`` is true (the same switch
  that hides the upstream delete tools).
* Credential-like fields in responses are replaced with ``<redacted>``, then the
  text goes through the server's usual redaction of configured secrets.
* A body that still contains ``<redacted>`` is refused, so settings read back
  from a GET can't be written over real secrets by sending them back whole.
* Responses are capped in size; narrow the request (filters, paging) instead.

The module is imported by ``server.py`` after its helpers exist, so it can use
the shared ``mcp`` instance, settings, logging and redaction.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

import httpx
from mcp.types import ToolAnnotations

from . import server as _s

REDACTED = "<redacted>"
MAX_OUTPUT_CHARS = 30_000
TIMEOUT = 30

ALLOWED_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")

# Field names whose values are credentials: masked on the way out, refused on the way in.
_SECRET_KEY = re.compile(
    r"(?i)(api[_-]?key|apikey|password|passwd|passphrase|secret|token|cookie|session[_-]?id|"
    r"^auth$|[_\-.]auth$|^auth[_\-.]|authorization|credential|private[_-]?key)"
)
# Endpoints that handle logins and credentials: refused for every method.
_BLOCKED_PATH = re.compile(
    r"(?i)/(auth|login|logout|signin|signout|password|passwords|apikey|api[_-]key|token|tokens|"
    r"account|accounts|users?/[^/]+/password)(/|$)"
)
_BAD_PATH = re.compile(r"[\s\\?#]|//|\.\.|%2e|%2f|%5c", re.IGNORECASE)


@dataclass(frozen=True)
class App:
    key: str
    name: str
    api_root: str  # prefix every <app>_api path is relative to
    header: str  # API key header
    url: Callable[[], str]
    api_key: Callable[[], str]
    # Writes refused here: these objects carry credentials, and a whole-object PUT
    # without them (they come back <redacted>) could erase the stored values.
    protected_writes: str = ""


APPS: dict[str, App] = {
    "bazarr": App("bazarr", "Bazarr", "/api", "X-API-KEY",
                  lambda: _s.BAZARR_URL, lambda: _s.BAZARR_API_KEY),
    "cleanuparr": App("cleanuparr", "Cleanuparr", "/api", "X-Api-Key",
                      lambda: _s.CLEANUPARR_URL, lambda: _s.CLEANUPARR_API_KEY,
                      r"(?i)^/configuration/(download_?clients?|sonarr|radarr|lidarr|readarr|whisparr|"
                      r"notifications?)(/|$)"),
    "trailarr": App("trailarr", "Trailarr", "/api/v1", "X-API-KEY",
                    lambda: _s.TRAILARR_URL, lambda: _s.TRAILARR_API_KEY,
                    r"(?i)^/connections/?([^/]+)?/?$"),
}


# ── Helpers (pure, unit-tested) ──


def check_path(path: str) -> str | None:
    """Return an error message if ``path`` is not a safe API-relative path."""
    if not isinstance(path, str) or not path.startswith("/"):
        return "path must start with '/' and be relative to the app's API root, e.g. /system/status"
    if "://" in path or _BAD_PATH.search(path):
        return ("path may not contain a scheme, '//', '..', backslashes, whitespace, '?' or '#'; "
                "pass query parameters in `query`")
    if _BLOCKED_PATH.search(path):
        return "login, password, account and API-key endpoints can't be called through this tool"
    return None


def secret_fields(value: Any, prefix: str = "") -> list[str]:
    """Dotted names of credential-like fields anywhere in ``value``."""
    found: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            name = f"{prefix}{k}"
            if _SECRET_KEY.search(str(k)):
                found.append(name)
            found += secret_fields(v, name + ".")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            found += secret_fields(item, f"{prefix}{i}.")
    return found


def contains_redacted(value: Any) -> bool:
    if isinstance(value, str):
        return REDACTED in value
    if isinstance(value, dict):
        return any(contains_redacted(v) for v in value.values())
    if isinstance(value, list):
        return any(contains_redacted(v) for v in value)
    return False


def redact(value: Any) -> Any:
    """Copy of ``value`` with credential-like fields masked."""
    if isinstance(value, dict):
        return {
            k: (REDACTED if _SECRET_KEY.search(str(k)) and v not in (None, "", [], {}, False)
                else redact(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def _parse_object(text: str, what: str) -> tuple[Any, str | None]:
    if text is None or (isinstance(text, str) and not text.strip()):
        return None, None
    if isinstance(text, (dict, list)):
        return text, None
    try:
        return json.loads(text), None
    except ValueError as error:
        return None, f"{what} must be JSON ({error})"


def _render(service: str, response: httpx.Response) -> str:
    content_type = response.headers.get("content-type", "")
    body = response.text or ""
    if "json" in content_type or body[:1] in ("{", "["):
        try:
            body = json.dumps(redact(response.json()), indent=1, ensure_ascii=False)
        except ValueError:
            pass
    text = _s._redact(body)
    if len(text) > MAX_OUTPUT_CHARS:
        text = (text[:MAX_OUTPUT_CHARS]
                + f"\n… truncated ({len(body):,} chars). Narrow the request with filters or paging.")
    status = f"HTTP {response.status_code}"
    return f"{status}\n{text}" if text.strip() else f"{status} (empty body)"


def call(app: App, method: str, path: str, query: str = "", body: str = "",
         body_format: str = "json", transport: httpx.BaseTransport | None = None) -> str:
    """Validate and send one API request for ``app``; returns text for the model."""
    base, key = app.url(), app.api_key()
    if not base:
        return f"{app.name} is not configured. Set {app.key.upper()}_URL and {app.key.upper()}_API_KEY."
    method = (method or "GET").strip().upper()
    if method not in ALLOWED_METHODS:
        return f"method must be one of {', '.join(ALLOWED_METHODS)}"
    if method == "DELETE" and not _s._parse_bool("ALLOW_DESTRUCTIVE", _s.ALLOW_DESTRUCTIVE):
        return "DELETE is turned off on this server (ALLOW_DESTRUCTIVE=false)."
    problem = check_path(path)
    if problem:
        return problem
    if method != "GET" and app.protected_writes and re.search(app.protected_writes, path):
        return (f"{path} holds credentials (API keys or passwords), so changes to it must be made in "
                f"{app.name}'s own web UI; a partial update here could erase them.")

    params, error = _parse_object(query, "query")
    if error:
        return error
    if params is not None and not isinstance(params, dict):
        return "query must be a JSON object, e.g. {\"page\": 1}"
    payload, error = _parse_object(body, "body")
    if error:
        return error
    if payload is not None and method == "GET":
        return "GET requests can't have a body; use `query`."
    fmt = (body_format or "json").strip().lower()
    if fmt not in ("json", "form"):
        return "body_format must be 'json' or 'form'"
    if fmt == "form" and payload is not None and not isinstance(payload, dict):
        return "a form body must be a JSON object of field -> value"

    for value, label in ((params, "query"), (payload, "body")):
        if value is None:
            continue
        fields = secret_fields(value)
        if fields:
            return (f"{label} sets credential fields ({', '.join(fields[:5])}); "
                    "change API keys, passwords and logins in the app's own UI.")
        if contains_redacted(value):
            return (f"{label} contains {REDACTED} placeholders from an earlier response. "
                    "Send only the fields you are changing, not the whole settings object.")

    url = f"{base}{app.api_root}{path}"
    headers = {app.header: key} if key else {}
    kwargs: dict[str, Any] = {"headers": headers, "params": params, "timeout": TIMEOUT}
    if payload is not None:
        if fmt == "form":
            kwargs["data"] = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                              for k, v in payload.items()}
        else:
            kwargs["json"] = payload
    _s.logger.info("%s %s %s%s", app.key, method, app.api_root, path)
    try:
        with httpx.Client(transport=transport, follow_redirects=False) as client:
            response = client.request(method, url, **kwargs)
    except httpx.RequestError as error:
        return f"{app.name} request error: {_s._redact(str(error))}"
    if 300 <= response.status_code < 400:
        return (f"HTTP {response.status_code}: {app.name} redirected (probably to a login page). "
                f"Check {app.key.upper()}_API_KEY and that the path is an API path.")
    return _render(app.name, response)


def status(app: App, paths: tuple[str, ...], transport: httpx.BaseTransport | None = None) -> str:
    """GET a few read-only endpoints and report them together."""
    if not app.url():
        return f"{app.name} is not configured. Set {app.key.upper()}_URL and {app.key.upper()}_API_KEY."
    parts = []
    for path in paths:
        if path.startswith("!"):  # outside the API root (health endpoints)
            raw = path[1:]
            try:
                with httpx.Client(transport=transport, follow_redirects=False) as client:
                    r = client.get(f"{app.url()}{raw}", timeout=TIMEOUT)
                parts.append(f"GET {raw} → {_render(app.name, r)}")
            except httpx.RequestError as error:
                parts.append(f"GET {raw} → error: {_s._redact(str(error))}")
        else:
            parts.append(f"GET {app.api_root}{path} → {call(app, 'GET', path, transport=transport)}")
    return "\n\n".join(parts)


# ── Tool descriptions ──

_API_ARGS = """
Args:
    method: GET, POST, PUT, PATCH or DELETE (DELETE only when ALLOW_DESTRUCTIVE=true).
    path: endpoint path relative to {root}, starting with '/'. No query string here.
    query: optional JSON object of query parameters, e.g. {{"page": 1, "pageSize": 50}}.
    body: optional JSON body for POST/PUT/PATCH. Send only the fields you are changing.
    body_format: "json" (default) or "form" (form-encoded; the body must be an object).

Safety: login/password/API-key endpoints and credential fields are refused; credential
values in responses come back as <redacted>. Read the current value with GET before
changing anything, and tell the user what you changed.
"""

_BAZARR_DOC = """Call any Bazarr (subtitles) REST endpoint under /api.

Useful endpoints (the full list is at GET /swagger.json):
- GET /system/status, /system/health, /system/tasks, /badges
- GET /series, /movies (?start=&length=), /episodes/wanted, /movies/wanted
- GET /providers, /system/languages, /system/languages/profiles
- GET /system/settings — all settings. To change settings, POST /system/settings with
  body_format="form" and only the fields being changed, named like the web UI's form
  fields, e.g. {{"settings-general-minimum_score": 90}}.
- POST /system/tasks with {{"taskid": "..."}} runs a scheduled task now.
- POST /series/subtitles or /movies/subtitles (body_format="form") searches/downloads.
""" + _API_ARGS.format(root="/api")

_CLEANUPARR_DOC = """Call any Cleanuparr (download queue cleanup) REST endpoint under /api.

Cleanuparr has no public API reference; these are the routes its own web UI uses:
- GET /status
- GET /configuration/general, /configuration/queue_cleaner, /configuration/download_cleaner,
  /configuration/malware_blocker, /configuration/download_client,
  /configuration/sonarr, /configuration/radarr, /configuration/lidarr, /configuration/notifications
- PUT the same /configuration/<section> path with the edited object to change settings.
  GET it first, change only the fields the user asked for, and send the result back
  without any <redacted> values (remove those keys instead).
- Sections that hold credentials (download clients, Sonarr/Radarr/Lidarr instances,
  notifications) are read-only here: changing them must happen in Cleanuparr's UI.
- GET /events and /strikes (recent removals, strikes and re-searches) where available.
If a route returns 404, the installed version names it differently; say so rather than guessing.
""" + _API_ARGS.format(root="/api")

_TRAILARR_DOC = """Call any Trailarr (trailers) REST endpoint under /api/v1.

Useful endpoints (the full list is at GET /openapi.json):
- GET /connections/ (Radarr/Sonarr connections; read-only here because they hold API keys),
  POST /connections/{{id}}/doctor to diagnose path mappings
- GET /media/ , /media/search?query=, /media/{{id}}, /media/downloaded, /media/pending,
  /media/failing; POST /media/{{id}}/download, /media/{{id}}/monitor
- GET /trailerprofiles/ and PUT /trailerprofiles/{{id}} (what trailers to fetch, quality, etc.)
- GET /settings/ and PUT /settings/ (send only the fields being changed)
- GET /tasks/ , POST /tasks/run/{{task_name}} ; GET /logs/
""" + _API_ARGS.format(root="/api/v1")


# ── Tools ──

_READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
_WRITES = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False)


@_s.mcp.tool(annotations=_READ_ONLY)
def bazarr_status() -> str:
    """Check Bazarr: version and health issues (read-only). Confirms the URL and API key work."""
    return status(APPS["bazarr"], ("/system/status", "/system/health"))


@_s.mcp.tool(description=_BAZARR_DOC, annotations=_WRITES)
def bazarr_api(method: str, path: str, query: str = "", body: str = "", body_format: str = "json") -> str:
    return call(APPS["bazarr"], method, path, query, body, body_format)


@_s.mcp.tool(annotations=_READ_ONLY)
def cleanuparr_status() -> str:
    """Check Cleanuparr: health and status (read-only). Confirms the URL and API key work."""
    return status(APPS["cleanuparr"], ("!/health", "/status"))


@_s.mcp.tool(description=_CLEANUPARR_DOC, annotations=_WRITES)
def cleanuparr_api(method: str, path: str, query: str = "", body: str = "", body_format: str = "json") -> str:
    return call(APPS["cleanuparr"], method, path, query, body, body_format)


@_s.mcp.tool(annotations=_READ_ONLY)
def trailarr_status() -> str:
    """Check Trailarr: health and its Radarr/Sonarr connections (read-only). Confirms the URL and API key work."""
    return status(APPS["trailarr"], ("!/status", "/connections/"))


@_s.mcp.tool(description=_TRAILARR_DOC, annotations=_WRITES)
def trailarr_api(method: str, path: str, query: str = "", body: str = "", body_format: str = "json") -> str:
    return call(APPS["trailarr"], method, path, query, body, body_format)

