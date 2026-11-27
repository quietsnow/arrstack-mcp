"""Tests for the quietsnow fork additions: Bazarr, Cleanuparr and Trailarr API tools."""

import json
import unittest
from unittest.mock import patch

import httpx

from arrstack_mcp import config, discover, doctor, extras, server


class Recorder:
    """httpx MockTransport handler that records requests and answers from a table."""

    def __init__(self, routes=None, default=None):
        self.routes = routes or {}
        self.default = default or (200, {"ok": True})
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status, body = self.routes.get((request.method, request.url.path), self.default)
        if isinstance(body, str):
            return httpx.Response(status, text=body, headers={"content-type": "text/plain"})
        return httpx.Response(status, json=body)

    def transport(self):
        return httpx.MockTransport(self)


def configured(**overrides):
    values = {
        "BAZARR_URL": "http://bazarr:6767", "BAZARR_API_KEY": "bazarrkey123456",
        "CLEANUPARR_URL": "http://cleanuparr:11011", "CLEANUPARR_API_KEY": "cleanupkey123456",
        "TRAILARR_URL": "http://trailarr:7889", "TRAILARR_API_KEY": "trailarrkey123456",
        "ALLOW_DESTRUCTIVE": "true",
    }
    values.update(overrides)
    return patch.multiple(server, **values)


class PathValidationTests(unittest.TestCase):
    def test_relative_api_paths_are_accepted(self):
        for path in ("/system/status", "/media/12/download", "/configuration/queue_cleaner"):
            self.assertIsNone(extras.check_path(path), path)

    def test_paths_that_escape_the_api_root_are_refused(self):
        for path in ("system/status", "//evil.example/x", "/../config", "/a/%2e%2e/b",
                     "http://evil/x", "/a\\b", "/a b", "/media?x=1", "/media#frag"):
            self.assertIsNotNone(extras.check_path(path), path)

    def test_credential_endpoints_are_refused(self):
        for path in ("/auth/login", "/login", "/system/apikey", "/account", "/account/password",
                     "/users/3/password", "/token"):
            self.assertIsNotNone(extras.check_path(path), path)


class RedactionTests(unittest.TestCase):
    def test_nested_credentials_are_masked(self):
        data = {"sonarr": {"apikey": "abc", "ip": "10.1.1.14"},
                "auth": {"type": "form", "password": "pw", "username": "me"},
                "list": [{"apiKey": "k", "name": "radarr"}], "token": "", "general": {"port": 6767}}
        masked = extras.redact(data)
        self.assertEqual(masked["sonarr"], {"apikey": extras.REDACTED, "ip": "10.1.1.14"})
        self.assertEqual(masked["auth"], extras.REDACTED)
        self.assertEqual(masked["list"][0]["apiKey"], extras.REDACTED)
        self.assertEqual(masked["token"], "")  # empty values stay visible (nothing to hide)
        self.assertEqual(masked["general"], {"port": 6767})

    def test_secret_fields_are_found_anywhere(self):
        self.assertEqual(extras.secret_fields({"a": {"b": [{"password": 1}]}}), ["a.b.0.password"])
        self.assertEqual(extras.secret_fields({"settings-sonarr-apikey": "x"}), ["settings-sonarr-apikey"])
        self.assertEqual(extras.secret_fields({"enabled": True, "maxStrikes": 3}), [])


class CallTests(unittest.TestCase):
    def test_get_uses_api_root_key_header_and_query(self):
        rec = Recorder({("GET", "/api/v1/media/search"): (200, [{"id": 1, "title": "Dune"}])})
        with configured():
            out = extras.call(extras.APPS["trailarr"], "get", "/media/search", query='{"query": "dune"}',
                              transport=rec.transport())
        self.assertIn("HTTP 200", out)
        self.assertIn("Dune", out)
        sent = rec.requests[0]
        self.assertEqual(str(sent.url), "http://trailarr:7889/api/v1/media/search?query=dune")
        self.assertEqual(sent.headers["x-api-key"], "trailarrkey123456")

    def test_response_credentials_and_configured_keys_are_masked(self):
        body = {"sonarr": {"apikey": "abcdef123456"}, "note": "key is bazarrkey123456"}
        rec = Recorder({("GET", "/api/system/settings"): (200, body)})
        with configured():
            out = extras.call(extras.APPS["bazarr"], "GET", "/system/settings", transport=rec.transport())
        self.assertNotIn("abcdef123456", out)
        self.assertNotIn("bazarrkey123456", out)
        self.assertIn(extras.REDACTED, out)

    def test_form_body_is_sent_form_encoded(self):
        rec = Recorder({("POST", "/api/system/settings"): (204, "")})
        with configured():
            out = extras.call(extras.APPS["bazarr"], "POST", "/system/settings",
                              body='{"settings-general-minimum_score": 90}', body_format="form",
                              transport=rec.transport())
        self.assertIn("HTTP 204", out)
        sent = rec.requests[0]
        self.assertEqual(sent.headers["content-type"], "application/x-www-form-urlencoded")
        self.assertEqual(sent.content, b"settings-general-minimum_score=90")

    def test_json_body_is_sent_as_json(self):
        rec = Recorder()
        with configured():
            extras.call(extras.APPS["cleanuparr"], "PUT", "/configuration/queue_cleaner",
                        body='{"enabled": true, "maxStrikes": 3}', transport=rec.transport())
        sent = rec.requests[0]
        self.assertEqual(json.loads(sent.content), {"enabled": True, "maxStrikes": 3})
        self.assertEqual(sent.headers["x-api-key"], "cleanupkey123456")

    def test_credential_fields_in_body_are_refused(self):
        rec = Recorder()
        with configured():
            out = extras.call(extras.APPS["bazarr"], "POST", "/system/settings",
                              body='{"settings-sonarr-apikey": "new"}', body_format="form",
                              transport=rec.transport())
        self.assertIn("credential fields", out)
        self.assertEqual(rec.requests, [])

    def test_redacted_placeholders_in_body_are_refused(self):
        rec = Recorder()
        with configured():
            out = extras.call(extras.APPS["cleanuparr"], "PUT", "/configuration/general",
                              body=json.dumps({"logLevel": "Info", "note": extras.REDACTED}),
                              transport=rec.transport())
        self.assertIn("placeholders", out)
        self.assertEqual(rec.requests, [])

    def test_credential_sections_are_read_only(self):
        rec = Recorder()
        with configured():
            for app, path in (("cleanuparr", "/configuration/download_client"),
                              ("cleanuparr", "/configuration/sonarr"),
                              ("trailarr", "/connections/2"), ("trailarr", "/connections/")):
                out = extras.call(extras.APPS[app], "PUT", path, body="{}", transport=rec.transport())
                self.assertIn("holds credentials", out, (app, path))
            out = extras.call(extras.APPS["trailarr"], "GET", "/connections/2", transport=rec.transport())
        self.assertIn("HTTP 200", out)
        self.assertEqual(len(rec.requests), 1)  # only the GET went out

    def test_connection_doctor_is_still_allowed(self):
        rec = Recorder()
        with configured():
            out = extras.call(extras.APPS["trailarr"], "POST", "/connections/2/doctor",
                              transport=rec.transport())
        self.assertIn("HTTP 200", out)

    def test_delete_follows_allow_destructive(self):
        rec = Recorder()
        with configured(ALLOW_DESTRUCTIVE="false"):
            out = extras.call(extras.APPS["trailarr"], "DELETE", "/customfilters/3", transport=rec.transport())
        self.assertIn("turned off", out)
        self.assertEqual(rec.requests, [])
        with configured(ALLOW_DESTRUCTIVE="true"):
            out = extras.call(extras.APPS["trailarr"], "DELETE", "/customfilters/3", transport=rec.transport())
        self.assertIn("HTTP 200", out)

    def test_bad_inputs(self):
        with configured():
            app = extras.APPS["bazarr"]
            self.assertIn("method must be", extras.call(app, "TRACE", "/x"))
            self.assertIn("query must be JSON", extras.call(app, "GET", "/x", query="page=1"))
            self.assertIn("JSON object", extras.call(app, "GET", "/x", query="[1]"))
            self.assertIn("can't have a body", extras.call(app, "GET", "/x", body='{"a": 1}'))
            self.assertIn("body_format", extras.call(app, "POST", "/x", body='{"a": 1}', body_format="xml"))

    def test_unconfigured_app(self):
        with configured(BAZARR_URL=""):
            self.assertIn("not configured", extras.call(extras.APPS["bazarr"], "GET", "/system/status"))

    def test_redirect_is_reported_not_followed(self):
        rec = Recorder(default=(302, {}))
        with configured():
            out = extras.call(extras.APPS["cleanuparr"], "GET", "/status", transport=rec.transport())
        self.assertIn("redirected", out)

    def test_long_responses_are_truncated(self):
        rec = Recorder(default=(200, {"items": ["x" * 100] * 1000}))
        with configured():
            out = extras.call(extras.APPS["trailarr"], "GET", "/media/", transport=rec.transport())
        self.assertIn("truncated", out)
        self.assertLess(len(out), extras.MAX_OUTPUT_CHARS + 200)

    def test_status_reads_health_outside_the_api_root(self):
        rec = Recorder({("GET", "/health"): (200, "healthy"), ("GET", "/api/status"): (200, {"version": "2.5"})})
        with configured():
            out = extras.status(extras.APPS["cleanuparr"], ("!/health", "/status"), transport=rec.transport())
        self.assertIn("GET /health", out)
        self.assertIn("healthy", out)
        self.assertIn("GET /api/status", out)


class RegistrationTests(unittest.TestCase):
    def test_tools_are_registered_with_service_prefixes(self):
        names = {tool.name for tool in server.mcp._tool_manager.list_tools()}
        for name in ("bazarr_status", "bazarr_api", "cleanuparr_status", "cleanuparr_api",
                     "trailarr_status", "trailarr_api"):
            self.assertIn(name, names)
            self.assertTrue(name.startswith(config.SERVICES[name.split("_")[0]].prefix))

    def test_api_tools_have_descriptions(self):
        for name in ("bazarr_api", "cleanuparr_api", "trailarr_api"):
            tool = server.mcp._tool_manager.get_tool(name)
            self.assertIn("Safety:", tool.description)

    def test_keys_are_registered_as_secrets(self):
        for env in ("BAZARR_API_KEY", "CLEANUPARR_API_KEY", "TRAILARR_API_KEY"):
            self.assertIn(env, config.SECRET_ENVS)


class ProbeTests(unittest.TestCase):
    def values(self):
        return {"BAZARR_URL": "http://b:6767", "BAZARR_API_KEY": "k1",
                "CLEANUPARR_URL": "http://c:11011", "CLEANUPARR_API_KEY": "k2",
                "TRAILARR_URL": "http://t:7889", "TRAILARR_API_KEY": "k3", "ENABLED_SERVICES": "auto"}

    def run_probe(self, key, rec):
        service = config.SERVICES[key]
        return doctor.check_service(service, self.values(), {key}, transport=rec.transport())

    def test_bazarr_probe(self):
        rec = Recorder({("GET", "/api/system/status"): (200, {"data": {"bazarr_version": "1.5.3"}})})
        result = self.run_probe("bazarr", rec)
        self.assertEqual(result.status, doctor.OK, result.detail)
        self.assertEqual(result.version, "1.5.3")
        self.assertEqual(rec.requests[0].headers["x-api-key"], "k1")

    def test_bazarr_probe_rejected_key(self):
        rec = Recorder({("GET", "/api/system/status"): (401, {"message": "no"})})
        result = self.run_probe("bazarr", rec)
        self.assertEqual(result.status, doctor.ERROR)
        self.assertIn("credentials rejected", result.detail)

    def test_cleanuparr_probe(self):
        rec = Recorder({("GET", "/health"): (200, "healthy"), ("GET", "/api/status"): (200, {"version": "2.4.1"})})
        result = self.run_probe("cleanuparr", rec)
        self.assertEqual(result.status, doctor.OK, result.detail)
        self.assertEqual(result.version, "2.4.1")

    def test_trailarr_probe(self):
        rec = Recorder({("GET", "/api/v1/openapi.json"): (200, {"info": {"title": "Trailarr API", "version": "v0.14.2"}}),
                        ("GET", "/api/v1/connections/"): (200, [])})
        result = self.run_probe("trailarr", rec)
        self.assertEqual(result.status, doctor.OK, result.detail)
        self.assertEqual(result.version, "v0.14.2")

    def test_trailarr_probe_wrong_app(self):
        rec = Recorder({("GET", "/api/v1/openapi.json"): (200, {"info": {"title": "Something else"}})})
        result = self.run_probe("trailarr", rec)
        self.assertEqual(result.status, doctor.ERROR)
        self.assertIn("does not look like Trailarr", result.detail)


class FingerprintTests(unittest.TestCase):
    def client(self, rec):
        return httpx.Client(transport=rec.transport())

    def test_bazarr(self):
        rec = Recorder({("GET", "/api/system/ping"): (200, {"status": "OK"}),
                        ("GET", "/api/swagger.json"): (200, {"basePath": "/api"})})
        self.assertTrue(discover.FINGERPRINTS["bazarr"](self.client(rec), "http://bazarr:6767"))

    def test_cleanuparr(self):
        rec = Recorder({("GET", "/health"): (200, "healthy"), ("GET", "/api/status"): (401, {})})
        self.assertTrue(discover.FINGERPRINTS["cleanuparr"](self.client(rec), "http://cleanuparr:11011"))

    def test_trailarr(self):
        rec = Recorder({("GET", "/api/v1/openapi.json"): (200, {"info": {"title": "Trailarr API"}})})
        self.assertTrue(discover.FINGERPRINTS["trailarr"](self.client(rec), "http://trailarr:7889"))

    def test_other_apps_do_not_match(self):
        rec = Recorder(default=(404, {}))
        for key in ("bazarr", "cleanuparr", "trailarr"):
            self.assertFalse(discover.FINGERPRINTS[key](self.client(rec), "http://x:1"), key)


if __name__ == "__main__":
    unittest.main()
