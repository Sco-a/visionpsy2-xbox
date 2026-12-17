# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Exercise the actual socket framing gate from validate-api.sh."""

import contextlib
import io
import json
import os
from pathlib import Path
import re
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "scripts/validate-api.sh").read_text()
SOURCE = SCRIPT.split("<<'PYFRAME'\n", 1)[1].split("\nPYFRAME", 1)[0]
# The host tests exec the very Python block the shell gate exports, so a
# change to the auth/health/stream rules is tested at the source of truth.
PITHOS_SOURCE = re.search(r"export XLLAMA_PITHOS_PY='\n(.*?)\n'\n", SCRIPT, re.S).group(1)


class ReplySocket:
    def __init__(self, status, body):
        header = f"HTTP/1.1 {status} Status\r\nContent-Length: {len(body)}\r\n\r\n"
        self.reply = header.encode() + body

    def sendall(self, data):
        pass

    def shutdown(self, mode):
        pass

    def recv(self, size):
        result, self.reply = self.reply[:size], self.reply[size:]
        return result

    def close(self):
        pass


class ApiFramingStatusTests(unittest.TestCase):
    def run_gate(self, statuses=(400, 400, 413, 411, 400, 408, 200)):
        replies = [(code, b"{}") for code in statuses]
        output = io.StringIO()
        with mock.patch.dict(os.environ, {"XBOX_IP": "127.0.0.1", "PORT": "12345"}), mock.patch(
            "socket.create_connection", side_effect=[ReplySocket(*reply) for reply in replies]
        ) as connect, contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as exit_result:
                exec(compile(SOURCE, "validate-api.sh:PYFRAME", "exec"), {})
        self.assertEqual(connect.call_count, 7)
        return exit_result.exception.code, output.getvalue()

    def test_every_refusal_is_answered_with_the_expected_status(self):
        code, output = self.run_gate()
        self.assertEqual(code, 0, output)

    def test_unexpected_status_fails_the_gate(self):
        code, output = self.run_gate((400, 400, 413, 411, 400, 408, 500))
        self.assertEqual(code, 1, output)
        self.assertIn("valid request -> 500", output)


class PithosApiContractTests(unittest.TestCase):
    """Host half of the C1/C5 API gate: pure contract rules, no console."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rules = {}
        exec(compile(PITHOS_SOURCE, "validate-api.sh:XLLAMA_PITHOS_PY", "exec"), cls.rules)

    @staticmethod
    def health_body(**overrides):
        body = {
            "status": "ok",
            "service": "xllama",
            "version": "1.11.2.40",
            "api": 1,
            "capabilities": {"api_key": True, "context": True, "reasoning_content": True},
        }
        body.update(overrides)
        return json.dumps(body)

    def test_health_is_public_and_capabilities_are_typed(self) -> None:
        problem = self.rules["health_problem"]
        self.assertEqual(problem(self.health_body()), "")
        for body in (
            "not json",
            json.dumps({"status": "starting", "service": "xllama", "version": "1.2.3.4",
                        "api": 1, "capabilities": {}}),
            self.health_body(version="1.2"),
            self.health_body(capabilities={"api_key": "yes"}),
            self.health_body(capabilities=[]),
        ):
            with self.subTest(body=body[:40]):
                self.assertTrue(problem(body))

    def test_open_lan_without_key_stays_compatible(self) -> None:
        auth_problem = self.rules["auth_problem"]
        self.assertEqual(auth_problem(False, 200, 204, 200, 200, 200, "{}", "{}", "", ""), "")
        self.assertTrue(auth_problem(False, 500, 204, 200, 200, 200, "{}", "{}", "", ""))
        self.assertTrue(auth_problem(False, 200, 401, 200, 200, 200, "{}", "{}", "", ""))

    def test_configured_key_is_fail_closed_and_never_logged(self) -> None:
        auth_problem = self.rules["auth_problem"]
        error = json.dumps({"error": {"code": 401, "type": "authentication_error",
                                      "message": "invalid API key"}})
        models = json.dumps({"object": "list", "data": [{"id": "model"}]})
        good = dict(health=200, options=204, no_header=401, wrong=401, bearer=200,
                    error_body=error, ok_body=models, log_text="GET /v1/models 401\n", key="SECRET")
        self.assertEqual(auth_problem(True, *good.values()), "")
        for name, value in (
            ("no_header", 200), ("wrong", 200), ("bearer", 401),
            ("error_body", json.dumps({"error": {"code": 401, "type": "invalid_request_error"}})),
            ("error_body", json.dumps({"error": {"code": "401", "type": "authentication_error"}})),
            ("ok_body", "not json"), ("log_text", "Authorization: Bearer SECRET"),
            ("health", 401), ("options", 200),
        ):
            with self.subTest(field=name, value=value):
                case = dict(good)
                case[name] = value
                self.assertTrue(auth_problem(True, *case.values()), (name, value))

    def test_stream_contract_accepts_additive_fields_and_rejects_broken_frames(self) -> None:
        problem = self.rules["pithos_stream_problem"]
        good = (
            'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"hi","reasoning_content":"plan",'
            '"content_to_reasoning":"late"},"finish_reason":"stop"}],'
            '"timings":{"cache_n":1}}\n\ndata: [DONE]\n\n'
        )
        self.assertEqual(problem(good), "")
        for body in (
            "",  # no frames at all
            'data: [DONE]\n\n',  # no chunk before [DONE]
            good.replace("data: [DONE]", ""),  # missing terminator
            good.replace('{"role":"assistant"}', "{}"),  # missing role chunk
            good.replace('"finish_reason":"stop"', '"finish_reason":null'),  # no finish
            good.replace('"content":"hi"', '"content":7'),  # wrong delta type
            good.replace('"timings":{"cache_n":1}', '"timings":7'),  # wrong timings type
            "data: {truncated\n\ndata: [DONE]\n\n",
        ):
            with self.subTest(body=body[:50]):
                self.assertTrue(problem(body))

    def test_reasoning_contract_keeps_refused_switches_as_errors(self) -> None:
        problem = self.rules["reasoning_contract_problem"]
        self.assertEqual(problem("", "", "off"), "")
        self.assertTrue(problem("", "plan", "off"))
        self.assertTrue(problem("usage wrong", "plan", "on"))
        self.assertTrue(problem("", "plan", "refused"))  # 400 silently became 200
        self.assertEqual(problem("invalid_value", "", "refused"), "")

    def test_new_modes_are_wired_into_dispatch_and_all(self) -> None:
        self.assertIn("\nhealth)\n", SCRIPT)
        self.assertIn("\nauth)\n", SCRIPT)
        self.assertIn("\nbackend)\n", SCRIPT)
        self.assertIn("\tvalidate_health || rc=1\n", SCRIPT)
        self.assertIn("\tvalidate_auth || rc=1\n", SCRIPT)
        for knob in ("d3d12-kv-ops.txt", "d3d12-shortconv-fused.txt", "shortconv_fused layers="):
            with self.subTest(knob=knob):
                self.assertIn(knob, SCRIPT)
        # disconnect/compat/backend remain manual: they deploy knobs or run long gates.
        all_block = SCRIPT.split("\nall)\n", 1)[1].split("\n\t;;\n", 1)[0]
        for manual in ("validate_disconnect", "validate-api-compat.py", "validate_backend"):
            with self.subTest(manual=manual):
                self.assertNotIn(manual, all_block)


if __name__ == "__main__":
    unittest.main()
