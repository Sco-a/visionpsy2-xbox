#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Check native tool calls through the OpenAI-compatible chat endpoint.

Exercises the model's own chat template end to end (the app renders and
parses through the GGUF template; it does not execute tools):

  1. tool_choice=auto: the model emits a get_weather tool call;
  2. the client answers with a fictional tool result and the model
     produces the final text from it;
  3. tool_choice=<function>: the named function is called;
  4. tool_choice=none: no tool call is emitted;
  5. stream=true: the assembled delta carries the tool call and the
     finish_reason is tool_calls.

The weather data is fictional and stays in this process; nothing is sent
to a weather service. Exit 0 = every check passed, 1 = a check failed.

Usage:
  scripts/validate-api-tools.py http://192.168.0.107:11434/v1 <model-id>
"""

import argparse
import http.client
import json
import sys
import urllib.parse

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Returns the current weather of a city (fictional test data).",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
            },
            "required": ["city"],
        },
    },
}

QUESTION = "Qual e o clima atual em Sao Paulo? Use a ferramenta get_weather."


class Api:
    def __init__(self, base_url, timeout):
        url = urllib.parse.urlsplit(base_url)
        self.plain = url.scheme != "https"
        self.host = url.hostname
        self.port = url.port or (443 if url.scheme == "https" else 80)
        self.path = url.path.rstrip("/") + "/chat/completions"
        self.timeout = timeout

    def _connect(self):
        cls = http.client.HTTPConnection if self.plain else http.client.HTTPSConnection
        return cls(self.host, self.port, timeout=self.timeout)

    def post(self, body, stream=False):
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        conn = self._connect()
        conn.request("POST", self.path, body=data, headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            error = response.read().decode("utf-8", "replace")
            raise RuntimeError(f"HTTP {response.status}: {error[:300]}")
        if not stream:
            try:
                return json.loads(response.read())
            finally:
                conn.close()
        chunks = []
        try:
            while True:
                line = response.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if not text.startswith("data:"):
                    continue
                payload = text[5:].strip()
                if payload == "[DONE]":
                    break
                chunks.append(json.loads(payload))
        finally:
            conn.close()
        return chunks


def fail(test, message):
    print(f"FAIL {test}: {message}")
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="console URL including /v1")
    parser.add_argument("model", help="installed chat model ID")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    api = Api(args.base_url, args.timeout)
    common = {
        "model": args.model,
        "tools": [WEATHER_TOOL],
        "temperature": 0,
        "max_tokens": args.max_tokens,
        # Bound the reasoning model's CoT so the call fits in max_tokens.
        "reasoning_effort": "low",
    }
    failures = 0

    # 1. auto: a tool call with the city argument.
    first = api.post({"messages": [{"role": "user", "content": QUESTION}], "tool_choice": "auto", **common})
    choice = first["choices"][0]
    message = choice.get("message", {})
    calls = message.get("tool_calls") or []
    call = calls[0] if calls else None
    if choice.get("finish_reason") != "tool_calls":
        failures += fail("auto", f"finish_reason={choice.get('finish_reason')!r}")
    elif call is None or call["function"]["name"] != "get_weather":
        failures += fail("auto", f"unexpected call {call!r}")
    else:
        try:
            city = json.loads(call["function"]["arguments"]).get("city", "")
        except json.JSONDecodeError:
            city = ""
        if not city:
            failures += fail("auto", f"no city in {call['function']['arguments']!r}")
        else:
            print(f"PASS auto: get_weather city={city!r} finish=tool_calls")

    # 2. tool result replay: the fictional data reaches the final answer.
    if call is not None:
        assistant = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["function"]["name"],
                        "arguments": call["function"]["arguments"],
                    },
                }
            ],
        }
        second = api.post(
            {
                "messages": [
                    {"role": "user", "content": QUESTION},
                    assistant,
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": '{"temperature_c":22,"condition":"ensolarado","humidity":40}',
                    },
                ],
                "tool_choice": "auto",
                **common,
            }
        )
        schoice = second["choices"][0]
        text = schoice.get("message", {}).get("content") or ""
        if schoice.get("finish_reason") != "stop":
            failures += fail("tool-result", f"finish_reason={schoice.get('finish_reason')!r}")
        elif "22" not in text:
            failures += fail("tool-result", f"answer ignores the result: {text!r}")
        else:
            print(f"PASS tool-result: {text!r}")

    # 3. forced function.
    forced = api.post(
        {
            "messages": [{"role": "user", "content": "Qual o clima em Recife? Chame a funcao get_weather."}],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            **common,
        }
    )
    fchoice = forced["choices"][0]
    fmessage = fchoice.get("message", {})
    fcall = (fmessage.get("tool_calls") or [None])[0]
    if fchoice.get("finish_reason") != "tool_calls" or fcall is None or \
            fcall["function"]["name"] != "get_weather":
        failures += fail("forced", f"finish={fchoice.get('finish_reason')!r} call={fcall!r}")
    else:
        print("PASS forced: get_weather called")

    # 4. tools disabled: no tool call.
    none = api.post(
        {
            "messages": [{"role": "user", "content": "Como esta o tempo? Responda sem ferramentas."}],
            "tool_choice": "none",
            **common,
        }
    )
    nchoice = none["choices"][0]
    nmessage = nchoice.get("message", {})
    if nmessage.get("tool_calls"):
        failures += fail("none", f"unexpected tool call {nmessage['tool_calls']!r}")
    elif nchoice.get("finish_reason") != "stop":
        failures += fail("none", f"finish_reason={nchoice.get('finish_reason')!r}")
    else:
        print(f"PASS none: {nmessage.get('content')!r}")

    # 5. streaming: the assembled delta carries the call.
    chunks = api.post(
        {
            "messages": [{"role": "user", "content": "Qual o clima em Recife? Use get_weather."}],
            "tool_choice": "auto",
            "stream": True,
            **common,
        },
        stream=True,
    )
    streamed_name = None
    streamed_finish = None
    for chunk in chunks:
        for choice in chunk.get("choices", []):
            if choice.get("finish_reason"):
                streamed_finish = choice["finish_reason"]
            for tc in (choice.get("delta") or {}).get("tool_calls") or []:
                name = (tc.get("function") or {}).get("name")
                if name:
                    streamed_name = name
    if streamed_finish != "tool_calls" or streamed_name != "get_weather":
        failures += fail("stream", f"finish={streamed_finish!r} name={streamed_name!r}")
    else:
        print("PASS stream: get_weather in the delta, finish=tool_calls")

    print("GATE=" + ("PASS" if failures == 0 else "FAIL"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
