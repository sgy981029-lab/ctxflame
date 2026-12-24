"""Unit tests for OpenAI and Anthropic protocol parsers (JSON + SSE streaming)."""

from __future__ import annotations

import json
import unittest

from ctxflame.parsers import detect_provider, parse_turn


class TestParsers(unittest.TestCase):
    def test_detect_provider(self) -> None:
        self.assertEqual(detect_provider("/v1/chat/completions", {}, {}), "openai")
        self.assertEqual(
            detect_provider("/v1/messages", {"anthropic-version": "2023-06-01"}, {}),
            "anthropic",
        )
        self.assertEqual(
            detect_provider("/v1/messages", {}, {"max_tokens": 512, "system": "hi"}),
            "anthropic",
        )

    def test_openai_sse_streaming_tool_calls(self) -> None:
        req = {
            "model": "gpt-6.2-sol",
            "stream": True,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "Check main.py"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"main.py"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "print('hello world')"},
            ],
        }
        sse_chunks = [
            'data: {"id":"1","choices":[{"delta":{"content":"Looking "}}]}\n\n',
            'data: {"id":"1","choices":[{"delta":{"content":"good!"}}]}\n\n',
            (
                'data: {"id":"1","choices":[{"delta":{"tool_calls":'
                '[{"index":0,"id":"call_2","function":{"name":"run_","arguments":"{\\"cmd\\":"}}]}}]}\n\n'
            ),
            (
                'data: {"id":"1","choices":[{"delta":{"tool_calls":'
                '[{"index":0,"function":{"name":"tests","arguments":"\\"pytest\\"}"}}]}}]}\n\n'
            ),
            (
                'data: {"id":"1","choices":[],"usage":{"prompt_tokens":420,'
                '"completion_tokens":35,"prompt_tokens_details":{"cached_tokens":200}}}\n\n'
            ),
            "data: [DONE]\n\n",
        ]
        parsed = parse_turn(
            provider="openai",
            endpoint="/v1/chat/completions",
            status_code=200,
            request_bytes=json.dumps(req).encode("utf-8"),
            response_bytes="".join(sse_chunks).encode("utf-8"),
            response_content_type="text/event-stream",
        )
        self.assertEqual(parsed.provider, "openai")
        self.assertEqual(parsed.assistant_text, "Looking good!")
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertEqual(parsed.tool_calls[0].name, "run_tests")
        self.assertEqual(parsed.tool_calls[0].arguments, '{"cmd":"pytest"}')
        self.assertEqual(parsed.usage.input_tokens, 420)
        self.assertEqual(parsed.usage.cached_input_tokens, 200)
        self.assertEqual(sum(s.calibrated_tokens for s in parsed.segments), 420)

        tool_segs = [s for s in parsed.segments if s.category == "tool_result"]
        self.assertEqual(len(tool_segs), 1)
        self.assertEqual(tool_segs[0].tool_name, "read_file")

    def test_anthropic_sse_streaming_with_cache(self) -> None:
        req = {
            "model": "claude-sonnet-5-6",
            "max_tokens": 512,
            "stream": True,
            "system": [{"type": "text", "text": "You are a scientist."}],
            "tools": [
                {
                    "name": "query_db",
                    "description": "Run query",
                    "input_schema": {"type": "object"},
                }
            ],
            "messages": [
                {"role": "user", "content": "Find p53 trials"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_1", "name": "query_db", "input": {"q": "p53"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "is_error": True,
                            "content": "Error: timeout",
                        }
                    ],
                },
            ],
        }
        sse = (
            "event: message_start\n"
            'data: {"type":"message_start","message":{"usage":{"input_tokens":100,'
            '"cache_read_input_tokens":900,"cache_creation_input_tokens":50,"output_tokens":1}}}\n\n'
            "event: content_block_start\n"
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
            "event: content_block_delta\n"
            'data: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"text_delta","text":"Retrying query."}}\n\n'
            "event: content_block_start\n"
            'data: {"type":"content_block_start","index":1,'
            '"content_block":{"type":"tool_use","id":"toolu_2","name":"query_db"}}\n\n'
            "event: content_block_delta\n"
            'data: {"type":"content_block_delta","index":1,'
            '"delta":{"type":"input_json_delta","partial_json":"{\\"q\\":\\"TP53\\"}"}}\n\n'
            "event: message_delta\n"
            'data: {"type":"message_delta","usage":{"output_tokens":44}}\n\n'
        )
        parsed = parse_turn(
            provider="anthropic",
            endpoint="/v1/messages",
            status_code=200,
            request_bytes=json.dumps(req).encode("utf-8"),
            response_bytes=sse.encode("utf-8"),
            response_content_type="text/event-stream",
        )
        self.assertEqual(parsed.provider, "anthropic")
        self.assertEqual(parsed.usage.input_tokens, 1050)
        self.assertEqual(parsed.usage.cached_input_tokens, 900)
        self.assertEqual(parsed.usage.output_tokens, 44)
        self.assertEqual(parsed.assistant_text, "Retrying query.")
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertEqual(parsed.tool_calls[0].name, "query_db")
        tool_res = [s for s in parsed.segments if s.category == "tool_result"]
        self.assertEqual(len(tool_res), 1)
        self.assertTrue(tool_res[0].is_error)
        self.assertEqual(tool_res[0].tool_name, "query_db")


if __name__ == "__main__":
    unittest.main()
