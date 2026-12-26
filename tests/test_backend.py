import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from course_agent.agent import Action, Observation
from course_agent.backend import (
    ChatModel,
    ModelSettings,
    format_observations,
    load_settings,
    parse_action,
    parse_draft,
)
from course_agent.evaluate import run_suite
from course_agent.model_adapter import Draft, ModelError, load_model
from course_agent.modes import answer_question


class ScriptedTransport:
    """Return canned chat replies in order and keep every request for inspection."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = []

    def complete(self, messages):
        self.messages.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_settings(base_url="https://example.invalid/v1", timeout=5.0):
    return ModelSettings(
        base_url=base_url,
        model="test-model",
        api_key="sk-test-secret",
        temperature=0.0,
        max_tokens=256,
        timeout=timeout,
    )


class ActionParsingTests(unittest.TestCase):
    def test_parses_plain_fenced_and_embedded_json(self):
        self.assertEqual(
            parse_action('{"name": "search", "argument": "因果掩码"}'),
            Action("search", "因果掩码"),
        )
        fenced = '```json\n{"name": "calculate", "argument": "32 * 4"}\n```'
        self.assertEqual(parse_action(fenced), Action("calculate", "32 * 4"))
        embedded = '好的，下一步：{"name": "finish", "argument": ""}。'
        self.assertEqual(parse_action(embedded), Action("finish", ""))

    def test_finish_ignores_and_normalizes_argument(self):
        self.assertEqual(parse_action('{"name": "finish", "argument": "done"}'), Action("finish", ""))
        self.assertEqual(parse_action('{"name": "FINISH"}'), Action("finish", ""))

    def test_action_name_and_argument_are_normalized(self):
        action = parse_action('{"name": " Search ", "argument": "  因果掩码 "}')
        self.assertEqual(action, Action("search", "因果掩码"))

    def test_rejects_unknown_action(self):
        with self.assertRaisesRegex(ModelError, "未知动作"):
            parse_action('{"name": "lookup", "argument": "因果掩码"}')

    def test_rejects_missing_name_or_bad_argument(self):
        bad_outputs = [
            '{"argument": "因果掩码"}',
            '{"name": "", "argument": "因果掩码"}',
            '{"name": "search"}',
            '{"name": "search", "argument": "   "}',
            '{"name": "calculate", "argument": ["32", "*", "4"]}',
        ]
        for raw in bad_outputs:
            with self.subTest(raw=raw), self.assertRaises(ModelError):
                parse_action(raw)

    def test_rejects_non_json_output(self):
        bad_outputs = [
            "直接回答：因果掩码",
            '["search", "因果掩码"]',
            "```json\n{broken\n```",
            "",
        ]
        for raw in bad_outputs:
            with self.subTest(raw=raw), self.assertRaises(ModelError):
                parse_action(raw)


class DraftParsingTests(unittest.TestCase):
    def test_parses_answer_and_citations(self):
        draft = parse_draft(
            '{"text": "因果掩码在 softmax 之前屏蔽后续位置。", "citations": ["C02", "C05"]}'
        )
        self.assertEqual(draft, Draft("因果掩码在 softmax 之前屏蔽后续位置。", ["C02", "C05"]))

    def test_citations_can_be_omitted_or_null(self):
        self.assertEqual(parse_draft('{"text": "证据不足。"}'), Draft("证据不足。", []))
        self.assertEqual(parse_draft('{"text": "证据不足。", "citations": null}'), Draft("证据不足。", []))

    def test_answer_can_be_wrapped_in_code_fence(self):
        raw = '```json\n{"text": "结果是 512。", "citations": []}\n```'
        self.assertEqual(parse_draft(raw), Draft("结果是 512。", []))

    def test_rejects_malformed_draft(self):
        bad_outputs = [
            '{"citations": ["C02"]}',
            '{"text": "  "}',
            '{"text": "答案", "citations": "C02"}',
            '{"text": "答案", "citations": [1]}',
            "答案是 C02",
        ]
        for raw in bad_outputs:
            with self.subTest(raw=raw), self.assertRaises(ModelError):
                parse_draft(raw)


class ObservationFormatTests(unittest.TestCase):
    def test_formats_empty_cards_failures_and_results(self):
        self.assertEqual(format_observations([]), "（尚未调用任何工具）")
        self.assertIn(
            "未命中任何知识卡片",
            format_observations([Observation("search", "机房", [])]),
        )
        failed = Observation("calculate", "9 / 0", "除数不能为 0。", ok=False)
        self.assertIn('calculate("9 / 0") -> 计算失败：除数不能为 0。', format_observations([failed]))
        succeeded = Observation("calculate", "32 * 4", "128")
        self.assertIn('calculate("32 * 4") -> 128', format_observations([succeeded]))


class SettingsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)
        self.config = self.tmp_path / "config.json"

    def write_config(self, data):
        self.config.write_text(json.dumps(data), encoding="utf-8")

    def test_environment_overrides_local_config(self):
        self.write_config(
            {"base_url": "https://file.example/v1", "model": "file-model", "api_key": "file-key", "timeout": 12}
        )
        settings = load_settings(
            {
                "COURSE_AGENT_CONFIG": str(self.config),
                "COURSE_AGENT_MODEL": "env-model",
                "COURSE_AGENT_API_KEY": "env-key",
            }
        )
        self.assertEqual(settings.base_url, "https://file.example/v1")
        self.assertEqual(settings.model, "env-model")
        self.assertEqual(settings.api_key, "env-key")
        self.assertEqual(settings.timeout, 12.0)
        self.assertEqual(settings.temperature, 0.0)
        self.assertEqual(settings.max_tokens, 1024)

    def test_reads_local_config_without_env(self):
        self.write_config(
            {
                "base_url": "https://api.deepseek.com/v1",
                "model": "deepseek-v4-pro",
                "api_key": "sk-local",
                "temperature": 0.2,
                "max_tokens": 512,
                "timeout": 30,
            }
        )
        settings = load_settings({"COURSE_AGENT_CONFIG": str(self.config)})
        self.assertEqual(settings.endpoint, "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(settings.temperature, 0.2)
        self.assertEqual(settings.max_tokens, 512)
        self.assertEqual(settings.timeout, 30.0)

    def test_missing_required_fields_name_the_env_vars(self):
        self.write_config({})
        with self.assertRaises(ModelError) as ctx:
            load_settings({"COURSE_AGENT_CONFIG": str(self.config)})
        message = str(ctx.exception)
        for name in ("COURSE_AGENT_BASE_URL", "COURSE_AGENT_MODEL", "COURSE_AGENT_API_KEY"):
            self.assertIn(name, message)

    def test_missing_explicit_config_file_is_reported(self):
        with self.assertRaisesRegex(ModelError, "找不到模型配置文件"):
            load_settings({"COURSE_AGENT_CONFIG": str(self.tmp_path / "missing.json")})

    def test_invalid_values_are_rejected(self):
        base = {"base_url": "https://x.example/v1", "model": "m", "api_key": "k"}
        cases = [
            ({"timeout": 0}, "timeout"),
            ({"max_tokens": 0}, "max_tokens"),
            ({"temperature": 3}, "temperature"),
            ({"base_url": "ftp://x.example"}, "base_url"),
        ]
        for extra, keyword in cases:
            self.write_config({**base, **extra})
            with self.subTest(extra=extra), self.assertRaisesRegex(ModelError, keyword):
                load_settings({"COURSE_AGENT_CONFIG": str(self.config)})

    def test_secrets_never_appear_in_summary_or_repr(self):
        settings = ModelSettings(base_url="https://example.invalid/v1", model="m", api_key="sk-secret-value")
        self.assertNotIn("sk-secret-value", repr(settings))
        self.assertNotIn("sk-secret-value", json.dumps(settings.summary()))
        model = ChatModel(settings, transport=ScriptedTransport([]))
        self.assertNotIn("sk-secret-value", repr(model))
        self.assertEqual(settings.endpoint, "https://example.invalid/v1/chat/completions")
        explicit = ModelSettings(
            base_url="https://example.invalid/v1/chat/completions/", model="m", api_key="k"
        )
        self.assertEqual(explicit.endpoint, "https://example.invalid/v1/chat/completions")

    def test_create_model_factory_reads_local_config(self):
        self.write_config(
            {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-v4-pro", "api_key": "sk-test"}
        )
        saved = {key: os.environ.pop(key) for key in list(os.environ) if key.startswith("COURSE_AGENT_")}
        self.addCleanup(os.environ.update, saved)
        with mock.patch.dict(os.environ, {"COURSE_AGENT_CONFIG": str(self.config)}):
            model = load_model("course_agent.backend:create_model")
        self.assertTrue(callable(model.next_action))
        self.assertTrue(callable(model.answer))
        self.assertEqual(model.settings.model, "deepseek-v4-pro")


class AdapterLoopTests(unittest.TestCase):
    QUESTION = "先查因果掩码的作用，再计算 128 * 4，最后结合卡片简要回答。"

    def test_agent_runs_search_calculate_finish_with_real_observations(self):
        transport = ScriptedTransport(
            [
                '{"name": "search", "argument": "因果掩码"}',
                '{"name": "calculate", "argument": "128 * 4"}',
                '{"name": "finish", "argument": ""}',
                '{"text": "因果掩码在 softmax 之前屏蔽后续位置；128 * 4 = 512。", "citations": ["C02", "C99", "C02"]}',
            ]
        )
        model = ChatModel(make_settings(), transport=transport)
        answer = answer_question(self.QUESTION, "agent", model=model)
        self.assertEqual([step.name for step in answer.trace], ["search", "calculate"])
        self.assertEqual(answer.trace[0].result[0]["id"], "C02")
        self.assertEqual(answer.trace[1].result, "512")
        self.assertEqual(answer.citations, ["C02"])
        self.assertIn("512", answer.text)
        self.assertEqual(len(transport.messages), 4)
        second_prompt = transport.messages[1][1]["content"]
        self.assertIn("[C02]", second_prompt)
        self.assertIn("因果掩码在 softmax 之前屏蔽后续位置", second_prompt)
        third_prompt = transport.messages[2][1]["content"]
        self.assertIn('calculate("128 * 4") -> 512', third_prompt)
        answer_prompt = transport.messages[3][1]["content"]
        self.assertIn("[C02]", answer_prompt)
        self.assertIn("512", answer_prompt)

    def test_modes_share_one_adapter_with_different_tool_policies(self):
        reply = '{"text": "因果掩码在 softmax 之前屏蔽后续位置。", "citations": ["C02"]}'

        direct_transport = ScriptedTransport([reply])
        direct = answer_question(
            "什么是因果掩码？", "direct", model=ChatModel(make_settings(), transport=direct_transport)
        )
        self.assertEqual(direct.trace, [])
        self.assertEqual(direct.citations, [])
        self.assertEqual(len(direct_transport.messages), 1)

        retrieval_transport = ScriptedTransport([reply])
        retrieval = answer_question(
            "什么是因果掩码？", "retrieval", model=ChatModel(make_settings(), transport=retrieval_transport)
        )
        self.assertEqual([step.name for step in retrieval.trace], ["search"])
        self.assertEqual(retrieval.citations, ["C02"])
        self.assertEqual(len(retrieval_transport.messages), 1)
        self.assertIn("[C02]", retrieval_transport.messages[0][1]["content"])

        agent_transport = ScriptedTransport(
            ['{"name": "search", "argument": "因果掩码"}', '{"name": "finish"}', reply]
        )
        agent = answer_question(
            "什么是因果掩码？", "agent", model=ChatModel(make_settings(), transport=agent_transport)
        )
        self.assertEqual([step.name for step in agent.trace], ["search"])
        self.assertEqual(agent.citations, ["C02"])
        self.assertEqual(len(agent_transport.messages), 3)

    def test_tool_failure_is_recorded_and_visible_to_model(self):
        transport = ScriptedTransport(
            [
                '{"name": "calculate", "argument": "9 / 0"}',
                '{"name": "finish"}',
                '{"text": "证据不足：计算失败，除数不能为 0。", "citations": []}',
            ]
        )
        model = ChatModel(make_settings(), transport=transport)
        answer = answer_question("计算 9 / 0", "agent", model=model)
        self.assertEqual(len(answer.trace), 1)
        self.assertFalse(answer.trace[0].ok)
        self.assertIn("除数不能为 0", answer.trace[0].result)
        self.assertIn("证据不足", answer.text)
        second_prompt = transport.messages[1][1]["content"]
        self.assertIn('calculate("9 / 0") -> 计算失败：除数不能为 0。', second_prompt)

    def test_budget_caps_tools_at_three_calls(self):
        transport = ScriptedTransport(
            [
                '{"name": "calculate", "argument": "1 + 1"}',
                '{"name": "calculate", "argument": "2 + 2"}',
                '{"name": "calculate", "argument": "3 + 3"}',
                '{"name": "calculate", "argument": "4 + 4"}',
                '{"text": "结果分别是 2、4、6。", "citations": []}',
            ]
        )
        model = ChatModel(make_settings(), transport=transport)
        answer = answer_question("反复计算", "agent", model=model)
        self.assertEqual(len(answer.trace), 3)
        self.assertEqual([step.result for step in answer.trace], ["2", "4", "6"])
        self.assertEqual(answer.text, "结果分别是 2、4、6。\n已达到操作上限。")
        self.assertEqual(len(transport.messages), 5)
        self.assertIn("必须选择 finish", transport.messages[3][1]["content"])

    def test_evaluation_records_model_errors_per_case(self):
        cases = [
            {"id": "t", "type": "fact", "question": "什么是因果掩码？", "evidence": ["C02"], "expected": ""}
        ]
        timeout_model = ChatModel(make_settings(), transport=ScriptedTransport([ModelError("模型请求超时（5 秒）。")]))
        records = run_suite(cases, ["agent"], model=timeout_model)
        self.assertEqual(records[0].error, "模型请求超时（5 秒）。")
        self.assertIsNone(records[0].answer)

        malformed_model = ChatModel(make_settings(), transport=ScriptedTransport(["这不是 JSON"]))
        records = run_suite(cases, ["agent"], model=malformed_model)
        self.assertIn("JSON", records[0].error)
        self.assertIsNone(records[0].answer)


class _StubHandler(BaseHTTPRequestHandler):
    status = 200
    body = b"{}"
    delay = 0.0
    received = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        received = type(self).received
        received.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "payload": payload,
            }
        )
        if type(self).delay:
            time.sleep(type(self).delay)
        try:
            self.send_response(type(self).status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(type(self).body)))
            self.end_headers()
            self.wfile.write(type(self).body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def log_message(self, format, *args):
        pass


class HttpTransportTests(unittest.TestCase):
    def setUp(self):
        _StubHandler.status = 200
        _StubHandler.body = b"{}"
        _StubHandler.delay = 0.0
        _StubHandler.received = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address[:2]
        self.base_url = f"http://{host}:{port}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_request_uses_openai_payload_and_parses_reply(self):
        _StubHandler.body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"name": "search", "argument": "因果掩码"}',
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        ).encode("utf-8")
        model = ChatModel(make_settings(base_url=self.base_url))
        action = model.next_action("什么是因果掩码？", [])
        self.assertEqual(action, Action("search", "因果掩码"))
        self.assertEqual(len(_StubHandler.received), 1)
        request = _StubHandler.received[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["authorization"], "Bearer sk-test-secret")
        self.assertEqual(request["payload"]["model"], "test-model")
        self.assertEqual(request["payload"]["temperature"], 0.0)
        self.assertEqual(request["payload"]["max_tokens"], 256)
        self.assertEqual(request["payload"]["messages"][0]["role"], "system")
        self.assertIn("什么是因果掩码？", request["payload"]["messages"][1]["content"])

    def test_http_error_includes_api_message(self):
        _StubHandler.status = 401
        _StubHandler.body = b'{"error": {"message": "Authentication Fails"}}'
        model = ChatModel(make_settings(base_url=self.base_url))
        with self.assertRaisesRegex(ModelError, "HTTP 401.*Authentication Fails"):
            model.next_action("问题", [])

    def test_slow_server_triggers_timeout_error(self):
        _StubHandler.delay = 0.6
        _StubHandler.body = b'{"choices": [{"message": {"content": "{}"}}]}'
        model = ChatModel(make_settings(base_url=self.base_url, timeout=0.1))
        started = time.monotonic()
        with self.assertRaisesRegex(ModelError, "超时"):
            model.next_action("问题", [])
        self.assertLess(time.monotonic() - started, 3.0)

    def test_malformed_response_and_truncated_output_are_model_errors(self):
        model = ChatModel(make_settings(base_url=self.base_url))
        _StubHandler.body = b"not json"
        with self.assertRaisesRegex(ModelError, "格式无法解析"):
            model.next_action("问题", [])
        _StubHandler.body = b'{"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}'
        with self.assertRaisesRegex(ModelError, "截断"):
            model.next_action("问题", [])

    def test_unreachable_endpoint_is_a_model_error(self):
        model = ChatModel(make_settings(base_url="http://127.0.0.1:1/v1", timeout=2))
        with self.assertRaises(ModelError):
            model.next_action("问题", [])


if __name__ == "__main__":
    unittest.main()
