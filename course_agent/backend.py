"""OpenAI-compatible chat model backend for the course QA agent.

`create_model()` is the zero-argument factory used by
`--model-factory course_agent.backend:create_model`. Settings are read from
environment variables first and fall back to a local JSON config file, so the
API key stays outside the repository. The returned adapter implements
`ModelAdapter.next_action` and `ModelAdapter.answer`.
"""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import socket
from typing import Any, Mapping, Protocol, Sequence
import urllib.error
import urllib.request

from .agent import Action, Observation
from .model_adapter import Draft, ModelError

ENV_PREFIX = "COURSE_AGENT_"
ACTION_NAMES = ("search", "calculate", "finish")
MAX_TOOL_CALLS = 3
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TIMEOUT = 60.0

_FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

ACTION_SYSTEM_PROMPT = """你是课程知识问答 Agent 的决策模块。你需要根据已经执行的工具记录，决定下一步调用哪个工具。

可用工具：
- search：检索课程知识卡片。argument 填检索关键词或简短问题，例如 "因果掩码"。
- calculate：对两个数字做一次 +、-、*、/ 运算。argument 填算式，例如 "32 * 4"。
- finish：信息已经足够回答，或已经没有可以继续获取证据的手段时结束。argument 填空字符串。

决策规则：
1. 问题涉及课程概念、定义、规则或参数时，先用 search 查卡片；卡片里的数字是后续计算的依据。
2. 需要精确算术结果时用 calculate，不要心算；算式中的数字应来自问题或检索到的卡片。
3. 如果工具返回失败（如计算失败）或检索未命中，可以修正参数重试一次，或选择 finish。
4. 已经有足够证据回答问题，或再调用工具也不会有帮助时，立即选择 finish。
5. 工具调用次数有限，最多 3 次。

输出要求：只输出一个 JSON 对象，不要输出解释、前后缀或 Markdown 代码块。格式：
{"name": "search | calculate | finish", "argument": "参数字符串"}"""

ANSWER_SYSTEM_PROMPT = """你是课程知识问答助手。请根据问题和工具记录，给出简洁、准确的最终答案。

规则：
1. 如果工具记录为空（没有调用任何工具）：直接运用你自己的知识回答问题，citations 必须为 []；如果问题超出你的知识或无法核实（例如具体时间地点、课程内部通知），请明确说明“证据不足”并说明原因，不要编造。
2. 如果工具记录非空：只依据工具记录中的知识卡片和计算结果回答，不要编造课程事实、参数或来源；涉及算术时直接使用 calculate 返回的结果，不要自行改算。
3. citations 只填写检索记录中实际出现过的卡片 ID（例如 "C02"），且该卡片必须支撑你的回答；没有引用卡片时填空数组 []。
4. 如果检索没有命中、工具失败或记录中没有足够依据，请在 text 中明确说明“证据不足”，并说明缺少什么信息或工具报了什么错。

输出要求：只输出一个 JSON 对象，不要输出解释、前后缀或 Markdown 代码块。格式：
{"text": "最终答案正文", "citations": ["C02"]}"""


@dataclass(frozen=True)
class ModelSettings:
    """Fixed model endpoint, sampling and timeout settings for one adapter."""

    base_url: str
    model: str
    api_key: str = field(repr=False)
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout: float = DEFAULT_TIMEOUT

    @property
    def endpoint(self) -> str:
        url = self.base_url.rstrip("/")
        if url.endswith("/chat/completions"):
            return url
        return f"{url}/chat/completions"

    def summary(self) -> dict[str, object]:
        """Return settings that are safe to print or log; the API key is excluded."""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
        }


def default_config_path() -> Path:
    return Path.home() / ".config" / "course-agent" / "config.json"


def _read_config_file(path: Path, *, required: bool) -> dict[str, Any]:
    if not path.exists():
        if required:
            raise ModelError(f"找不到模型配置文件：{path}")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelError(f"无法读取模型配置文件 {path}：{exc}") from exc
    if not isinstance(data, dict):
        raise ModelError(f"模型配置文件 {path} 应为 JSON 对象。")
    return data


def load_settings(environ: Mapping[str, str] | None = None) -> ModelSettings:
    """Read model settings; environment variables override the local config file."""
    env = os.environ if environ is None else environ
    configured_path = (env.get(f"{ENV_PREFIX}CONFIG") or "").strip()
    config_path = Path(configured_path).expanduser() if configured_path else default_config_path()
    file_values = _read_config_file(config_path, required=bool(configured_path))

    def pick(name: str) -> str | None:
        env_value = (env.get(f"{ENV_PREFIX}{name.upper()}") or "").strip()
        if env_value:
            return env_value
        file_value = file_values.get(name)
        if file_value is not None and str(file_value).strip():
            return str(file_value).strip()
        return None

    missing = [name.upper() for name in ("base_url", "model", "api_key") if pick(name) is None]
    if missing:
        env_names = "、".join(f"{ENV_PREFIX}{name}" for name in missing)
        raise ModelError(
            f"缺少模型配置 {env_names}：请设置环境变量，或在本地配置文件 {config_path} 中"
            "填写 base_url、model、api_key（可用 COURSE_AGENT_CONFIG 指定配置文件路径）。"
            "密钥只保存在本地，不要提交到仓库。"
        )

    base_url = pick("base_url") or ""
    if not base_url.startswith(("http://", "https://")):
        raise ModelError("配置项 base_url 必须以 http:// 或 https:// 开头。")

    temperature = _parse_number(pick("temperature"), float, DEFAULT_TEMPERATURE, "temperature")
    if not 0.0 <= temperature <= 2.0:
        raise ModelError("配置项 temperature 应在 0 到 2 之间。")

    max_tokens = _parse_number(pick("max_tokens"), int, DEFAULT_MAX_TOKENS, "max_tokens")
    if max_tokens <= 0:
        raise ModelError("配置项 max_tokens 必须为正整数。")

    timeout = _parse_number(pick("timeout"), float, DEFAULT_TIMEOUT, "timeout")
    if not timeout > 0:
        raise ModelError("配置项 timeout 必须大于 0。")

    return ModelSettings(
        base_url=base_url,
        model=pick("model") or "",
        api_key=pick("api_key") or "",
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )


def _parse_number(raw: str | None, cast: type, default: Any, name: str) -> Any:
    if raw is None:
        return default
    try:
        return cast(raw)
    except ValueError as exc:
        hint = "整数" if cast is int else "数字"
        raise ModelError(f"配置项 {name} 不是合法的{hint}：{raw!r}") from exc


class ChatTransport(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


class ChatClient:
    """Send one chat-completions request with urllib and return the reply text."""

    def __init__(self, settings: ModelSettings) -> None:
        self.settings = settings

    def complete(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "stream": False,
        }
        request = urllib.request.Request(
            self.settings.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self.settings.api_key}",
            },
            method="POST",
        )
        timeout = self.settings.timeout
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise ModelError(f"模型接口返回 HTTP {exc.code}：{_http_error_detail(exc)}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ModelError(f"模型请求超时（{timeout:g} 秒）。") from exc
            raise ModelError(f"无法连接模型接口：{exc.reason}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise ModelError(f"模型请求超时（{timeout:g} 秒）。") from exc
        except OSError as exc:
            raise ModelError(f"模型请求失败：{exc}") from exc
        return _extract_message(raw)


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
    except OSError:
        body = ""
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"].strip()[:200]
        if isinstance(error, str):
            return error.strip()[:200]
    snippet = " ".join(body.split())
    return snippet[:200] or str(exc.reason)


def _extract_message(raw: str) -> str:
    try:
        data = json.loads(raw)
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content")
        finish_reason = choice.get("finish_reason")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ModelError("模型接口返回的数据格式无法解析。") from exc
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        if finish_reason == "length":
            raise ModelError("模型输出在 max_tokens 处被截断，未返回正文，请调大 max_tokens。")
        raise ModelError("模型返回了空内容。")
    return content.strip()


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ModelError("模型返回了空内容。")
    candidates = [text, *(block.strip() for block in _FENCED_BLOCK.findall(text))]
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            parsed, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    snippet = text if len(text) <= 120 else f"{text[:117]}..."
    raise ModelError(f"模型输出不是合法的 JSON 对象：{snippet}")


def parse_action(raw: str) -> Action:
    """Parse a JSON tool action, raising ModelError on unexpected output."""
    data = _extract_json_object(raw)
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ModelError("模型动作缺少 name 字段。")
    name = name.strip().lower()
    if name not in ACTION_NAMES:
        raise ModelError(f"模型返回了未知动作：{name}。只允许 search、calculate、finish。")
    if name == "finish":
        return Action("finish", "")
    argument = data.get("argument")
    if not isinstance(argument, str) or not argument.strip():
        raise ModelError(f"动作 {name} 缺少字符串参数 argument。")
    if name == "search":
        return Action("search", argument.strip())
    return Action("calculate", argument.strip())


def parse_draft(raw: str) -> Draft:
    """Parse a JSON final answer, raising ModelError on unexpected output."""
    data = _extract_json_object(raw)
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ModelError("模型答案缺少非空的 text 字段。")
    citations = data.get("citations", [])
    if citations is None:
        citations = []
    if not isinstance(citations, list) or not all(isinstance(item, str) for item in citations):
        raise ModelError("模型答案的 citations 必须是字符串列表。")
    return Draft(text.strip(), [item.strip() for item in citations if item.strip()])


def format_observations(observations: Sequence[Observation]) -> str:
    """Render executed tool observations as prompt text for the model."""
    if not observations:
        return "（尚未调用任何工具）"
    lines: list[str] = []
    for index, observation in enumerate(observations, start=1):
        argument = json.dumps(observation.argument, ensure_ascii=False)
        if observation.name == "search":
            cards = observation.result if isinstance(observation.result, list) else []
            if not observation.ok:
                lines.append(f"{index}. search({argument}) -> 检索失败：{observation.result}")
            elif not cards:
                lines.append(f"{index}. search({argument}) -> 未命中任何知识卡片")
            else:
                lines.append(f"{index}. search({argument}) -> 命中 {len(cards)} 张卡片：")
                lines.extend(
                    f"   [{card['id']}] {card['title']}：{card['text']}" for card in cards
                )
        elif observation.name == "calculate":
            if observation.ok:
                lines.append(f"{index}. calculate({argument}) -> {observation.result}")
            else:
                lines.append(f"{index}. calculate({argument}) -> 计算失败：{observation.result}")
        else:
            lines.append(f"{index}. {observation.name}({argument}) -> {observation.result}")
    return "\n".join(lines)


def _action_messages(question: str, observations: Sequence[Observation]) -> list[dict[str, str]]:
    used = len(observations)
    remaining = max(0, MAX_TOOL_CALLS - used)
    if remaining:
        budget = f"已调用工具 {used} 次，最多 {MAX_TOOL_CALLS} 次，还可调用 {remaining} 次。"
    else:
        budget = "工具调用次数已用尽，必须选择 finish。"
    user = (
        f"问题：{question.strip()}\n\n"
        f"已执行的工具记录：\n{format_observations(observations)}\n\n"
        f"{budget}\n"
        "请输出下一步动作的 JSON。"
    )
    return [
        {"role": "system", "content": ACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _answer_messages(question: str, observations: Sequence[Observation]) -> list[dict[str, str]]:
    user = (
        f"问题：{question.strip()}\n\n"
        f"工具记录：\n{format_observations(observations)}\n\n"
        "请输出最终答案的 JSON。"
    )
    return [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


class ChatModel:
    """ModelAdapter that asks an OpenAI-compatible endpoint for JSON actions and answers."""

    def __init__(self, settings: ModelSettings, transport: ChatTransport | None = None) -> None:
        self.settings = settings
        self._transport = transport if transport is not None else ChatClient(settings)

    def __repr__(self) -> str:
        return f"ChatModel({self.settings.summary()!r})"

    def next_action(self, question: str, observations: Sequence[Observation]) -> Action:
        raw = self._transport.complete(_action_messages(question, observations))
        return parse_action(raw)

    def answer(self, question: str, observations: Sequence[Observation]) -> Draft:
        raw = self._transport.complete(_answer_messages(question, observations))
        return parse_draft(raw)


def create_model() -> ChatModel:
    """Zero-argument factory for `--model-factory course_agent.backend:create_model`."""
    return ChatModel(load_settings())
