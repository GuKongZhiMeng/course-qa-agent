# 模型接入与工具循环（成员 3：韩笑 241250079）

本文件是任务三的配置说明、运行命令、真实模型轨迹与错误案例，供组长和成员 4 联调、评测时使用。实现只用 Python 标准库（`urllib.request` 调用 OpenAI 兼容的 Chat Completions 接口），API 密钥只保存在本机，不进入仓库。

## 1. 实现范围

| 文件 | 内容 |
| --- | --- |
| `course_agent/backend.py` | `create_model()` 工厂；`ChatModel` 实现 `ModelAdapter.next_action` 与 `answer`；动作/答案 JSON 解析；超时与失败状态处理 |
| `tests/test_backend.py` | 解析、配置、HTTP 传输（含超时/HTTP 错误）、三模式调度、工具失败、3 次调用上限等单元测试 |
| `docs/model-setup.md` | 本说明文档 |

`agent.py` 的工具循环与 `tools.py` 的计算器沿用现有框架实现：`collect_observations(..., max_tools=3)` 已保证最多 3 次真实工具调用，非法算式或除零由 `calculate()` 抛出 `ValueError` 并记录为 `ok=False` 的失败观察；本次为其补齐了模型侧的解析、超时、失败状态测试。

## 2. 配置说明

配置读取顺序：**环境变量 > 本地配置文件**（前者非空时覆盖后者）。必填项缺失时抛出 `ModelError` 并列出缺少的变量名。

| 环境变量 | 本地配置字段 | 必填 | 默认 | 说明 |
| --- | --- | --- | --- | --- |
| `COURSE_AGENT_BASE_URL` | `base_url` | 是 | — | OpenAI 兼容接口根地址，如 `https://api.deepseek.com/v1`；也可直接写完整的 `/chat/completions` 地址 |
| `COURSE_AGENT_MODEL` | `model` | 是 | — | 模型名，如 `deepseek-v4-pro` |
| `COURSE_AGENT_API_KEY` | `api_key` | 是 | — | 接口密钥，只留在本地 |
| `COURSE_AGENT_TEMPERATURE` | `temperature` | 否 | `0` | 采样温度（0–2）；推理模型可能忽略该参数 |
| `COURSE_AGENT_MAX_TOKENS` | `max_tokens` | 否 | `1024` | 单次回复上限；推理模型的思考 token 也计入，过小会截断并报错 |
| `COURSE_AGENT_TIMEOUT` | `timeout` | 否 | `60` | 请求超时秒数 |
| `COURSE_AGENT_CONFIG` | — | 否 | `~/.config/course-agent/config.json` | 指定本地配置文件路径 |

### 本地配置文件（推荐）

默认路径 `C:\Users\<用户名>\.config\course-agent\config.json`（macOS/Linux 为 `~/.config/course-agent/config.json`），位于仓库之外，不会被提交：

```json
{
  "base_url": "https://api.deepseek.com/v1",
  "model": "deepseek-v4-pro",
  "api_key": "sk-你的密钥",
  "temperature": 0,
  "max_tokens": 1024,
  "timeout": 60
}
```

### 其他 OpenAI 兼容服务示例

| 服务 | `base_url` | `model` 示例 |
| --- | --- | --- |
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-v4-pro` / `deepseek-flash` |
| 智谱 BigModel | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-flash`（以账号可用模型为准） |
| 阿里百炼 DashScope | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` / `qwen-turbo` |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` |
| 本地 Ollama | `http://localhost:11434/v1` | 已拉取的模型名，如 `qwen2.5:7b`（`api_key` 填任意占位符） |

只使用环境变量时（PowerShell）：

```powershell
$env:COURSE_AGENT_BASE_URL = "https://api.deepseek.com/v1"
$env:COURSE_AGENT_MODEL = "deepseek-v4-pro"
$env:COURSE_AGENT_API_KEY = "sk-你的密钥"
```

## 3. 运行命令

```powershell
# 模型模式单题 + 轨迹
python -m course_agent "请先检索因果掩码的卡片，再用计算器计算 128 * 4，最后结合卡片内容简要回答。" --mode agent --model-factory course_agent.backend:create_model --trace

# 三模式对照（直接 / 一次检索 / Agent）
python -m course_agent "什么是因果掩码？" --mode direct    --model-factory course_agent.backend:create_model --trace
python -m course_agent "什么是因果掩码？" --mode retrieval --model-factory course_agent.backend:create_model --trace
python -m course_agent "什么是因果掩码？" --mode agent     --model-factory course_agent.backend:create_model --trace

# 批量评测导出 JSONL（正式题集由成员 4 的 eval/cases.json 提供，命令不变）
python -m course_agent.evaluate --cases eval/examples.json --mode direct --mode retrieval --mode agent --model-factory course_agent.backend:create_model --output evaluation.jsonl

# 单元测试（含离线与模型模式）
python -m unittest discover -s tests -v
```

## 4. 模型输出协议与失败处理

### 4.1 动作协议（`next_action`）

每次调用把问题、已执行工具记录（命中的卡片 ID/标题/正文、计算结果或错误信息）和剩余调用次数发给模型，要求只输出一个 JSON 对象：

```json
{"name": "search", "argument": "因果掩码"}
```

- `name` 只允许 `search`、`calculate`、`finish`；`finish` 忽略并清空 `argument`。
- 解析容错：直接 JSON、Markdown 代码块包裹、前后带说明文字的 JSON 均可解析；`name` 忽略大小写与首尾空白。
- 以下情况抛出 `ModelError`：不是 JSON、缺少 `name`、未知动作、`search`/`calculate` 缺少非空字符串 `argument`。

### 4.2 答案协议（`answer`）

要求只输出：

```json
{"text": "最终答案正文", "citations": ["C02"]}
```

- 有工具记录时只依据卡片与计算结果作答，`citations` 填检索命中过的卡片 ID；CLI 仍会过滤本轮未命中的 ID（双保险）。
- **无工具记录时（`direct` 基线）** 允许模型用自己的知识直接回答，`citations` 必须为 `[]`；无法核实的信息要求明确说明“证据不足”。这样 `direct` 才是真正的“直接回答”基线，而不是一律拒答。
- `citations` 省略或 `null` 视为 `[]`；不是字符串列表、`text` 为空、非 JSON 均抛 `ModelError`。

### 4.3 失败状态

| 场景 | 表现 |
| --- | --- |
| 请求超时 | `ModelError("模型请求超时（<timeout> 秒）。")` |
| 连接失败 | `ModelError("无法连接模型接口：…")` |
| HTTP 非 2xx | `ModelError("模型接口返回 HTTP <code>：<接口错误信息>")` |
| 响应格式异常/空内容 | `ModelError`；`finish_reason=length` 且无正文时报“在 max_tokens 处被截断” |
| 输出不符合 JSON 协议 | `ModelError` |
| 工具执行失败（如 `9 / 0`） | 不中断循环，记录 `Observation(ok=False)` 并把失败信息交给模型决定重试或结束 |
| 模型调用失败（单题） | `evaluate.run_suite` 把错误写入 `Record.error`，该题计入分母；CLI 以退出码 1 输出错误信息 |

### 4.4 3 次工具调用上限

- 提示词中给出剩余预算，用尽时提示“必须选择 finish”。
- 硬约束在 `agent.collect_observations`：最多执行 3 次工具；若第 4 次仍请求工具，不执行，`limit_hit=True`，最终答案后追加“已达到操作上限。”。

## 5. 真实模型运行记录

### 5.1 模型设置（实测）

| 项 | 值 |
| --- | --- |
| 服务 | DeepSeek 开放平台（OpenAI 兼容） |
| `base_url` | `https://api.deepseek.com/v1` |
| `model` | `deepseek-v4-pro` |
| `temperature` | `0` |
| `max_tokens` | `1024` |
| `timeout` | `60` |
| 实测日期 | 2026-12-25 |

> 正式评测请固定同一组设置（`model`/`temperature`/`max_tokens`/`timeout`），并把它们记入结果表；密钥只留在本地配置。

### 5.2 多步轨迹（检索 → 计算 → 结束）

命令：`python -m course_agent "请先检索因果掩码的卡片，再用计算器计算 128 * 4，最后结合卡片内容简要回答。" --mode agent --model-factory course_agent.backend:create_model --trace`

```json
{
  "text": "因果掩码（C02）指解码器在位置 i 只能关注自身和前面的位置，并在 softmax 之前屏蔽后续位置。计算 128 * 4 = 512。",
  "citations": ["C02"],
  "trace": [
    {
      "name": "search",
      "argument": "因果掩码",
      "result": [
        {
          "id": "C02",
          "title": "因果注意力掩码",
          "text": "解码器在位置 i 可以关注自身和前面的位置。因果掩码在 softmax 之前屏蔽后续位置。"
        }
      ],
      "ok": true
    },
    {
      "name": "calculate",
      "argument": "128 * 4",
      "result": "512",
      "ok": true
    }
  ]
}
```

三次工具调用（两次检索 + 一次计算）的真实输出：

命令：`python -m course_agent "请先检索因果掩码的卡片，再检索 GCN 过平滑的卡片，然后用计算器计算 128 * 4，最后简要总结。" --mode agent --model-factory course_agent.backend:create_model --trace`

```json
{
  "text": "因果掩码：解码器在位置 i 可以关注自身和前面的位置，并在 softmax 之前屏蔽后续位置。GCN 过平滑：GCN 聚合邻域特征，反复聚合可能使相邻节点的表示趋同，削弱类别之间的区分。128 * 4 = 512。",
  "citations": ["C02", "C03"],
  "trace": [
    {"name": "search", "argument": "因果掩码", "result": [{"id": "C02", "title": "因果注意力掩码", "text": "解码器在位置 i 可以关注自身和前面的位置。因果掩码在 softmax 之前屏蔽后续位置。"}], "ok": true},
    {"name": "search", "argument": "GCN 过平滑", "result": [{"id": "C03", "title": "GCN 与过平滑", "text": "GCN 聚合邻域特征。反复聚合可能使相邻节点的表示趋同，削弱类别之间的区分。"}], "ok": true},
    {"name": "calculate", "argument": "128 * 4", "result": "512", "ok": true}
  ]
}
```

说明：现有 4 张示例卡（C01–C04）不含数值参数，因此联调先用题面给出算式的组合题验证多步调度。成员 2 的「滑动窗口演示配置」卡（含窗口长度 32）合入后，按团队指引直接复跑“先查参数再算”题即可，命令不变：

```powershell
python -m course_agent "按演示配置，4 个完整窗口共处理多少 token，重复部分也计入？" --mode agent --model-factory course_agent.backend:create_model --trace
```

### 5.3 无证据题（拒答）

命令：`python -m course_agent "下周机房在哪里？" --mode agent --model-factory course_agent.backend:create_model --trace`

```json
{
  "text": "证据不足，未能检索到与“下周机房”或“机房”相关的知识卡片，无法确定下周机房位置。",
  "citations": [],
  "trace": [
    {"name": "search", "argument": "下周机房", "result": [], "ok": true},
    {"name": "search", "argument": "机房", "result": [], "ok": true}
  ]
}
```

模型看到两次空结果后选择 `finish`，答案明确拒答且无引用。

### 5.4 三模式对照示例（`eval/examples.json`，真实模型）

命令：`python -m course_agent.evaluate --cases eval/examples.json --mode direct --mode retrieval --mode agent --model-factory course_agent.backend:create_model --output evaluation.jsonl`

| 题目 | 模式 | 工具调用（trace） | citations | 结果摘要 |
| --- | --- | --- | --- | --- |
| demo-1 什么是因果掩码？ | direct | 无 | `[]` | 用自身知识解释因果掩码（无出处） |
| demo-1 什么是因果掩码？ | retrieval | `search("什么是因果掩码？")` 命中 C02 | `["C02"]` | 依据 C02 回答，屏蔽后续位置 |
| demo-1 什么是因果掩码？ | agent | `search("因果掩码")` 命中 C02 | `["C02"]` | 依据 C02 回答，屏蔽后续位置 |
| demo-2 计算 128 * 4 | direct | 无 | `[]` | 模型自行心算出 512 |
| demo-2 计算 128 * 4 | retrieval | `search("计算 128 * 4")` 未命中 | `[]` | 无计算工具，说明证据不足（未给数值） |
| demo-2 计算 128 * 4 | agent | `calculate("128 * 4") -> 512` | `[]` | 调用计算器得到 512 |
| demo-3 下周机房在哪里？ | direct | 无 | `[]` | 说明证据不足，未编造 |
| demo-3 下周机房在哪里？ | retrieval | `search(...)` 未命中 | `[]` | 说明证据不足 |
| demo-3 下周机房在哪里？ | agent | 两次 `search` 均未命中 | `[]` | 说明证据不足 |

可见 Agent 模式能根据问题主动选择计算工具，并在无证据时停止；`direct` 与 `retrieval` 的差异也体现在出处与拒答上。

## 6. 错误案例与复现

| 案例 | 复现命令 / 用例 | 实际结果 |
| --- | --- | --- |
| 请求超时 | `COURSE_AGENT_TIMEOUT=0.001 python -m course_agent "什么是因果掩码？" --mode direct --model-factory course_agent.backend:create_model` | 退出码 1，输出 `模型请求超时（0.001 秒）。` |
| 超时写入评测记录 | `COURSE_AGENT_TIMEOUT=0.001 python -m course_agent.evaluate --cases eval/examples.json --mode agent --model-factory course_agent.backend:create_model --output evaluation.jsonl` | 每条记录 `"answer": null, "error": "模型请求超时（0.001 秒）。"` |
| HTTP 401（key 无效） | `COURSE_AGENT_API_KEY=sk-invalid-key python -m course_agent "什么是因果掩码？" --mode direct --model-factory course_agent.backend:create_model` | 退出码 1，`模型接口返回 HTTP 401：Authentication Fails…` |
| 配置文件缺失 | `COURSE_AGENT_CONFIG=/path/not-exist.json python -m course_agent "什么是因果掩码？" --mode direct --model-factory course_agent.backend:create_model` | 退出码 1，`找不到模型配置文件：…` |
| 工具报错（除零） | `python -m course_agent "请帮我计算 9 / 0" --mode agent --model-factory course_agent.backend:create_model --trace` | `calculate("9 / 0")` 记录 `ok=false`、结果 `除数不能为 0。`；模型据此说明无法计算 |
| 非法动作/答案 JSON | 单元测试 `ActionParsingTests`、`DraftParsingTests`；`AdapterLoopTests.test_evaluation_records_model_errors_per_case` | `ModelError`，评测 `Record.error` 记录错误，不中断整套评测 |
| 3 次上限（预算耗尽） | 单元测试 `AdapterLoopTests.test_budget_caps_tools_at_three_calls` | 第 4 次工具请求不执行，`trace` 长度 3，答案追加“已达到操作上限。” |

工具报错真实输出（`请帮我计算 9 / 0`）：

```json
{
  "text": "无法计算 9 / 0，因为除数不能为 0（数学上未定义）。工具返回：计算失败：除数不能为 0。",
  "citations": [],
  "trace": [
    {"name": "calculate", "argument": "9 / 0", "result": "除数不能为 0。", "ok": false}
  ]
}
```

## 7. 交接与注意事项

- **给组长**：接口未改动共享模块；`load_model("course_agent.backend:create_model")` 可直接通过 `--model-factory` 使用。建议在 README「模型模式」一节链接本文件。
- **给成员 4**：正式评测时固定 `base_url`/`model`/`temperature`/`max_tokens`/`timeout`，并在结果表中记录；`retrieval` 模式没有计算工具，计算类题目会因缺少数值结果而拒答或答错，这是制度设计而非解析故障；`direct` 模式只允许 `citations=[]`。
- **密钥安全**：`api_key` 仅从环境变量或仓库外的本地配置文件读取，`repr`、`summary()`、错误信息均不会输出密钥；`.env` 与本地配置不要提交。测试使用 `sk-test-secret` 假密钥与本地桩服务器，不访问外网。
- **限制**：不支持流式输出与工具调用协议（function calling），动作与答案均靠 JSON 文本约定；推理模型请保留足够的 `max_tokens`。
