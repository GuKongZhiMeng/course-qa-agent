# 面向课程知识卡片的可验证问答 Agent

| 组员姓名 | 学号 | 负责模块 |
| --- | --- | --- |
| 付志伟（组长） | 241250102 | 接口、仓库与集成测试 |
| 待填写 | 待填写 | 知识卡片与检索 |
| 韩笑 | 241250079 | 模型接入与工具循环 |
| 待填写 | 待填写 | 评测、演示与文档 |

## 背景与设计

课程问答常涉及概念查证、计算和资料不足三类情况。项目比较直接回答、一次检索和多步工具调用，观察加入工具后，哪些答案更准确、哪些结论有出处。知识卡片保存在本地 JSON。Agent 根据观察选择下一步，最多执行 3 次工具调用。

组员从[开发与交接指引](docs/team-guide.md)领取任务。文档包含 Lab4–Lab6 卡片选题、接口约定、分支建议与验收用例。选题范围和难度对比见[项目难度评估](docs/project-scope.md)。

## 本地运行

在含有此 README 的目录使用 Python 3.10 或更新版本。基础框架只用 Python 标准库。Windows 可用 `py -3` 代替 `python`。

```powershell
python -m course_agent "什么是因果掩码？" --trace
python -m course_agent "计算 128 * 4" --trace
python -m course_agent "下周机房在哪里？"
python -m unittest discover -s tests -v
python -m course_agent.evaluate --mode offline
```

### 模型模式

接入实现 `ModelAdapter` 的模型工厂后，可以通过同一入口运行三组对照。以下命令使用待实现的 `course_agent.backend:create_model` 作为工厂示例。

```powershell
python -m course_agent "什么是因果掩码？" --mode agent --model-factory course_agent.backend:create_model --trace
python -m course_agent.evaluate --cases eval/cases.json --mode direct --mode retrieval --mode agent --model-factory course_agent.backend:create_model --output evaluation.jsonl
```

## 模块

- `course_agent/agent.py` 定义动作、观察、答案和工具循环。默认离线版返回命中的证据片段与计算结果。
- `course_agent/tools.py` 实现关键词检索和单步四则运算。离线演示用“计算”加完整表达式触发计算器，例如“计算 128 * 4”。
- `course_agent/model_adapter.py` 定义待接入的模型接口。三种对照模式统一走 `course_agent/modes.py`。
- `course_agent/__main__.py` 提供命令行入口，`--trace` 显示观察与引用。`course_agent/evaluate.py` 把逐题结果导出为 JSONL，供组员评分。
- `data/cards.json` 含四条自写示例。按同一字段增加知识卡片，`id` 保持唯一。
- `eval/examples.json` 含三道开发时期的示例题。小组后续另建固定正式题集。
- `tests/` 覆盖基础流程。

## 结果与继续开发

当前离线验收用例可返回概念片段和来源 `C02`、得到 512，以及在缺少依据时给出“证据不足”。三种对照模式的调度与评测导出已搭好，可用测试模型验证接口。真实模型、完整知识卡、正式题集和实测结果由组员按分工补齐。

## 来源与许可证

知识卡片是基于课程 Lab4–Lab6 概念写成的原创简述。基础框架不附原讲义、原课程资料或外部模型权重。接入外部模型、开源代码或额外资料后，在此补充实际来源与适用许可。
