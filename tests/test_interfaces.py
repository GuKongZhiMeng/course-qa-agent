import unittest

from course_agent.agent import Action
from course_agent.evaluate import run_suite
from course_agent.model_adapter import Draft, ModelError, load_model
from course_agent.modes import answer_question


class FixtureModel:
    def next_action(self, question, observations):
        if not observations:
            return Action("search", "因果掩码")
        if len(observations) == 1:
            return Action("calculate", "32 * 4")
        return Action("finish")

    def answer(self, question, observations):
        if question == "模拟超时":
            raise ModelError("模型超时")
        text = str(observations[-1].result) if observations else "直接回答"
        return Draft(text, ["C02", "不存在", "C02"])


def create_model():
    return FixtureModel()


class InterfaceTests(unittest.TestCase):
    def test_modes_use_separate_tool_policies_and_real_observations(self):
        model = load_model(f"{__name__}:create_model")
        direct = answer_question("因果掩码怎么计算？", "direct", model=model)
        once = answer_question("因果掩码怎么计算？", "retrieval", model=model)
        agent = answer_question("因果掩码怎么计算？", "agent", model=model)
        self.assertEqual(direct.trace, [])
        self.assertEqual(direct.citations, [])
        self.assertEqual([step.name for step in once.trace], ["search"])
        self.assertEqual(once.citations, ["C02"])
        self.assertEqual([step.name for step in agent.trace], ["search", "calculate"])
        self.assertEqual(agent.text, "128")
        self.assertEqual(agent.citations, ["C02"])

    def test_eval_keeps_expected_model_errors_per_case(self):
        cases = [
            {"id": "1", "type": "fact", "question": "模拟超时", "evidence": [], "expected": ""},
            {"id": "2", "type": "fact", "question": "因果掩码", "evidence": ["C02"], "expected": "C02"},
        ]
        records = run_suite(cases, ["direct", "agent"], model=FixtureModel())
        self.assertEqual([record.error for record in records], ["模型超时", "模型超时", None, None])
        self.assertEqual(records[-1].answer.citations, ["C02"])


if __name__ == "__main__":
    unittest.main()
