import unittest

from course_agent.agent import Action, run_agent


class DemoTests(unittest.TestCase):
    def test_retrieval_has_source(self):
        answer = run_agent("什么是因果掩码？")
        self.assertEqual(answer.citations, ["C02"])
        self.assertIn("屏蔽后续位置", answer.text)

    def test_math_and_missing_evidence(self):
        self.assertEqual(run_agent("计算 128 * 4").text, "128 * 4 = 512")
        self.assertIn("证据不足", run_agent("下周机房在哪里？").text)

    def test_bad_math_reports_error(self):
        answer = run_agent("计算 9 / 0")
        self.assertFalse(answer.trace[0].ok)
        self.assertIn("除数不能为 0", answer.text)

    def test_compound_expression_is_not_partially_evaluated(self):
        answer = run_agent("计算 1 + 2 * 3")
        self.assertFalse(answer.trace[0].ok)
        self.assertIn("只接受两个数字", answer.text)

    def test_budget_stops_repeated_tools(self):
        class RepeatedSearch:
            def next_action(self, question, observations):
                return Action("search", question)

        answer = run_agent("未知题", RepeatedSearch(), max_tools=2)
        self.assertEqual(len(answer.trace), 2)
        self.assertIn("已达到操作上限", answer.text)
