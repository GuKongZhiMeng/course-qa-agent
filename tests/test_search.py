import json
import re
import unittest
import unicodedata

from course_agent.tools import CARDS_PATH, search_cards


def fold(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


class CardFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
        cls.by_id = {card["id"]: card for card in cls.cards}

    def test_card_count_schema_and_unique_ids(self):
        self.assertEqual(len(self.cards), 16)
        self.assertEqual(len(self.by_id), len(self.cards))
        for card in self.cards:
            with self.subTest(card=card["id"]):
                self.assertEqual(set(card), {"id", "title", "keywords", "text"})
                self.assertTrue(card["title"].strip())
                self.assertTrue(card["text"].strip())
                self.assertTrue(card["keywords"])
                self.assertTrue(all(isinstance(word, str) and word.strip() for word in card["keywords"]))

    def test_keywords_are_unique_after_normalization(self):
        for card in self.cards:
            with self.subTest(card=card["id"]):
                folded = [fold(word) for word in card["keywords"]]
                self.assertEqual(len(folded), len(set(folded)))

    def test_keeps_original_cards_and_the_multi_step_config(self):
        self.assertEqual(
            [self.by_id[f"C{index:02d}"]["title"] for index in range(1, 5)],
            ["BPE 的合并规则", "因果注意力掩码", "GCN 与过平滑", "GAN 中判别器与生成器"],
        )
        config = self.by_id["C12"]
        self.assertIn("滑动窗口演示配置", config["title"])
        self.assertIn("32 个 token", config["text"])
        self.assertIn("重复部分也计入", config["text"])


class SearchContractTests(unittest.TestCase):
    def test_empty_query_and_no_match_return_empty_list(self):
        for query in ("", "   \n\t", "下周机房在哪里？", "量子纠缠"):
            with self.subTest(query=query):
                self.assertEqual(search_cards(query), [])

    def test_non_positive_limit_returns_empty_list(self):
        self.assertEqual(search_cards("因果掩码", limit=0), [])
        self.assertEqual(search_cards("因果掩码", limit=-1), [])
        self.assertEqual(search_cards("", limit=5), [])

    def test_default_limit_is_two_and_limit_truncates(self):
        self.assertEqual(len(search_cards("GCN")), 2)
        self.assertEqual([hit["id"] for hit in search_cards("GCN", limit=1)], ["C03"])
        self.assertEqual(
            set(search_cards("GCN")[0]),
            {"id", "title", "text"},
        )

    def test_equal_scores_are_ordered_by_id(self):
        # "GCN" matches C03 和 C07 各一次，平分时按 ID 升序。
        self.assertEqual([hit["id"] for hit in search_cards("GCN", limit=4)], ["C03", "C07"])

    def test_synonym_rewrites_find_the_expected_card(self):
        cases = {
            "自连边": "C05",
            "把自己也算进邻居": "C05",
            "对称归一化": "C06",
            "邻居取最大值": "C07",
            "Dirichlet 能量": "C08",
            "为什么除以根号维度": "C09",
            "旋转位置编码": "C10",
            "跳跃连接": "C11",
            "步长": "C12",
            "交替训练": "C13",
            "潜变量插值": "C14",
            "样本多样性": "C15",
            "生成器损失": "C16",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                hits = search_cards(query)
                self.assertTrue(hits)
                self.assertEqual(hits[0]["id"], expected)

    def test_multi_step_config_query_ranks_config_first(self):
        hits = search_cards("按演示配置，4 个完整窗口共处理多少 token，重复部分也计入？")
        self.assertEqual(hits[0]["id"], "C12")
        self.assertIn("32 个 token", hits[0]["text"])

    def test_matching_ignores_case_width_and_whitespace(self):
        self.assertEqual(search_cards("ＧＣＮ", limit=1)[0]["id"], "C03")
        self.assertEqual(search_cards(" layer  norm ")[0]["id"], "C11")
        self.assertEqual(search_cards("Graph SAGE")[0]["id"], "C07")

    def test_existing_card_queries_still_work(self):
        self.assertEqual(search_cards("什么是因果掩码？")[0]["id"], "C02")
        self.assertEqual(search_cards("GCN 过平滑")[0]["id"], "C03")
        self.assertEqual(search_cards("BPE 合并规则")[0]["id"], "C01")
        self.assertEqual(search_cards("生成器和判别器")[0]["id"], "C04")


if __name__ == "__main__":
    unittest.main()
