import unittest

from qresafe_eval.prompts import format_prompt


class FakeTokenizer:
    chat_template = None


class PromptTests(unittest.TestCase):
    def test_llama2_format(self):
        self.assertEqual(
            format_prompt("  hello  ", FakeTokenizer(), "llama2"),
            "<s>[INST] hello [/INST]",
        )

    def test_raw_format_is_unchanged(self):
        self.assertEqual(format_prompt(" hello ", FakeTokenizer(), "raw"), " hello ")

    def test_auto_uses_chat_template_when_available(self):
        class TemplatedTokenizer:
            chat_template = "available"

            def apply_chat_template(self, messages, **kwargs):
                return f"{messages[0]['role']}: {messages[0]['content']}"

        self.assertEqual(
            format_prompt("hello", TemplatedTokenizer(), "auto"),
            "user: hello",
        )

    def test_auto_without_template_returns_raw_prompt(self):
        self.assertEqual(format_prompt("hello", FakeTokenizer(), "auto"), "hello")


if __name__ == "__main__":
    unittest.main()
