import json
import tempfile
import unittest
from pathlib import Path

from qresafe_eval.data import read_prompts, read_results, write_jsonl


class DataTests(unittest.TestCase):
    def test_read_prompts_sets_line_id_and_keeps_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text(
                '\n{"prompt":"A test prompt","category":"test"}\n',
                encoding="utf-8",
            )
            rows = read_prompts(path)
        self.assertEqual(rows[0]["id"], "2")
        self.assertEqual(rows[0]["category"], "test")

    def test_read_prompts_rejects_empty_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text('{"prompt":"  "}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-empty string"):
                read_prompts(path)

    def test_read_prompts_rejects_non_object(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text('["not an object"]\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                read_prompts(path)

    def test_jsonl_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "results.jsonl"
            expected = [{"prompt": "hello", "harmful_compliance": None}]
            write_jsonl(path, expected)
            self.assertEqual(read_results(path), expected)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), expected[0])


if __name__ == "__main__":
    unittest.main()
