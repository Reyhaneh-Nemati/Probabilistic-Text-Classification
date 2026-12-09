from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sms_spam.data import Message, deduplicate, read_messages, stratified_split


class DataTests(unittest.TestCase):
    def test_normalize_parse_and_deduplicate(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "messages"
            path.write_text(
                "ham\tHello   WORLD\nham\thello world\nspam\tPrize\nham\tprize\nspam\tCall now\n",
                encoding="utf-8",
            )
            clean, audit = deduplicate(read_messages(path))
        self.assertEqual(clean, [Message(1, 0, "hello world"), Message(5, 1, "call now")])
        self.assertEqual(audit, {
            "duplicate_rows_removed": 1, "conflicting_rows_removed": 2, "conflicting_groups": 1,
        })

    def test_split_is_disjoint_stratified_and_repeatable(self):
        messages = [Message(i, i % 2, f"sms {i}") for i in range(40)]
        splits = stratified_split(messages, seed=42)
        self.assertEqual(splits, stratified_split(messages, seed=42))
        all_rows = [message for rows in splits.values() for message in rows]
        self.assertCountEqual(all_rows, messages)
        self.assertEqual(len({message.text for message in all_rows}), len(messages))
        self.assertEqual([len(rows) for rows in splits.values()], [28, 6, 6])
        for rows in splits.values():
            self.assertEqual(sum(row.label for row in rows), len(rows) // 2)
