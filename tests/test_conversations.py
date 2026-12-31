import os
import tempfile
import unittest

from app.conversations import ConversationStore


class TestConversationStore(unittest.TestCase):
    def test_conversations_are_isolated_and_persistent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "conversations.sqlite3")
            store = ConversationStore(path)
            first = store.create()
            second = store.create()
            store.add_turn(first, "第一题", "第一答")
            store.add_turn(second, "第二题", "第二答")

            reopened = ConversationStore(path)
            self.assertEqual(reopened.get_messages(first), [
                {"role": "user", "content": "第一题"},
                {"role": "assistant", "content": "第一答"},
            ])
            self.assertEqual(reopened.get_messages(second)[0]["content"], "第二题")
            reopened.delete(first)
            self.assertEqual(reopened.get_messages(first), [])


if __name__ == "__main__":
    unittest.main()
