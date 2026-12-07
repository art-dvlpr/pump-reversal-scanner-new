"""Regression checks for scanner state stored in the GitHub branch."""

import base64
import json
import unittest
from unittest.mock import Mock

from state_store import GitHubStateStore


class GitHubStateStoreTests(unittest.TestCase):
    def test_load_large_state_via_blob_when_contents_omits_body(self):
        state = {"version": 2, "history": {"POWER-USDT": {"high": 1}}}
        encoded = base64.b64encode(json.dumps(state).encode()).decode()
        store = GitHubStateStore("owner/repo", "test-token")
        store.api = Mock(side_effect=[
            {"sha": "large-blob-sha", "encoding": "none", "content": ""},
            {"encoding": "base64", "content": encoded},
        ])

        self.assertEqual(store.load(), state)
        self.assertEqual(store.sha, "large-blob-sha")
        self.assertTrue(store.branch_ready)
        self.assertEqual(store.api.call_args_list[1].args,
                         ("GET", "/git/blobs/large-blob-sha"))

    def test_load_rejects_missing_blob_body(self):
        store = GitHubStateStore("owner/repo", "test-token")
        store.api = Mock(side_effect=[
            {"sha": "large-blob-sha", "encoding": "none", "content": ""},
            {"encoding": "none", "content": ""},
        ])
        with self.assertRaisesRegex(RuntimeError, "content unavailable"):
            store.load()


if __name__ == "__main__":
    unittest.main()
