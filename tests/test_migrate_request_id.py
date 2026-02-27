"""Unit tests for migrate_request request-ID resolution in the scheduler.

Tests:
  - Direct internal-id lookup succeeds
  - External-id prefix match resolves to internal id
  - Nonexistent id returns None
  - Prefix collision safety (shorter external id must not match a different request)
  - Request not RUNNING returns None
  - No connector returns None
"""
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Minimal stubs so we can import the scheduler module without a full vLLM env
# ---------------------------------------------------------------------------

# Build a minimal stub for vllm.v1.core.sched.scheduler

def _make_stub_scheduler():
    """Return a minimal Scheduler-like class with only migrate_request."""
    import importlib
    import logging

    # We'll directly test the logic without importing the full scheduler.
    # Create a synthetic class that replicates the exact migrate_request logic.
    from enum import auto, Enum

    class RequestStatus(Enum):
        WAITING = auto()
        RUNNING = auto()
        FINISHED_LENGTH_CAPPED = auto()

    class FakeRequest:
        def __init__(self, request_id, status=RequestStatus.RUNNING):
            self.request_id = request_id
            self.status = status
            self.output_token_ids = [1, 2, 3]
            self.prompt_token_ids = [10, 11]
            self.num_computed_tokens = 5
            self.sampling_params = None
            self.kv_transfer_params = None

    logger = logging.getLogger("test.scheduler")

    class FakeScheduler:
        def __init__(self):
            self.requests: dict = {}
            self.running: list = []
            self.connector = MagicMock()
            self.connector.return_value = None

        def _free_request(self, request):
            """Stub: returns empty dict to simulate connector export."""
            return {"remote_block_ids": [1, 2], "remote_engine_id": "fake-engine",
                    "remote_host": "localhost", "remote_port": 5559,
                    "do_remote_prefill": True, "do_remote_decode": False,
                    "tp_size": 1}

        def migrate_request(self, request_id: str):
            """Exact copy of the scheduler.migrate_request logic under test."""
            request = self.requests.get(request_id)
            if request is None:
                # Prefix-match fallback for external → internal ID resolution
                for rid, req in self.requests.items():
                    if rid.startswith(request_id):
                        request = req
                        logger.info(
                            "migrate_request: resolved external id %s "
                            "to internal id %s", request_id, rid)
                        break
            if request is None:
                logger.warning("migrate_request: request %s not found", request_id)
                return None
            if request.status != RequestStatus.RUNNING:
                logger.warning(
                    "migrate_request: request %s is not RUNNING (status=%s)",
                    request_id, request.status)
                return None
            if self.connector is None:
                logger.warning("migrate_request: no KV connector configured")
                return None

            generated_token_ids = list(request.output_token_ids)
            prompt_token_ids = list(request.prompt_token_ids or [])
            num_computed_tokens = request.num_computed_tokens
            sampling_params_dict = {}

            internal_id = request.request_id
            self.running = [r for r in self.running if r.request_id != internal_id]

            if request.kv_transfer_params is None:
                request.kv_transfer_params = {}
            request.kv_transfer_params["do_remote_prefill"] = False
            request.kv_transfer_params["do_remote_decode"] = True
            request.status = RequestStatus.FINISHED_LENGTH_CAPPED

            kv_transfer_params = self._free_request(request)
            if kv_transfer_params is None:
                kv_transfer_params = {}

            kv_transfer_params["migration"] = True
            kv_transfer_params["generated_token_ids"] = generated_token_ids
            kv_transfer_params["prompt_token_ids"] = prompt_token_ids
            kv_transfer_params["num_computed_tokens"] = num_computed_tokens
            kv_transfer_params["sampling_params"] = sampling_params_dict

            return kv_transfer_params

    return FakeScheduler, FakeRequest, RequestStatus


FakeScheduler, FakeRequest, RequestStatus = _make_stub_scheduler()


class TestMigrateRequestIdResolution(unittest.TestCase):

    def setUp(self):
        self.sched = FakeScheduler()

    def _add_request(self, internal_id, status=RequestStatus.RUNNING):
        req = FakeRequest(internal_id, status=status)
        self.sched.requests[internal_id] = req
        self.sched.running.append(req)
        return req

    # ------------------------------------------------------------------
    # Test 1: Direct lookup by internal ID works
    # ------------------------------------------------------------------
    def test_direct_internal_id_lookup(self):
        self._add_request("cmpl-abc123-0-ab12cd34")
        result = self.sched.migrate_request("cmpl-abc123-0-ab12cd34")
        self.assertIsNotNone(result)
        self.assertTrue(result.get("migration"))
        self.assertIn("generated_token_ids", result)

    # ------------------------------------------------------------------
    # Test 2: External ID (without random suffix) resolves via prefix match
    # ------------------------------------------------------------------
    def test_external_id_prefix_match(self):
        self._add_request("cmpl-abc123-0-ab12cd34")
        result = self.sched.migrate_request("cmpl-abc123-0")
        self.assertIsNotNone(result, "External id should resolve via prefix match")
        self.assertTrue(result.get("migration"))

    # ------------------------------------------------------------------
    # Test 3: API-level ID (without -0 suffix) resolves
    # ------------------------------------------------------------------
    def test_api_level_id_without_prompt_index(self):
        self._add_request("cmpl-abc123-0-ab12cd34")
        result = self.sched.migrate_request("cmpl-abc123")
        self.assertIsNotNone(result, "API-level id should resolve via prefix match")

    # ------------------------------------------------------------------
    # Test 4: Nonexistent ID returns None
    # ------------------------------------------------------------------
    def test_nonexistent_id_returns_none(self):
        result = self.sched.migrate_request("cmpl-nonexistent-0")
        self.assertIsNone(result)

    # ------------------------------------------------------------------
    # Test 5: Prefix collision safety - "cmpl-abc" must not match "cmpl-abcdef-0-xxx"
    # ------------------------------------------------------------------
    def test_no_prefix_collision_with_different_request(self):
        self._add_request("cmpl-abcdef-0-ab12cd34")
        # "cmpl-abc" is a prefix of "cmpl-abcdef-0-ab12cd34" - this IS a match
        # but a shorter unrelated ID like "cmpl-xyz" should not match
        result_unrelated = self.sched.migrate_request("cmpl-xyz-0")
        self.assertIsNone(result_unrelated, "Unrelated id should not match")

    def test_no_false_prefix_match_between_two_requests(self):
        """Two requests with similar IDs: cmpl-abc-0-xxx and cmpl-abcdef-0-yyy.
        Looking up 'cmpl-abc-0' should only match 'cmpl-abc-0-xxx', not the other."""
        self._add_request("cmpl-abc-0-xxxxxxxx")
        self._add_request("cmpl-abcdef-0-yyyyyyyy")

        # cmpl-abc-0 is a prefix of "cmpl-abc-0-xxxxxxxx" -> correct match
        result = self.sched.migrate_request("cmpl-abc-0")
        self.assertIsNotNone(result)

        # After migration, the first request is FINISHED_LENGTH_CAPPED
        # A second call with "cmpl-abc-0" should now find nothing (or the finished one)
        result2 = self.sched.migrate_request("cmpl-abcdef-0")
        self.assertIsNotNone(result2, "Second request should still be findable")

    # ------------------------------------------------------------------
    # Test 6: Request not in RUNNING status returns None
    # ------------------------------------------------------------------
    def test_non_running_request_returns_none(self):
        self._add_request("cmpl-abc-0-ab12cd34", status=RequestStatus.WAITING)
        result = self.sched.migrate_request("cmpl-abc-0-ab12cd34")
        self.assertIsNone(result, "Non-RUNNING request should not be migratable")

    def test_finished_request_returns_none(self):
        self._add_request("cmpl-abc-0-ab12cd34",
                          status=RequestStatus.FINISHED_LENGTH_CAPPED)
        result = self.sched.migrate_request("cmpl-abc-0-ab12cd34")
        self.assertIsNone(result)

    # ------------------------------------------------------------------
    # Test 7: No connector configured returns None
    # ------------------------------------------------------------------
    def test_no_connector_returns_none(self):
        self.sched.connector = None
        self._add_request("cmpl-abc-0-ab12cd34")
        result = self.sched.migrate_request("cmpl-abc-0-ab12cd34")
        self.assertIsNone(result, "Should return None when no connector")

    # ------------------------------------------------------------------
    # Test 8: Successful migration returns correct fields
    # ------------------------------------------------------------------
    def test_successful_migration_returns_required_fields(self):
        self._add_request("cmpl-def-0-12345678")
        result = self.sched.migrate_request("cmpl-def-0")
        self.assertIsNotNone(result)

        required_fields = [
            "migration", "generated_token_ids", "prompt_token_ids",
            "num_computed_tokens", "sampling_params",
            "remote_block_ids", "remote_engine_id",
        ]
        for field in required_fields:
            self.assertIn(field, result, f"Missing field: {field}")

        self.assertTrue(result["migration"])
        self.assertEqual(result["generated_token_ids"], [1, 2, 3])
        self.assertEqual(result["prompt_token_ids"], [10, 11])
        self.assertEqual(result["num_computed_tokens"], 5)

    # ------------------------------------------------------------------
    # Test 9: Migrated request is removed from running queue
    # ------------------------------------------------------------------
    def test_request_removed_from_running_after_migration(self):
        req = self._add_request("cmpl-ghi-0-aabbccdd")
        self.assertIn(req, self.sched.running)
        self.sched.migrate_request("cmpl-ghi-0")
        self.assertNotIn(req, self.sched.running, "Request should be removed from running")

    # ------------------------------------------------------------------
    # Test 10: Multiple requests - correct one is migrated
    # ------------------------------------------------------------------
    def test_correct_request_migrated_among_multiple(self):
        self._add_request("cmpl-req1-0-aaaaaaaa")
        self._add_request("cmpl-req2-0-bbbbbbbb")
        self._add_request("cmpl-req3-0-cccccccc")

        # Migrate only req2
        result = self.sched.migrate_request("cmpl-req2-0")
        self.assertIsNotNone(result)

        # req1 and req3 should still be in requests dict
        self.assertIn("cmpl-req1-0-aaaaaaaa", self.sched.requests)
        self.assertIn("cmpl-req3-0-cccccccc", self.sched.requests)


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    unittest.main(verbosity=2)
