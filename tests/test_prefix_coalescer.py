import unittest

from nanovllm.config import Config
from nanovllm.engine.prefix_coalescer import PrefixCoalescer, PrefixRequest


class PrefixCoalescerTests(unittest.TestCase):
    def test_saved_work_floor_preserves_small_batch_latency_policy(self):
        floor = Config.__dataclass_fields__["prefix_coalescing_min_saved_tokens"].default
        self.assertEqual(floor, 5120)

        def requests(fanout):
            shared = tuple(range(1280))
            return tuple(
                PrefixRequest(index, shared + (1000 + index,))
                for index in range(fanout)
            )

        four_policy = PrefixCoalescer(256, min_saved_tokens=floor)
        five_policy = PrefixCoalescer(256, min_saved_tokens=floor)
        four = four_policy.plan_admissions(requests(4), (), 8)
        five = five_policy.plan_admissions(requests(5), (), 8)
        self.assertEqual(len(four), 4)
        self.assertFalse(four_policy.deferrals)
        self.assertEqual(len(five), 1)
        self.assertEqual(len(five_policy.deferrals), 4)

    def test_deferred_follower_does_not_block_unrelated_admission(self):
        policy = PrefixCoalescer(3)
        producer = PrefixRequest("producer", (1, 2, 3, 4))
        follower = PrefixRequest("follower", (1, 2, 3, 9))
        unrelated = PrefixRequest("unrelated", (7, 8, 9))
        plan = policy.plan_admissions((follower, unrelated), (producer,), 1)
        self.assertEqual(tuple(item.request_id for item in plan), ("unrelated",))
        self.assertEqual(
            {item.follower_id for item in policy.deferrals}, {"follower"}
        )


if __name__ == "__main__":
    unittest.main()
