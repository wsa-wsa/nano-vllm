from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from nanovllm.engine.scheduler import Scheduler


class PrefixScheduler(Scheduler):
    """Opt-in TP=1 scheduler path backed by Prefix cache semantics."""

    block_manager_cls = PrefixBlockManager
