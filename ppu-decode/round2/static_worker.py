"""Use a stable contiguous [3, 1] M-RoPE input for compile_sizes=[1]."""
import torch
from lab_worker import LabWorker
from replay_worker import CheckWorker, CheckPackWorker


class StaticPosition:
    def init_device(self):
        result = super().init_device()
        from vllm.v1.worker.gpu.mm.rope import RopeState
        original = RopeState.get_positions

        def positions(state, num_tokens):
            pos = original(state, num_tokens)
            if num_tokens != 1:
                return pos
            if not hasattr(state, "single_pos"):
                state.single_pos = torch.empty(pos.shape, dtype=pos.dtype, device=pos.device)
            # Same address on every step, including dummy runs and graph capture.
            return state.single_pos.copy_(pos)

        RopeState.get_positions = positions
        return result


class StaticWorker(StaticPosition, CheckWorker):
    pass


class StaticPackWorker(StaticPosition, CheckPackWorker):
    pass


class SpecializedLabWorker(StaticPosition, LabWorker):
    pass
