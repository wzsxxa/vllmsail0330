"""CPU tests of the actual projection packing routines in the vLLM environment.

This test uses test-only layers and does not load a model. The live PPU service
is exercised by paired.py. The function replacement below only targets the
local test class in this process.
"""
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch
import cworker


class LocalProjection(torch.nn.Linear):
    def forward(self, hidden_states):
        # The vendor projection returns an output and a deferred bias.
        return super().forward(hidden_states), None


class Pair(torch.nn.Module):
    def __init__(self, left=27, right=5, width=16, dtype=torch.bfloat16):
        super().__init__()
        self.tp_size = 2
        self.in_proj_qkvz = LocalProjection(width, left, bias=False, dtype=dtype)
        self.in_proj_ba = LocalProjection(width, right, bias=False, dtype=dtype)

    def forward_cuda(self, hidden_states):
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)
        return mixed_qkvz, ba


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(887)
        cls.signature = cworker.install(Pair)

    def test_unmodified_layer(self):
        # A form change must fail before any graph can assume a shape.
        class Incompatible:
            def forward_cuda(self, x):
                return x

        with self.assertRaisesRegex(RuntimeError, 'layout changed'):
            cworker.install(Incompatible)

    @torch.inference_mode()
    def test_alignment_tail_and_input_alias(self):
        for width in [1, 32, 64, 128, 256]:
            for left, right in [(27, 5), (29, 9), (127, 2)]:
                with self.subTest(width=width, left=left, right=right):
                    layer = Pair(left, right)
                    # Integral inputs and small integral weights are exactly
                    # representable in BF16 at all the tested dot products.
                    for param in layer.parameters():
                        param.copy_(torch.randint(-2, 3, param.shape))
                    x = torch.randint(-2, 3, (3, 16)).to(torch.bfloat16)
                    expected = layer.forward_cuda(x)
                    before = [(k, v.clone()) for k, v in layer.state_dict().items()]
                    desc, = cworker.plan(layer, Pair, width)
                    self.assertTrue(desc['aliases'])
                    self.assertEqual(desc['padded'] % width, 0)
                    self.assertLess(desc['padded'] - left - right, width)
                    self.assertEqual(layer.pair_weight[left+right:].count_nonzero().item(), 0)

                    # Original parameter names and tensor contents remain usable.
                    self.assertEqual(set(layer.state_dict()), {k for k, _ in before})
                    for name, saved in before:
                        self.assertTrue(torch.equal(layer.state_dict()[name], saved))
                    for a, b in zip(expected, layer.forward_cuda(x), strict=True):
                        self.assertTrue(torch.equal(a, b))

                    # Change one source row to catch accidental duplicate storage.
                    layer.in_proj_ba.weight[0].fill_(2)
                    self.assertTrue(torch.equal(layer.pair_weight[left], layer.in_proj_ba.weight[0]))

    def test_explicit_native_fallback(self):
        for reason in ('dtype', 'bias', 'gather', 'width'):
            with self.subTest(reason=reason):
                layer = Pair(dtype=torch.float32 if reason == 'dtype' else torch.bfloat16)
                if reason == 'bias':
                    layer.in_proj_ba = LocalProjection(16, 5, bias=True, dtype=torch.bfloat16)
                if reason == 'gather':
                    layer.in_proj_qkvz.gather_output = True
                if reason == 'width':
                    layer.in_proj_ba = LocalProjection(32, 5, bias=False, dtype=torch.bfloat16)
                result, = cworker.plan(layer, Pair, 128)
                self.assertEqual(result['status'], 'native')
                self.assertFalse(hasattr(layer, 'pair_weight'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
