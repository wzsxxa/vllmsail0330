"""Inject a TP1 BF16 one-token GDN path before the model binds forward_cuda."""
import inspect
import os
from textwrap import dedent

import torch
from cache_worker import install
from conv import conv_clear
from ops_worker import OpsWorker
from replay_worker import Diagnostics
from window_worker import WindowWorker


def rewrite_once(code, old, new):
    if code.count(old) != 1:
        raise RuntimeError(f"Unsupported vLLM GDN source: missing or repeated {old!r}")
    return code.replace(old, new)


def fuse_gdn(gdn, packed, keep_view=False, wide=False, tune_offsets=None):
    if tune_offsets is not None:
        from pla.decode.private import (
            fused_sigmoid_gating_delta_rule_forward_k_last_packed_tunable as tuned,
        )
    cls = gdn.QwenGatedDeltaNetAttention
    original = cls.forward_cuda
    src = dedent(inspect.getsource(original))
    if packed:
        src = rewrite_once(src, """    mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)""", """    packed = torch.nn.functional.linear(hidden_states, self.packed_weight)
    mixed_qkvz, ba = packed.split([16384, 96], dim=-1)
    mixed_qkvz = mixed_qkvz.contiguous()""")
        if wide:
            src = rewrite_once(src, "torch.nn.functional.linear(hidden_states, self.packed_weight)",
                               "torch.ops.decode_lab.striped_mv(hidden_states, self.packed_weight)")
        if keep_view:
            src = rewrite_once(src, "    mixed_qkvz = mixed_qkvz.contiguous()", "")
    # The non-spec core below owns initialization for *every* path.
    src = rewrite_once(src, "\n    core_attn_out = torch.zeros(", "\n    core_attn_out = torch.empty(")
    src = rewrite_once(src, "b.contiguous(),\n        a.contiguous(),", "b,\n        a,")
    scope = dict(original.__globals__)
    exec(src, scope)
    old_core = cls._forward_core

    def core(self, mixed_qkv, b, a, core_attn_out):
        meta = gdn.get_forward_context().attn_metadata
        md = meta.get(self.prefix) if isinstance(meta, dict) else None
        if not (isinstance(md, gdn.GDNAttentionMetadata)
                and self.enable_packed_recurrent_decode and md.spec_sequence_masks is None
                and md.num_prefills == 0 and md.num_decodes == md.num_actual_tokens == 1
                and mixed_qkv.shape == (1,10240) and core_attn_out.shape == (1,48,128)):
            core_attn_out.zero_()
            if keep_view:
                mixed_qkv = mixed_qkv.contiguous()
            return old_core(self, mixed_qkv, b.contiguous(), a.contiguous(), core_attn_out)
        conv_state, state = self.kv_cache
        if not gdn.is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1,-2)
        w = self.conv1d.weight.view(10240,4)
        assert self.activation in ("silu","swish") and self.conv1d.bias is None
        idx = md.non_spec_state_indices_tensor[:1]
        conv_clear(mixed_qkv, conv_state, w, idx, core_attn_out)
        if tune_offsets is not None and state.dtype == torch.float32 and idx.dtype == torch.int32:
            tuned(mixed_qkv,a,b,self.A_log,self.dt_bias,1.,20.,self.head_k_dim**-0.5,
                  state,idx,core_attn_out.unsqueeze(1),True,tune_offsets,False,32,4,4,1,False)
            return
        gdn.fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv, a=a, b=b, A_log=self.A_log, dt_bias=self.dt_bias,
            scale=self.head_k_dim**-0.5, initial_state=state, out=core_attn_out.unsqueeze(1),
            ssm_state_indices=idx, use_qk_l2norm_in_kernel=True)

    cls.forward_cuda = scope["forward_cuda"]
    cls._forward_core = core


class LabWorker(Diagnostics, OpsWorker):
    def init_device(self):
        result = WindowWorker.init_device(self)
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
        test = os.environ["EXPERIMENT"]
        self.gdn_type = gdn.QwenGatedDeltaNetAttention
        self.mode = "pack" if "pack" in test else "plain"
        if "mv" in test or "glu" in test:
            from projections import install as install_projections
            install_projections(test)
        if any(name in test for name in ("norm","paired","regate","post")):
            from norm import install as install_norm
            if any(name in test for name in ("paired","regate","post")):
                install_norm("paired" in test or "post" in test, "regate" in test, match=True,
                             gate_rows=2 if "two" in test else 4, post="post" in test)
            else:
                install_norm(carry="carry" in test)
        if test.startswith("lean"):
            self.decode_torch = install(self.device)
            fuse_gdn(gdn, self.mode == "pack", "view" in test, "wide" in test,
                     self.decode_torch.offsets if "pla" in test else None)
        elif test not in ("norm",):
            raise ValueError(test)
        return result

    @torch.inference_mode()
    def load_model(self, **kwargs):
        result = super().load_model(**kwargs)
        if "post" in os.environ["EXPERIMENT"]:
            layers = [m for name,m in self.get_model().named_modules()
                      if name.endswith(".post_attention_layernorm")]
            assert len(layers) == 64, len(layers)
            for m in layers:
                m._decode_lab_post = True
        return result
