"""Worker-local BF16 single-vector projection candidates for ZW810E."""
import torch
from swizzle import candidate


def install(mode):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP

    choices = {(5120,6144):128, (14336,5120):128, (5120,17408):256}
    if "glu" not in mode:
        choices[(34816,5120)] = 64
    if "wide" in mode:
        choices[(16480,5120)] = 32
    if "head" in mode:
        choices[(248320,5120)] = 128
    tiles = {}
    if "tile" in mode:
        from tiles import launch
        tiles[(5120,17408)] = ("mv",8192,32,256,1)
        if "down" not in mode:
            tiles[(5120,6144)] = ("mv",2048,16,0,1)
        if "wide" in mode:
            choices[(16480,5120)] = 103
    if "order" in mode:
        from stride import stride
        choices.update({(14336,5120):64, (16480,5120):206, (248320,5120):160})
    if "mix" in mode:
        choices.update({(5120,6144):64, (14336,5120):64, (5120,17408):32,
                        (16480,5120):103, (248320,5120):160})
    if "dual" in mode:
        from tiles import launch
    original_embedding = UnquantizedEmbeddingMethod.apply
    original = UnquantizedLinearMethod.apply
    old_mlp = Qwen2MoeMLP.forward

    @torch.library.custom_op("decode_lab::striped_mv", mutates_args=())
    def project(x:torch.Tensor,w:torch.Tensor) -> torch.Tensor:
        n,k = w.shape
        if x.shape != (1,k) or not x.is_contiguous() or not w.is_contiguous():
            return torch.nn.functional.linear(x,w)
        y = x.new_empty((1,n))
        if "order" in mode and (n,k) == (5120,17408):
            stride(x,w,y,("mv",8192,32,133))
        elif (n,k) in tiles:
            launch(x,w,y,tiles[(n,k)])
        else:
            candidate(x,w,y,("mv",1024,8,choices[(n,k)]))
        return y

    @project.register_fake
    def fake_project(x,w):
        return x.new_empty((*x.shape[:-1],w.shape[0]))

    @torch.library.custom_op("decode_lab::swiglu", mutates_args=())
    def fused(x:torch.Tensor,w:torch.Tensor) -> torch.Tensor:
        if x.shape != (1,5120) or not x.is_contiguous() or not w.is_contiguous():
            gate,up = torch.nn.functional.linear(x,w).chunk(2,dim=-1)
            return (torch.nn.functional.silu(gate.float()) * up.float()).to(x.dtype)
        y = x.new_empty((1,17408))
        if "dual" in mode:
            launch(x,w,y,("swiglu",2048,16,32,1))
        else:
            candidate(x,w,y,("swiglu",1024,8,32 if "mix" in mode else 64))
        return y

    @fused.register_fake
    def fake_fused(x,w):
        return x.new_empty((*x.shape[:-1],17408))

    def apply(self,layer,x,bias=None):
        if (bias is None and layer.weight.dtype == x.dtype == torch.bfloat16
                and tuple(layer.weight.shape) in choices):
            return project(x,layer.weight)
        return original(self,layer,x,bias)

    def embedding(self,layer,x,bias=None):
        if (bias is None and layer.weight.dtype == x.dtype == torch.bfloat16
                and tuple(layer.weight.shape) == (248320,5120)):
            return project(x,layer.weight)
        return original_embedding(self,layer,x,bias)

    def mlp(self,x):
        layer = self.gate_up_proj
        if (layer.bias is not None or self.expert_gate is not None
                or layer.weight.shape != (34816,5120)
                or layer.weight.dtype != torch.bfloat16 or x.dtype != torch.bfloat16):
            return old_mlp(self,x)
        out, _ = self.down_proj(fused(x,layer.weight))
        return out

    if "mv" in mode:
        UnquantizedLinearMethod.apply = apply
    if "head" in mode:
        UnquantizedEmbeddingMethod.apply = embedding
    if "glu" in mode:
        Qwen2MoeMLP.forward = mlp
