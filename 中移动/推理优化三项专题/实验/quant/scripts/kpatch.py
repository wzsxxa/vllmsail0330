"""Seeded input sign flip, matching inverse for cached history. Works with AoS TQ only."""
import torch,os
def install():
    from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionImpl as TQ
    ensure=TQ._ensure_on_device
    seed=int(os.environ['RHT'])
    def patched(self,layer,device):
        ensure(self,layer,device)
        if not hasattr(layer,'zq_signed'):
            assert self.tq_config.key_quant_bits==4 and not self._soa_store
            d=self.head_size
            assert d&(d-1)==0
            sign=torch.randint(0,2,(d,),generator=torch.Generator(device='cpu').manual_seed(seed),device='cpu').float()*2-1
            # vLLM uses row vectors. query/key multiply PiT, inverse multiplies Pi.
            t=(layer._tq_PiT*sign.to(device)[:,None]).contiguous()
            layer._tq_PiT=t
            layer._tq_Pi=t.T.contiguous()
            layer._tq_Pi_half=layer._tq_Pi.half()
            layer.zq_signed=seed
    TQ._ensure_on_device=patched
def route():
    """Select the packed backend for packed layers only. Preserve ordinary validation and caching."""
    import vllm.v1.attention.selector as selector
    from vllm.v1.attention.backends.registry import AttentionBackendEnum as B
    original=selector._cached_get_attn_backend
    def by_layer(backend,attn_selector_config,*args,**kwargs):
        dtype=attn_selector_config.kv_cache_dtype
        if dtype=='turboquant_4bit_nc':
            backend=B.TURBOQUANT
        return original(backend,attn_selector_config,*args,**kwargs)
    selector._cached_get_attn_backend=by_layer
    if os.getenv("PROTECT")=="padded":
        # AoS store and decode both consume the actual physical block stride.
        # Keep each padded manager page intact instead of splitting it.
        from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionBackend as TQB
        allowed=TQB.get_supported_kernel_block_sizes
        TQB.get_supported_kernel_block_sizes=staticmethod(lambda kv_cache_spec=None: [*allowed(kv_cache_spec),8192])

def paired():
    """Enable only for the 256-d, 4 x 4, by-head AoS cache covered by replay tests."""
    from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionImpl as TQ
    from fastkv import fast
    def custom(self,query,kv_cache,attn_metadata,Pi,centroids,PiT=None,layer=None):
        assert self.tq_config.norm_correction and self.scale==1./16 and not self._soa_store
        assert self.tq_config.key_packed_size==130 and self.tq_config.effective_value_quant_bits==4
        assert query.shape[1:]==(24,256)
        b=query.shape[0]
        if not hasattr(layer,'zq_sign'):
            layer.zq_sign=(PiT[:,0].float()*16).contiguous()
            print("ZQ paired decoder",query.shape,kv_cache.shape,kv_cache.dtype,flush=True)
        return fast(query,kv_cache.view(torch.uint8),attn_metadata.block_table,attn_metadata.seq_lens,
                    layer.zq_sign,centroids,64 if b==1 else 32 if b<=4 else 16,4,1,32)
    TQ._decode_attention=custom
    if os.getenv('FASTKV')=='both':
        from writekv import write
        def custom_store(self,key,value,kv_cache,slot_mapping,layer):
            assert not self._soa_store and self.tq_config.key_packed_size==130
            if not hasattr(layer,'zq_sign'):
                layer.zq_sign=(layer._tq_PiT[:,0].float()*16).contiguous()
            write(key,value,kv_cache,slot_mapping,layer.zq_sign,layer._tq_midpoints)
        TQ._store_kv=custom_store
