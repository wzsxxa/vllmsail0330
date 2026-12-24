// Single-node short BF16 sum. Each aligned data word carries its own epoch.
// Only use on the same ordered stream on every TP rank, on validated peer mappings.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
using u32=unsigned;using word=unsigned long long;
#ifndef GRID_CAP
#define GRID_CAP 32
#endif
constexpr int NT=256, K=GRID_CAP, LIMIT=512*1024, MAX_RANKS=8;
constexpr int PAD=256;
struct State {
    alignas(128) u32 epochs[K];
    alignas(128) u32 failed;
    alignas(128) word box[2][MAX_RANKS][LIMIT];
};
struct Peers { State* a[MAX_RANKS]; };
struct Host {int rank,count;Peers peers;};
static_assert(sizeof(cudaIpcMemHandle_t)==64);
extern "C" int allocate(Host**out,int rank,int n,void*handle){
    if(n!=2 && n!=4 && n!=8)return -1;
    if(rank<0||rank>=n)return -1;
    Host*h=new Host{}; *out=h; h->rank=rank;h->count=n;
    State*& x=h->peers.a[rank];cudaError_t e=cudaMalloc((void**)&x,sizeof(State));
    if(e!=cudaSuccess)return int(e);
    e=cudaMemset(x,0,sizeof(State));if(e!=cudaSuccess)return int(e);
    e=cudaDeviceSynchronize();if(e!=cudaSuccess)return int(e);
    return int(cudaIpcGetMemHandle((cudaIpcMemHandle_t*)handle,x));
}
extern "C" int linkpeer(Host*h,int i,void*handle){
    if(i==h->rank||i<0||i>=h->count)return -1;
    return int(cudaIpcOpenMemHandle((void**)&h->peers.a[i],*(cudaIpcMemHandle_t*)handle,cudaIpcMemLazyEnablePeerAccess));
}
extern "C" int query(Host*h,u32*status){
    return int(cudaMemcpy(status,&h->peers.a[h->rank]->failed,sizeof(u32),cudaMemcpyDeviceToHost));
}
extern "C" int clean(Host*h,int phase){
    if(!phase){for(int j=0;j<h->count;j++)if(j!=h->rank&&h->peers.a[j])cudaIpcCloseMemHandle(h->peers.a[j]);}
    else{int e=int(cudaFree(h->peers.a[h->rank]));delete h;return e;}
    return 0;
}
template<int N, int U>
__global__ void xian_peer_reduce(Peers peers,int rank,const u32 *__restrict__ input,u32 *__restrict__ out,int len){
    State*me=peers.a[rank];
    __shared__ u32 epoch;
    if(threadIdx.x==0){u32 next=me->epochs[blockIdx.x]+1;epoch=next;me->epochs[blockIdx.x]=next;}
    __syncthreads();
    u32 t=epoch; int slot=t&1;
    for(int k=blockIdx.x*NT+threadIdx.x; k<len;k+=NT*K*U){
        u32 data[U];
        #pragma unroll
        for(int j=0;j<U;j++){
            int i=k+NT*K*j;
            if(i<len){
                data[j]=input[i];
                word v=(word(t)<<32)|word(data[j]);
                #pragma unroll
                for(int r=1;r<N;r++){
                    int p=(rank+r)&(N-1);
                    volatile word* w=&peers.a[p]->box[slot][rank][i];
                    *w=v;
                }
            }
        }
        #pragma unroll
        for(int j=0;j<U;j++){
            int i=k+NT*K*j;
            if(i<len){
                float lo=0.f,hi=0.f;
                #pragma unroll
                for(int r=0;r<N;r++){
                    u32 x=data[j];
                    if(r!=rank){
                        const volatile word*w=&me->box[slot][r][i];
                        word value=*w;
                        u32 guard=0;
                        while(u32(value>>32)!=t){
                            value=*w;
                            if(++guard==1000000){
                                atomicExch(&me->failed,1U);
                                asm volatile("trap;");
                                return;
                            }
                        }
                        x=u32(value);
                    }
                    lo+=__uint_as_float(x<<16);hi+=__uint_as_float(x&0xffff0000U);
                }
                __nv_bfloat162 reduced=__floats2bfloat162_rn(lo,hi);
                out[i]=*reinterpret_cast<u32*>(&reduced);
            }
        }
    }
}
#ifndef REDUCE_STAGED
extern "C" int reduce(Host*h,const u32*x,u32*y,int n,cudaStream_t stream){
    if(n<2||n>LIMIT*2||n%2||((uintptr_t(x)|uintptr_t(y))&3))return -1;
    int len=n/2;int blocks=(len+NT-1)/NT;if(blocks>K)blocks=K;
    #define DISPATCH(N) xian_peer_reduce<N,2><<<blocks,NT,0,stream>>>(h->peers,h->rank,x,y,len)
    if(h->count==2){DISPATCH(2);}else if(h->count==4){DISPATCH(4);}else {DISPATCH(8);}
    return int(cudaPeekAtLastError());
}
#endif
