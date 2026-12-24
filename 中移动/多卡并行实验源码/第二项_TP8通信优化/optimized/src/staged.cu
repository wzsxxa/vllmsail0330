// Single-host BF16 reduce-scatter + all-gather. Data and epoch share one IPC word.
#define REDUCE_STAGED
#include "direct.cu"
__device__ __forceinline__ u32 recv(State*me, const volatile word*src,u32 epoch){
    word v=*src;unsigned guard=0;
    while((v>>32)!=epoch){
        v=*src;
        if(++guard==1000000){
            atomicExch(&me->failed,2U);
            asm volatile("trap;");
            return 0;
        }
    }
    return u32(v);
}
template<int N,int NB>
__global__ void xian_scatter_gather(Peers peers,int rank,const u32* __restrict__ in,u32* __restrict__ out,int size){
    State*me=peers.a[rank];
    __shared__ u32 epoch;
    if(threadIdx.x==0){
        u32 next=me->epochs[blockIdx.x]+1;
        epoch=next;me->epochs[blockIdx.x]=next;
    }
    __syncthreads();
    const u32 t=epoch; const int slot=t&1;
    for(int i=blockIdx.x*NB+threadIdx.x;i<size;i+=K*NB){
        #pragma unroll
        for(int j=1;j<N;++j){
            const int p=(rank+j)&(N-1);
            volatile word*dst=&peers.a[p]->box[slot][rank][i];
            *dst=(word(t)<<32)|in[p*size+i];
        }
        float lo=0.f,hi=0.f;
        #pragma unroll
        for(int j=0;j<N;++j){
            u32 x=(j==rank)?in[rank*size+i]:recv(me,&me->box[slot][j][i],t);
            lo+=__uint_as_float(x<<16);hi+=__uint_as_float(x&0xffff0000U);
        }
        __nv_bfloat162 sum=__floats2bfloat162_rn(lo,hi);
        u32 y=*reinterpret_cast<u32*>(&sum);
        #pragma unroll
        for(int j=1;j<N;++j){
            const int p=(rank+j)&(N-1);
            volatile word*dst=&peers.a[p]->box[slot][rank][i+LIMIT/2];
            *dst=(word(t)<<32)|y;
        }
        out[rank*size+i]=y;
        #pragma unroll
        for(int j=1;j<N;++j){
            const int p=(rank+j)&(N-1);
            out[p*size+i]=recv(me,&me->box[slot][p][i+LIMIT/2],t);
        }
    }
}
#ifndef RS_THREADS
#define RS_THREADS 128
#endif
extern "C" int reduce(Host*h,const u32*x,u32*y,int n,cudaStream_t stream){
    if(n<2||n>LIMIT*2||n%(h->count*2)||((uintptr_t(x)|uintptr_t(y))&3))return -1;
    int len=n/(h->count*2);constexpr int NB=RS_THREADS;
    int blocks=(len+NB-1)/NB;if(blocks>K)blocks=K;
    #define STAGED(N) xian_scatter_gather<N,NB><<<blocks,NB,0,stream>>>(h->peers,h->rank,x,y,len)
    if(h->count==2){STAGED(2);}else if(h->count==4){STAGED(4);}else{STAGED(8);}
    return int(cudaPeekAtLastError());
}
