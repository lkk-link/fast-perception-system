// Additional N8 queries. Read only the committed evidence, never another output cell.
#include <cuda_runtime.h>
#include <stdint.h>
using I = int64_t;
struct Map {
    const I *blocks, *cand;
    const float *votes, *other, *weights, *sem;
    const bool *blocked;
    const I *live;
    int *hash, mask, count;
    __device__ unsigned start(I x, I y, I z) const {
        return (unsigned(x)*73856093u ^ unsigned(y)*19349663u ^ unsigned(z)*83492791u)&mask;
    }
    __device__ int slot(I x, I y, I z) const {
        const I bx=x>>3, by=y>>3, bz=z>>3;
        unsigned k=start(bx,by,bz);
        for (;;) {
            int s=hash[k];
            if (s<0) return -1;
            const I *p=blocks+s*3;
            if (p[0]==bx && p[1]==by && p[2]==bz)
                return (s<<9)+((int(x)&7)<<6)+((int(y)&7)<<3)+(int(z)&7);
            k=(k+1)&mask;
        }
    }
    __device__ int label(int s) const {
        if (s<0 || blocked[s] || weights[s]<=0) return -1;
        const float *r=sem+I(s)*20;
        int best=0;
        float val=r[0];
        #pragma unroll
        for(int c=1;c<20;++c) if (r[c]>val) {best=c;val=r[c];}
        return best;
    }
    __device__ I winner(int s,int cls) const {
        const float *v=votes+3*s;
        int j=v[1]>v[0]?1:0;
        if(v[2]>v[j]) j=2;
        if(v[j]<=other[s]) return 0;
        I id=cand[3*s+j];
        if(!id) return 0;
        int lo=0,hi=count;
        while(lo<hi) {
            int m=(lo+hi)/2;
            if(live[2*m]<id)lo=m+1;else hi=m;
        }
        if(lo==count || live[2*lo]!=id) return 0;
        return live[2*lo+1]==cls?id:-1;
    }
};
__global__ void index_blocks(Map m,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const I *p=m.blocks+3*i;
    unsigned k=m.start(p[0],p[1],p[2]);
    while(atomicCAS(m.hash+k,-1,i)!=-1) k=(k+1)&m.mask;
}
__global__ void supplement(Map m, int n, const I *keys, const uint8_t *occ, float *prob,
                           float *weight, bool *known, I *labels, I *ids) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || ids[i] || occ[i]==1) return;
    int cls=int(labels[i]);
    if(cls==0 || cls==1) return;
    I x=keys[3*i],y=keys[3*i+1],z=keys[3*i+2];
    int at=m.slot(x,y,z);
    if(at>=0 && m.blocked[at]) return;
    if(cls<0) {
        // N5 already handled the faces. Require agreement across at least
        // two directly measured diagonal cells (maximum distance 6.93 cm).
        int best=-1,num=0;
        float peak=0;
        #pragma unroll 1
        for(int r=0;r<27;++r) {
            int a=r/9-1,b=r/3%3-1,c=r%3-1;
            if(a*a+b*b+c*c<2)continue;
            int s=m.slot(x+a,y+b,z+c);
            int l=m.label(s);
            if(l<0)continue;
            if(cls>=0 && cls!=l) return;
            cls=l;
            ++num;
            if(m.weights[s]>peak) {best=s;peak=m.weights[s];}
        }
        if(num<2)return;
        labels[i]=cls;known[i]=true;weight[i]=peak;
        for(int j=0;j<20;j++)prob[I(i)*20+j]=m.sem[I(best)*20+j]/peak;
    }
    if(cls<2 || !m.count) return;
    // Track rays only along contiguous directly observed same-class surfaces.
    // At most one vote per direction. No iterated fill, no cross-owner ties.
    I candidate=0;
    int count=0;
    #pragma unroll 1
    for(int r=0;r<27;++r) {
        if(r==13)continue;
        int a=r/9-1,b=r/3%3-1,c=r%3-1;
        int sq=a*a+b*b+c*c;
        #pragma unroll 1
        for(int t=1;t*t*sq<=36;++t) {
            int s=m.slot(x+a*t,y+b*t,z+c*t);
            if(m.label(s)!=cls)break;
            I id=m.winner(s,cls);
            if(id<0)break;
            if(!id)continue;
            if(candidate && candidate!=id)return;
            candidate=id;
            ++count;
            break;
        }
    }
    if(count>=2)ids[i]=candidate;
}
extern "C" int surface_links(cudaStream_t stream, int nb,int mask,int n,int active,
                        const I *blocks,const I *cand,const float *votes,const float *other,
                        const float *weights,const float *sem,const bool *blocked,const I *live,
                        int *hash,const I *keys,const uint8_t *occ,float *prob,float *weight,
                        bool *known,I *labels,I *ids) {
    Map m={blocks,cand,votes,other,weights,sem,blocked,live,hash,mask,active};
    if(nb>0)index_blocks<<<(nb+127)/128,128,0,stream>>>(m,nb);
    auto err=cudaGetLastError();
    if(err!=cudaSuccess)return int(err);
    if(n>0)supplement<<<(n+127)/128,128,0,stream>>>(m,n,keys,occ,prob,weight,known,labels,ids);
    return int(cudaGetLastError());
}
