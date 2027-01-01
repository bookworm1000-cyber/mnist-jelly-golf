"""Reproduce the last optimization stage of Colab trial 27054 from its training checkpoint."""
import argparse
import gzip
import hashlib
import math
from pathlib import Path
import time
from urllib.request import urlopen

import jelly
import numpy as np

PAGE = "".join(jelly.code_page)
SPEC = [7, 38, 10, "plus"]
# Indices in the 249-entry codebook, before the final 32 optimization steps.
INITIAL = [188, 122, 43, 93, 152, 53, 205, 79, 150, 105, 177, 146, 175, 129, 227, 81, 238, 128, 45, 135, 5, 167, 123, 19, 106, 40, 150, 187, 80, 47, 243, 177, 72, 1, 241, 62, 64, 153, 195, 89, 222, 168, 224, 196, 26, 80, 195, 122, 75, 185, 169, 162, 148, 232, 169, 221, 141, 9, 112, 153, 75, 242, 67, 197, 173, 122, 52, 157, 137, 52, 10, 1, 4, 234, 50, 195, 0, 229, 153, 241, 149, 156, 173, 152, 64, 236, 4]

def parts(spec):
    if spec != SPEC:
        raise ValueError("Only the released architecture is supported")
    prefix = '14ŒRḋḋ⁸×ʋ:FS$:38⁸ṙ"ṖZ+Ɲ$7¡‘½µḊ_,IŒċP€µ⁹×þ6÷⁵ÆSḋþµ⁺Zµ“'
    return prefix, '‘*þ⁵ÆSḋFM’', 0, 87


def vocab(spec):
    values = np.delete(np.arange(250), 127)
    return values, np.array([[math.sin(int(b)**c) for c in range(1, 11)] for b in values])


def encode(spec, s):
    prefix, suffix, _, d = parts(spec)
    if len(s) != d:
        raise ValueError("Expected 87 codes")
    data = vocab(spec)[0][np.asarray(s)].astype("u1").tobytes()
    return bytes(map(PAGE.index, prefix)) + data + bytes(map(PAGE.index, suffix))


def unpack(spec, blob):
    prefix, suffix, _, d = parts(spec)
    data = blob[len(prefix):-len(suffix)]
    s = np.searchsorted(vocab(spec)[0], list(data))
    if len(s) != d or encode(spec, s) != blob:
        raise ValueError("Unexpected model encoding")
    return s


QSRC = r"""
// One independent temperature path per block. No test or validation data.
__device__ unsigned mixq(unsigned &s){s^=s<<13;s^=s>>17;s^=s<<5;return s;}
__device__ float unifq(unsigned &s){return ((mixq(s)>>8)+0.5f)*5.9604644775390625e-8f;}
__device__ void minq(float &a,int &b){
    #pragma unroll
    for(int h=16;h;h/=2){
        float x=__shfl_down_sync(0xffffffff,a,h);
        int i=__shfl_down_sync(0xffffffff,b,h);
        if(x<a){a=x;b=i;}
    }
}
extern "C" __global__ void conditional(const float *H,const float *G,const float *C,const float *self,
        const int *prior,int *out,int d,int m,unsigned key,int cycles,float tau){
    int t=threadIdx.x,p=blockIdx.x,n=10*d;
    unsigned s=(key^((p*256+t+1)*2891336453u))|1u;
    __shared__ int q[96],order[96],win,ridx[8];
    __shared__ float g[960],tab[10][256],val[8],delta[10],base[10];
    if(t<d)q[t]=prior[t];
    for(int a=t;a<n;a+=256)g[a]=G[a];
    #pragma unroll
    for(int j=0;j<10;j++)tab[j][t]=t<m?C[t*10+j]:0.f;
    __syncthreads();
    float temp=tau*expf(-3.6f+5.8f*((p%32)+.5f)/32.f);
    for(int cyc=0;cyc<cycles;cyc++){
        if(t==0){
            for(int a=0;a<d;a++){
                int j=mixq(s)%(a+1);
                if(j<a)order[a]=order[j];
                order[j]=a;
            }
        }
        __syncthreads();
        for(int h=0;h<d;h++){
            int i=order[h],old=q[i];
            if(t<10){
                float v=g[i*10+t];
                #pragma unroll
                for(int j=0;j<10;j++)v-=H[(10*i+j)*n+10*i+t]*tab[j][old];
                base[t]=v;
            }
            __syncthreads();
            float score=t<m?self[i*m+t]:1.e27f;
            #pragma unroll
            for(int k=0;k<10;k++)score+=base[k]*tab[k][t];
            if(cyc<cycles-2)score+=temp*logf(-logf(fminf(unifq(s),.99999994f)));
            int k=t;
            minq(score,k);
            if(t%32==0){val[t/32]=score;ridx[t/32]=k;}
            __syncthreads();
            if(t<32){
                float x=t<8?val[t]:1.e28f;
                int b=t<8?ridx[t]:0;
                minq(x,b);
                if(!t){
                    win=b;q[i]=win;
                    #pragma unroll
                    for(int j=0;j<10;j++)delta[j]=tab[j][win]-tab[j][old];
                }
            }
            __syncthreads();
            if(win!=old){
                #pragma unroll
                for(int r=0;r<4;r++){
                    int a=t+256*r;
                    if(a<n){
                        float x=g[a];
                        #pragma unroll
                        for(int j=0;j<10;j++)x+=H[(i*10+j)*n+a]*delta[j];
                        g[a]=x;
                    }
                }
            }
            __syncthreads();
        }
        temp*=expf(-5.f/(cycles-2));
    }
    if(t<d)out[p*d+t]=q[t];
}
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_training(folder,fetch=False):
    hashes={'train-images-idx3-ubyte.gz':'440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
            'train-labels-idx1-ubyte.gz':'3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c'}
    out=[]
    for name,digest in hashes.items():
        path=Path(folder)/name
        if not path.exists() and fetch:
            with urlopen('https://storage.googleapis.com/cvdf-datasets/mnist/'+name,timeout=80) as resp:buf=resp.read()
            assert sha(buf)==digest
            path.write_bytes(buf)
        buf=path.read_bytes()
        assert sha(buf)==digest
        out.append(np.frombuffer(gzip.decompress(buf),'u1',offset=16 if 'images' in name else 8))
    return out[0].reshape(60000,28,28),out[1].astype('i')


def resize(x,size):
    n=len(x)
    t=np.clip((np.arange(size)+.5)*28/size-.5,0,27)
    i=t.astype(int);j=np.minimum(i+1,27);a=(t-i).astype('f')
    m=x[:,:,i]*(1-a)+x[:,:,j]*a
    z=m[:,i,:]*(1-a[:,None])+m[:,j,:]*a[:,None]
    z=np.rint(z).astype('u1')
    h=abs(28-size)//2
    if size>28:return z[:,h:h+28,h:h+28]
    return np.pad(z,((0,0),(h,h),(h,h)))


def features(x,spec,xp=np):
    b,sk,de,_=spec
    n=len(x);r=xp.arange(-14,14,dtype=xp.float64)
    a=xp.asarray(x,dtype=xp.float64)
    moment=(a*(r[:,None]*r)).sum((1,2))
    shift=xp.floor(moment[:,None]*r/(sk*a.sum((1,2))[:,None])).astype(xp.int32)
    a=xp.take_along_axis(a,(xp.arange(28,dtype=xp.int32)+shift[:,:,None])%28,axis=2)
    for _ in range(b):
        a=a.transpose(0,2,1)
        a=a[:,1:]+a[:,:-1]
    mode=spec[3]
    if mode.startswith('power'):a=a**float('.'+mode[5:])
    else:a=xp.sqrt(a+{'plus':1,'plus2':2}.get(mode,0))
    u=a.copy();u[:,:-1]=a[:,1:]-a[:,:-1]
    v=xp.zeros_like(a);v[:,:,:-1]=a[:,:,1:]-a[:,:,:-1]
    cross=u*v;cross[:,:,-1]=u[:,:,-1]
    M=xp.stack([u*u,cross,v*v],axis=1)
    def wave(n):return xp.asarray(np.sin(np.outer(np.arange(1,7),np.arange(1,n+1))/de))
    p=wave(a.shape[1])@M@wave(a.shape[2]).T
    return p.transpose(0,2,1,3).reshape(n,108)


def interpolate_images(x,h,w):
    n=len(x)
    size0=x.shape[2]
    def sample(a,size,src):
        t=np.clip((np.arange(size)+.5)*src/size-.5,0,src-1)
        i=t.astype(int);j=np.minimum(i+1,src-1);f=(t-i).astype('f')
        return a[:,:,i]*(1-f)+a[:,:,j]*f
    r=sample(x,w,size0)
    return sample(r.transpose(0,2,1),h,x.shape[1]).transpose(0,2,1)


def simulate(x,level=10,size=20):
    out=np.empty_like(x)
    border=(28-size)//2
    for i in range(0,len(x),500):
        t=interpolate_images(x[i:i+500,3:25,3:25],level,level)
        t=interpolate_images(t,size,size)
        out[i:i+500]=np.pad(np.rint(t).astype('u1'),((0,0),(border,border),(border,border)))
    return out


def variations(x):
    n=len(x)
    for j,size in enumerate([24,32,26,30]):
        for i in range(j*n//6,(j+1)*n//6,400):
            e=min(i+400,(j+1)*n//6)
            x[i:e]=resize(x[i:e],size)
    x[4*n//6:5*n//6]=simulate(x[4*n//6:5*n//6],11,22)
    x[5*n//6:]=simulate(x[5*n//6:],9,22)
    return x


def pack_features(raw,spec):
    d=parts(spec)[3]
    A=cp.vstack([features(raw[i:i+1536],spec,cp)[:,:d].astype(cp.float32) for i in range(0,len(raw),1536)])
    return cp.ascontiguousarray(A/cp.linalg.norm(A,axis=1,keepdims=True).clip(1e-9))


def assess(A,y,C,s,G):
    N,d=A.shape
    W=C[s].reshape(len(s),G,d,10//G).transpose(0,2,3,1).reshape(-1,d,10)
    val=[];metric=[]
    for i in range(0,len(s),48):
        z=(A@W[i:i+48].transpose(1,0,2).reshape(d,-1)).reshape(N,-1,10)
        hit=(z.argmax(2)==y[:,None]).sum(0)
        z-=z.max(2,keepdims=True)
        prob=cp.exp(z*13)
        p=prob[cp.arange(N),:,y]/prob.sum(2)
        val.append(hit);metric.append((p/(1+p)+.002*cp.log(p.clip(1.e-12))).mean(0))
    return cp.concatenate(val),cp.concatenate(metric)


def curv(A,y,W,scale,a,reg):
    d=len(W); rng=cp.arange(len(y))
    L=A@W
    Z=cp.exp((L-L.max(1,keepdims=True))*scale)
    P=Z/Z.sum(1,keepdims=True)
    py=P[rng,y]
    wt=(2*py/(1+py))**a+.009
    g=(A.T@((P-cp.eye(10,dtype='f')[y])*wt[:,None]))*scale
    rank=(1.-(P*P).sum(1))*wt
    chosen=cp.argpartition(-rank,8200)[:8200]
    P=P[chosen]
    F=A[chosen]
    wt=wt[chosen]*(scale*scale)
    tmp=P[:,:,None]*(cp.eye(10,dtype='f')-P[:,None,:])*wt[:,None,None]
    # Sum the full 10x10 class Hessian times the outer product of the features.
    out=cp.empty((100,d*d),'f')
    tmp=tmp.reshape(-1,100)
    out.fill(0.)
    for i in range(0,len(F),2048):
        f=F[i:i+2048]
        out+=tmp[i:i+2048].T@(f[:,:,None]*f[:,None,:]).reshape(-1,d*d)
    H=out.reshape(10,10,d,d).transpose(2,0,3,1).copy()
    v=H.reshape(10*d,-1)
    ix=cp.arange(10*d)
    v[ix,ix]+=reg*cp.trace(v)/(10*d)
    return H,cp.ascontiguousarray(g),py


def moves(A,y,C,s,scale,a,key,steps=17,pop=512,reg=.01):
    d=len(s)
    H,g,py=curv(A,y,C[s],scale,a,reg)
    diag=H[cp.arange(d),:,cp.arange(d),:]
    tab=cp.ascontiguousarray(.5*((C@diag)*C).sum(2))
    delta=C[None]-C[s][:,None]
    estimate=(delta*(g[:,None]+.5*(delta@diag))).sum(2)
    # Sample temperatures from the distribution of cheap individual changes.
    estimate[cp.arange(d),s]=1.e20
    temp=max(.003,float(cp.median(cp.abs(estimate.min(1))))*.9)
    trials=cp.empty((pop,d),'i')
    qkernel((pop,),(256,),(H,g,C,tab,s,trials,np.int32(d),np.int32(len(C)),np.uint32(key),np.int32(steps),np.float32(temp)))
    top=cp.argpartition(estimate.ravel(),64)[:64]
    singles=cp.tile(s,(64,1))
    singles[cp.arange(64),top//len(C)]=top%len(C)
    return cp.concatenate((s[None],trials,singles)),py


def trefine(spec,start,seed,extra=12400,niter=36,pop=512):
    t=time.time()
    rng=np.random.default_rng(seed)
    d=parts(spec)[-1]
    assert 60<=d<96
    _,C=vocab(spec)
    C=C-C.mean(1,keepdims=True)
    C=cp.asarray((C*.65/C.std()).astype('f'))
    full=pack_features(X0,spec)
    order=rng.permutation(50000)[:extra]
    x=X0[order].copy()
    # Domain shift generated exclusively from the training split.
    x=variations(x)
    A=cp.concatenate([full[:50000],pack_features(x,spec)])
    y=cp.concatenate([Y[:50000],Y[cp.asarray(order)]])
    s=cp.asarray(start[:d],dtype='i').copy()
    best=s.copy()
    init,objective=assess(A,y,C,s[None],1)
    score=float(objective[0])
    changes=0
    for it in range(niter):
        scale,a=[(9,.3),(14,.7),(21,1.2),(11,.55),(17,1.1),(8,.2),(20,1.35),(13,.8)][it%8]
        v,py=moves(A,y,C,s,scale,a,seed*100+it,steps=14+it%5,pop=pop,reg=.006*(1+it%5))
        # Many paths reach the same minimum. Exact row deduplication.
        ids=np.unique(cp.asnumpy(v),axis=0,return_index=True)[1]
        v=v[cp.asarray(ids)]
        keep=cp.argpartition(py,13000)[:13000]
        _,merit=assess(A[keep],y[keep],C,v,1)
        top=cp.argsort(-merit)[:16]
        _,final=assess(A,y,C,v[top],1)
        j=int(final.argmax())
        if float(final[j])>score+1.e-7:
            score=float(final[j])
            best=v[top[j]].copy()
            changes+=1
            s=best
        elif it%3:s=best
        else:s=v[top[rng.integers(min(len(top),8))]].copy()
        if it==1 or it==niter-1:print('sweeps',it+1,'elapsed',round(time.time()-t,2),'updates',changes,flush=True)
    ht,_=assess(A[:50000],y[:50000],C,best[None],1)
    ha,_=assess(A[50000:],y[50000:],C,best[None],1)
    hv,_=assess(full[50000:],Y[50000:],C,best[None],1)
    result=cp.asnumpy(best)
    buf=encode(spec,result)
    assert len(buf)<=150 and np.array_equal(unpack(spec,buf),result)
    return dict(spec=spec,seed=seed,nbytes=len(buf),val=int(hv[0]),hits=int(ht[0]),aug=int(ha[0]),extra=extra,
                changed=int((result!=np.asarray(start[:d])).sum()),sha=sha(buf),hex=buf.hex(),paths=niter*pop,seconds=round(time.time()-t,2))


def main():
    global cp, qkernel, X0, Y
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."), help="folder for MNIST train files")
    parser.add_argument("--check", action="store_true", help="CPU check of the published training counts only")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    X0, y = load_training(args.data, True)
    if args.check:
        raw = Path(__file__).with_name("robust.jelly").read_bytes()
        final = unpack(SPEC, raw)
        w = vocab(SPEC)[1][final]
        assert int((final != INITIAL).sum()) == 36
        hits = []
        for lo, hi in [(0, 50000), (50000, 60000)]:
            n = 0
            for start in range(lo, hi, 200):
                x = X0[start:start+200]
                guess = (features(x, SPEC)[:, :87] @ w).argmax(1)
                n += int((guess == y[start:start+len(x)]).sum())
            hits.append(n)
            print("training file", lo, hi, n, flush=True)
        assert hits == [48700, 9769]
        return
    import cupy as cp
    qkernel = cp.RawKernel(QSRC, "conditional", options=("--std=c++14",))
    qkernel.compile()
    Y = cp.asarray(y)
    result = trefine(SPEC, INITIAL, 27054, extra=18000, niter=32, pop=512)
    print(result)
    with Path("retrained.jelly").open("xb") as f:
        f.write(bytes.fromhex(result["hex"]))


if __name__ == "__main__":
    main()
