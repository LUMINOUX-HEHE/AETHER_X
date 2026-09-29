import random, time, itertools, numpy as np
from cortex import CortexNeuron
from neuron2045 import Neuron2045

def bits(n,r): return [1.0 if r.random()<0.5 else -1.0 for _ in range(n)]
def xor3(x): return 1 if ((x[0]>0)^(x[1]>0)^(x[2]>0)) else 0
hid=(1,4,6)
def par8(x):
    p=1.0
    for i in hid: p*=x[i]
    return 1 if p>0 else 0

# ---- single dense neuron (perceptron) ----
class Dense:
    def __init__(s,n,lr=0.1):
        s.n=n; s.lr=lr; s.w=[random.uniform(-.5,.5) for _ in range(n)]; s.b=0.0; s.ops=0; s.ticks=0
    def z(s,x): return s.b+sum(w*xi for w,xi in zip(s.w,x))
    def step(s,x): s.ticks+=1; s.ops+=s.n; return 1 if s.z(x)>=0 else 0
    def learn(s,x,y):
        o=1.0 if s.z(x)>=0 else -1.0; d=(1.0 if y else -1.0)-o
        s.b+=s.lr*d
        for i,xi in enumerate(x): s.w[i]+=s.lr*d*xi

# ---- small MLP, backprop (numpy) ----
class MLP:
    def __init__(s,n,h=16,seed=0):
        rng=np.random.RandomState(seed)
        s.W1=rng.randn(n,h)*0.5; s.b1=np.zeros(h)
        s.W2=rng.randn(h,1)*0.5; s.b2=np.zeros(1); s.ops=0
    def fwd(s,X):
        s.z1=X@s.W1+s.b1; s.a1=np.tanh(s.z1); s.z2=s.a1@s.W2+s.b2
        return 1/(1+np.exp(-s.z2))
    def learn(s,X,Y,lr=0.5):
        p=s.fwd(X); d2=(p-Y)/len(X)
        s.W2-=lr*(s.a1.T@d2); s.b2-=lr*d2.sum(0)
        d1=(d2@s.W2.T)*(1-s.a1**2)
        s.W1-=lr*(X.T@d1); s.b1-=lr*d1.sum(0)
    def predict(s,x): return 1 if s.fwd(np.array([x]))[0,0]>=0.5 else 0
    def params(s): return s.W1.size+s.b1.size+s.W2.size+s.b2.size

def acc(predict,fn,n,N=2000,rng=None):
    rng=rng or random.Random(999); ok=0
    for _ in range(N):
        x=bits(n,rng); ok+=(predict(x)==fn(x))
    return ok/N

def timed(fn):
    t=time.time(); r=fn(); return r, time.time()-t

# ===== XOR3 =====
print("=== XOR3 (single dense neuron CANNOT; MLP needs a hidden layer) ===")
r=random.Random(0)
Xtr=[bits(3,r) for _ in range(2000)]; ytr=[xor3(x) for x in Xtr]

d=Dense(3)
t=time.time()
for _ in range(30):
    for x,y in zip(Xtr,ytr): d.step(x); d.learn(x,y)
dense_t=time.time()-t
print(f"  dense neuron : acc={acc(d.step, xor3,3,500):.3f}  params=4  train={dense_t:.2f}s")

m=MLP(3,16,0)
Xa=np.array(Xtr); Ya=np.array([[float(y)] for y in ytr])
t=time.time()
for _ in range(200): m.learn(Xa,Ya,lr=0.5)
mlp_t=time.time()-t
print(f"  MLP(16)      : acc={acc(m.predict, xor3,3,500):.3f}  params={m.params()}  train={mlp_t:.2f}s")

c=CortexNeuron(3); t=time.time()
for x,y in zip(Xtr,ytr): c.step(x); c.learn(y)
c_t=time.time()-t
print(f"  CortexNeuron : acc={acc(c.predict, xor3,3,500):.3f}  params={len(c.experts)}  train={c_t:.2f}s")

n1=Neuron2045(n_in=3,max_synapses=8,max_delay=0,threshold=0.4,lr=0.05,weight_decay=0.0)
t=time.time()
for x,y in zip(Xtr,ytr): n1.step(x); n1.learn(float(y))
n1_t=time.time()-t
print(f"  neuron2045   : acc={acc(lambda x:1 if n1.predict(x) else 0, xor3,3,500):.3f}  train={n1_t:.2f}s")

# ===== PAR8 =====
print("\n=== PARITY n=8 k=3 (single dense neuron at chance) ===")
r=random.Random(1)
Xtr=[bits(8,r) for _ in range(4000)]; ytr=[par8(x) for x in Xtr]
d=Dense(8); t=time.time()
for _ in range(30):
    for x,y in zip(Xtr,ytr): d.step(x); d.learn(x,y)
print(f"  dense neuron : acc={acc(d.step, par8,8,500):.3f}  params=9  train={time.time()-t:.2f}s")
m=MLP(8,32,0); Xa=np.array(Xtr); Ya=np.array([[float(y)] for y in ytr]); t=time.time()
for _ in range(400): m.learn(Xa,Ya,lr=0.3)
print(f"  MLP(32)      : acc={acc(m.predict, par8,8,500):.3f}  params={m.params()}  train={time.time()-t:.2f}s")
c=CortexNeuron(8); t=time.time()
for x,y in zip(Xtr,ytr): c.step(x); c.learn(y)
print(f"  CortexNeuron : acc={acc(c.predict, par8,8,500):.3f}  params={len(c.experts)}  train={time.time()-t:.2f}s")
