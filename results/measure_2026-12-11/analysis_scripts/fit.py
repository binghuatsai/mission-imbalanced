# fit delay / lag / dead zone on the tune data, per way of sending
import numpy as np
from itertools import product
from multiprocessing import Pool
d=np.load('results/measure_2026-12-11/arm_tune_093027.npz'); DT=.004
B={'boost 0.4':.4,'boost 0.7':.7}
def segs(sid):
    out={}
    cmd=d[f'cmd{sid}']; rd=d[f'read{sid}']
    for s in d[f'seg{sid}']:
        n,a,b=s.split('|'); a,b=float(a),float(b); c=cmd[(cmd[:,0]>=a)&(cmd[:,0]<b)]; r=rd[(rd[:,0]>=a)&(rd[:,0]<b)]
        bo=next((v for k,v in B.items() if n.endswith(k)),0.); t=c[:,0]-a
        u=c[:,1]+bo*np.tanh(2*np.pi*np.cos(np.pi*t))
        out[n]=(t,np.round(u/.24)*.24,r[:,0]-a,r[:,1])
    return out
S={s:segs(s) for s in (4,5)}
GR={'10ms':['20ms/10ms','20ms/10ms boost 0.4','20ms/10ms boost 0.7','20ms/0ms'],'30ms':['now  20ms/30ms','20ms/30ms boost 0.4','20ms/30ms boost 0.7']}
def sim(u,play,tau):
    y=np.empty(len(u)); z=0.; k=min(1,DT/tau)
    for i,ui in enumerate(u):
        e=ui-z
        if abs(e)>play: z+=(e-np.sign(e)*play)*k
        y[i]=z
    return y
def cost(a):
    sid,g,dl,play,tau=a; E=0;N=0
    for n in GR[g]:
        tc,u,tr,y=S[sid][n]; t=np.arange(0,8.1,DT); j=np.searchsorted(tc,t-dl,side='right')-1; uu=np.where(j>=0,u[np.clip(j,0,len(u)-1)],0.)
        yy=np.interp(tr,t,sim(uu,play,tau)); m=tr>1; r=(y-yy)[m]; r=r-r.mean(); E+=(r**2).sum(); N+=len(r)
    return (E/N)**.5,a
if __name__=='__main__':
    jobs=[(s,g,dl,pl,ta) for s in (4,5) for g in GR for dl,pl,ta in product((.02,.035,.05,.065,.08),(0,.15,.3,.4,.5,.6,.7),(.01,.02,.04,.07,.1,.14,.2))]
    with Pool(8) as P: R=P.map(cost,jobs,chunksize=8)
    for s in (4,5):
        for g in GR:
            print(s,g,[('%.3f'%c,a[2:]) for c,a in sorted(r for r in R if r[1][:2]==(s,g))[:3]])
