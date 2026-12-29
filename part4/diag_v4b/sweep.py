import numpy as np, time, json, spiceypy as sp
import pilot_field_v4a as v4a, pilot_field_v4b as b, benchmark_v4a as ba, benchmark_v4b as bb
from multiprocessing import get_context
import sys; sys.stdout.reconfigure(line_buffering=True)
ETP=float(np.load('plot_data_v4b.npz')['perigee_et'])
J=json.load(open('benchmark_v4b_results.json')); RP=J['trajectory_B']['design_perilune_radius_km']
SH={}
def shells():
    if not SH:
        for k,(dims,o,dt) in {'m_tri':((32,91,180),1,'float64'),'m_cub':((32,91,180),3,'float64'),'f_cub':((48,121,240),3,'float32')}.items():
            SH[k]=b.BodyFixedShell(dims=dims,order=o,dtype=dt)
    return SH
G={}
def llo_pa_icrf(et,lon0):
    r=b.R_REF_KM+100.0; L=np.radians(lon0)
    rp=np.array([r*np.cos(L), r*np.sin(L),0.0]); vp=np.array([0,0,np.sqrt(b.GM_MOON/r)])
    ri,vi=b.pa_to_icrf_state(et,rp,vp); return np.concatenate([ri,vi])
def setup(case):
    kind=case[0]
    if kind=='4a':
        s0=ba.llo_ic(raan_deg=case[1]); T=86400.0/v4a.TU_S
        return s0,T,4000
    if kind=='4b':
        return llo_pa_icrf(ETP,case[1]),86400.0,4000
    if kind=='4aF':
        s0,T=ba.flyby_ic(); return s0,T,8000
    if kind=='4bF':
        s0,T=bb.flyby_ic(ETP,RP); return s0,T,8000
def rk4_4a(fn,s0,T,n,ns):
    return ba.rk4_fixed(fn,s0,T,n,ns)
def job(j):
    case,model=j; t0=time.time()
    s0,T,n=setup(case); ns=401 if not case[0].endswith('F') else 801
    if case[0].startswith('4a'):
        if model=='direct': fn=v4a.direct_accel(v4a.DEFAULT, v4a.LunarGravity(50,2))
        else: fn=v4a.field_accel(shells()[model].nested)
        Y=rk4_4a(fn,s0,T,n,ns); Y=np.asarray(Y)
        if Y.shape[0]==6: Y=Y.T
        rel=Y[:,:3]-v4a.MOON
        P=np.stack([-rel[:,0],-rel[:,1],rel[:,2]],1)*v4a.LU_KM
        return j,P,time.time()-t0
    else:
        lunar=None if model=='direct' else shells()[model]
        dyn=b.DE440Dynamics(lunar,b.Options(),ETP)
        Y=b.rk4_propagate(dyn,s0,T,n,ns)  # (ns,6,1)
        Y=Y[:,:,0]
        ts=np.linspace(0,T,ns)
        P=np.array([b.EPH.get(ETP+t)[2]@Y[k,:3] for k,t in enumerate(ts)])
        return j,P,time.time()-t0
def init():
    shells()
if __name__=='__main__':
    cases=[('4a',O) for O in [0,45,90,135,180,225,270,315]]+[('4b',l) for l in [0,45,90,135,180,225,270,315]]+[('4aF',),('4bF',)]
    models=['direct','m_tri','m_cub','f_cub']
    jobs=[(c,m) for c in cases for m in models]
    # direct jobs first
    jobs.sort(key=lambda j: 0 if j[1]=='direct' else 1)
    shells()
    t0=time.time()
    with get_context('fork').Pool(7) as p:
        res=p.map(job,jobs,chunksize=1)
    out={}
    for j,P,w in res:
        out[repr(j)]=P
    np.save('diag_v4b/sweep.npy',np.array(out,dtype=object),allow_pickle=True)
    print('done',time.time()-t0)
