import sys; sys.stdout.reconfigure(line_buffering=True)
import numpy as np, time, json, sys, spiceypy as sp
import pilot_field_v4a as v4a, pilot_field_v4b as b
import benchmark_v4a as ba, benchmark_v4b as bb
from multiprocessing import get_context
J=json.load(open('benchmark_v4b_results.json'))
ETP=float(np.load('plot_data_v4b.npz')['perigee_et']); ETA=float(np.load('plot_data_v4b.npz')['apogee_et'])
RP=J['trajectory_B']['design_perilune_radius_km']
print('perigee',sp.et2utc(ETP,'C',0),'rp design',RP)
def llo_pa(lon0):
    r=b.R_REF_KM+100.0; L=np.radians(lon0)
    return np.array([r*np.cos(L), r*np.sin(L),0.0]), np.array([0,0,np.sqrt(b.GM_MOON/r)])
def job(j):
    t0=time.time()
    kind=j[0]
    if kind=='4a':
        s0=ba.llo_ic(raan_deg=j[1]); T=86400.0/v4a.TU_S
        fn=v4a.direct_accel(v4a.DEFAULT, v4a.LunarGravity(50,2))
        Y,_=ba.dop853(fn,s0,T,np.linspace(0,T,401))
        rel=Y[:,:3]-v4a.MOON
        P=np.stack([-rel[:,0],-rel[:,1],rel[:,2]],1)*v4a.LU_KM
        return j,P,Y,time.time()-t0
    if kind=='4b':
        et,lon0=j[1],j[2]
        rp,vp=llo_pa(lon0); ri,vi=b.pa_to_icrf_state(et,rp,vp); s0=np.concatenate([ri,vi])
        dyn=b.DE440Dynamics(None,b.Options(),et)
        Y,_=b.dop853(dyn,s0,86400.0,np.linspace(0,86400.0,401))
        return j,Y,time.time()-t0
    if kind=='4aF':
        s0,T=ba.flyby_ic(); fn=v4a.direct_accel(v4a.DEFAULT, v4a.LunarGravity(50,2))
        Y,_=ba.dop853(fn,s0,T,np.linspace(0,T,801))
        rel=Y[:,:3]-v4a.MOON
        P=np.stack([-rel[:,0],-rel[:,1],rel[:,2]],1)*v4a.LU_KM
        return j,P,Y,T*v4a.TU_S,time.time()-t0
    if kind=='4bF':
        s0,T=bb.flyby_ic(ETP,RP)
        dyn=b.DE440Dynamics(None,b.Options(),ETP)
        Y,_=b.dop853(dyn,s0,T,np.linspace(0,T,801))
        return j,Y,T,time.time()-t0
if __name__=='__main__':
    lons=[0,45,90,135,180,225,270,315]
    jobs=[('4a',O) for O in [0,45,90,135]]+[('4b',ETP,l) for l in lons]+[('4b',ETA,l) for l in [0,180]]+[('4aF',),('4bF',)]
    with get_context("fork").Pool(8) as p: res=p.map(job,jobs)
    out={}
    for r in res:
        print(r[0], 'wall %.1f'%r[-1])
        out[str(r[0])]=r[1:-1]
    np.save('diag_v4b/refs.npy',np.array(out,dtype=object),allow_pickle=True)
