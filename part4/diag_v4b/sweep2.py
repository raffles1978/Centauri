import numpy as np, time, sys, spiceypy as sp
import pilot_field_v4a as v4a, pilot_field_v4b as b, benchmark_v4a as ba
from multiprocessing import get_context
sys.stdout.reconfigure(line_buffering=True)
ETP=float(np.load('plot_data_v4b.npz')['perigee_et'])
SH={}
def shells():
    if not SH:
        for k,(dims,o,dt) in {'m_tri':((32,91,180),1,'float64'),'m_cub':((32,91,180),3,'float64'),'f_cub':((48,121,240),3,'float32')}.items():
            SH[k]=b.BodyFixedShell(dims=dims,order=o,dtype=dt)
    return SH
# cases: ('4bI', lon0): inertial-circular velocity (PA-relative vel = v_circ - omega x r)
#        ('4bE', lon0): benchmark IC but Earth/Sun/J2/SRP off
#        ('4aB', raan): 4a but rotating-frame velocity = inertial circular + omega x r (i.e. body-fixed circular), like 4b
def job(j):
    case,model=j
    kind,ang=case
    n,ns=4000,401; T4b=86400.0
    if kind=='4aB':
        s=ba.llo_ic(raan_deg=ang)
        rel=s[:3]-v4a.MOON
        s=s.copy(); s[3:]+=np.array([-rel[1],rel[0],0.0])
        T=86400.0/v4a.TU_S
        fn=v4a.direct_accel(v4a.DEFAULT, v4a.LunarGravity(50,2)) if model=='direct' else v4a.field_accel(shells()[model].nested)
        Y=np.asarray(ba.rk4_fixed(fn,s,T,n,ns)).T
        rel=Y[:,:3]-v4a.MOON
        return j,np.stack([-rel[:,0],-rel[:,1],rel[:,2]],1)*v4a.LU_KM
    r=b.R_REF_KM+100.0; L=np.radians(ang)
    rp=np.array([r*np.cos(L), r*np.sin(L),0.0]); vp=np.array([0,0,np.sqrt(b.GM_MOON/r)])
    opt=b.Options()
    if kind=='4bI':
        X=np.array(sp.sxform('J2000','MOON_PA',ETP)); R=X[:3,:3]; W=X[3:,:3]@R.T
        w=np.array([W[2,1],W[0,2],W[1,0]])
        vp=vp-np.cross(w,rp)
    if kind=='4bE':
        opt=b.Options(earth=False,j2_earth=False,sun=False,srp=False)
    ri,vi=b.pa_to_icrf_state(ETP,rp,vp); s0=np.concatenate([ri,vi])
    dyn=b.DE440Dynamics(None if model=='direct' else shells()[model],opt,ETP)
    Y=b.rk4_propagate(dyn,s0,T4b,n,ns)[:,:,0]
    ts=np.linspace(0,T4b,ns)
    return j,np.array([b.EPH.get(ETP+t)[2]@Y[k,:3] for k,t in enumerate(ts)])
if __name__=='__main__':
    shells()
    cases=[('4bI',0),('4bI',180),('4bE',0),('4bE',180),('4aB',0),('4aB',180)]
    jobs=sorted([(c,m) for c in cases for m in ['direct','m_tri','m_cub','f_cub']],key=lambda j:0 if j[1]=='direct' else 1)
    with get_context('fork').Pool(2) as p: res=p.map(job,jobs,chunksize=1)
    np.save('diag_v4b/sweep2.npy',np.array({repr(j):P for j,P in res},dtype=object),allow_pickle=True)
    print('done')
