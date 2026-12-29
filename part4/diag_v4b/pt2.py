import numpy as np, time, spiceypy as sp, pickle
import pilot_field_v4a as v4a, pilot_field_v4b as b
t0=time.time()
rng=np.random.default_rng(1)
R=b.R_REF_KM
uv=rng.normal(size=(100,3)); uv/=np.linalg.norm(uv,axis=1)[:,None]
P=uv*(R+100.0)
ref=np.load('/tmp/llo_ref.npy').T; print('ref',ref.shape)
rel=ref[:,:3]-v4a.MOON
paLLO=np.stack([-rel[:,0],-rel[:,1],rel[:,2]],1)*v4a.LU_KM
lon=np.degrees(np.arctan2(paLLO[:,1],paLLO[:,0])); lat=np.degrees(np.arcsin(paLLO[:,2]/np.linalg.norm(paLLO,axis=1)))
print('4a LLO start lon/lat %.2f %.2f ; lon range over track'% (lon[0],lat[0]), np.round(lon[::200],1))
et=sp.str2et('2026-12-24T08:29:00')
Rp=b.EPH.get(et)[2]
direct=b.LunarSH(50,2)
# 4b LLO start
s0=None
shells={}
for dims,order,dt in [((32,91,180),1,'float64'),((32,91,180),3,'float64'),((48,121,240),3,'float32')]:
    sh=b.BodyFixedShell(dims=dims,order=order,dtype=dt); shells[(dims,order,dt)]=sh
    for name,pts in [('random100@100km',P),('4aLLO track',paLLO)]:
        d=np.stack(direct.accel_pa(pts[:,0],pts[:,1],pts[:,2]),1)
        s=np.stack(sh.residual_pa(pts[:,0],pts[:,1],pts[:,2]),1)
        e=np.linalg.norm(s-d,axis=1)*1e8
        mag=np.linalg.norm(d,axis=1)*1e8
        ri=pts@Rp; ei=np.linalg.norm(s@Rp-d@Rp,axis=1)*1e8
        # wrong-sign hypothesis: compare shell at mirrored point
        print(f'{dims} {order} {dt} {name}: PA err mGal rms {np.sqrt(np.mean(e**2)):.4f} max {e.max():.4f} | |residual| rms {np.sqrt(np.mean(mag**2)):.2f} mGal | ICRF err rms {np.sqrt(np.mean(ei**2)):.4f}')
# consistency: LunarSH vs v4a direct mapping, and direction correlation
d=np.stack(direct.accel_pa(P[:,0],P[:,1],P[:,2]),1)
for lab,Q in [('flip x',P*[-1,1,1]),('flip y',P*[1,-1,1]),('swap xy',P[:,[1,0,2]])]:
    s=np.stack(direct.accel_pa(Q[:,0],Q[:,1],Q[:,2]),1)
with open('diag_v4b/shells.pkl','wb') as f: pickle.dump(shells,f)
print('elapsed',time.time()-t0)
