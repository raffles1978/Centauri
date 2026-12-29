import numpy as np, time, spiceypy as sp
import pilot_field_v4a as v4a, pilot_field_v4b as b
import benchmark_v4a as ba
t0=time.time()
rng=np.random.default_rng(1)
R=b.R_REF_KM
# 100 random points at 100 km
uv=rng.normal(size=(100,3)); uv/=np.linalg.norm(uv,axis=1)[:,None]
P=uv*(R+100.0)
# along 4a LLO reference
ref=np.load('/tmp/llo_ref.npy'); print('ref shape',ref.shape)
rel=ref[:,:3]-v4a.MOON
paLLO=np.stack([-rel[:,0],-rel[:,1],rel[:,2]],1)*v4a.LU_KM
print('4a LLO start sel lon/lat', np.degrees(np.arctan2(paLLO[0,1],paLLO[0,0])), np.degrees(np.arcsin(paLLO[0,2]/np.linalg.norm(paLLO[0]))))
et=sp.str2et('2026-12-24T08:29:00')
Rp=b.EPH.get(et)[2]
direct=b.LunarSH(50,2)
for dims,order,dt in [((32,91,180),1,'float64'),((32,91,180),3,'float64'),((48,121,240),3,'float32')]:
    sh=b.BodyFixedShell(dims=dims,order=order,dtype=dt)
    print('shell',dims,order,dt,'r_max km',sh.grid.r_max*v4a.LU_KM,'build',round(sh.build_s,1))
    for name,pts in [('random100',P),('4aLLO',paLLO)]:
        d=np.stack(direct.accel_pa(pts[:,0],pts[:,1],pts[:,2]),1)
        s=np.stack(sh.residual_pa(pts[:,0],pts[:,1],pts[:,2]),1)
        e=np.linalg.norm(s-d,axis=1)*1e6  # mm/s^2 = 1e-3 mGal -> report in mGal: *1e6 mGal? km/s^2 *1e8 = mGal
        e=np.linalg.norm(s-d,axis=1)*1e8
        mag=np.linalg.norm(d,axis=1)*1e8
        # ICRF
        ri=pts@Rp
        di=(d@Rp); si=(s@Rp)
        ei=np.linalg.norm(si-di,axis=1)*1e8
        print(f'  {name}: PA err mGal rms {np.sqrt(np.mean(e**2)):.4f} max {e.max():.4f} | residual |rms| {np.sqrt(np.mean(mag**2)):.2f} mGal | ICRF err rms {np.sqrt(np.mean(ei**2)):.4f} max {ei.max():.4f}')
        # sign-flip checks
        for fl,lab in [([-1,1,1],'flip x'),([1,-1,1],'flip y'),([1,1,-1],'flip z'),([1,1,1],'none')]:
            pass
print('elapsed',time.time()-t0)
