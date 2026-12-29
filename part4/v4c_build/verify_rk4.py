import sys; sys.path.insert(0,'..')
import numpy as np, json, time, pilot_field_v4b as b, pilot_field_v4c as c, spiceypy as sp
res = json.load(open('../benchmark_v4b_results.json'))
s0 = np.array(res['trajectory_A']['perigee']['state0_moon_centred_icrf_km_kms'])
et0 = sp.utc2et('2026-12-24T08:28:48')
T=86400.0; n=4000; h=T/n
t0=time.perf_counter(); env = c.sample_env(et0, h, n); print('sample env s', time.perf_counter()-t0)
nsamp=401; stride=n//(nsamp-1)
ts = np.linspace(0,T,nsamp)
G=c.SH(50)
dyn = c.Dynamics(L=50, grav=G)
out, samp = dyn.rk4(env, s0[None,:], h, n, stride)
pd = b.DE440Dynamics(None, b.Options(), et0)
Yp = b.rk4_propagate(pd, s0, T, n, nsamp)
print('direct C vs python RK4 max diff m', np.abs(samp[:,0,:]-Yp[:,:,0]).max()*1000)
ref = b.dop853(pd, s0, T, ts)[0]
def st(Y):
    d = np.linalg.norm(Y[:,:3]-ref[:,:3],axis=1)*1000
    return dict(rms=float(np.sqrt(np.mean(d*d))), end=float(d[-1]), max=float(d.max()))
print('direct floor', st(samp[:,0,:]))
for dims, order, f32, fn in [((32,91,180),1,True,'shell32_f32'),((32,91,180),3,True,'shell32_f32'),((48,121,240),3,True,'shell48_f32'),((32,91,180),3,False,'shell32_f64')]:
    N = c.Nested(dims, order, f32); N.load_table(fn+'.bin')
    d = c.Dynamics(lunar=N)
    o, smp = d.rk4(env, s0[None,:], h, n, stride)
    print(dims, order, f32, st(smp[:,0,:]))
