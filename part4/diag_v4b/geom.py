import numpy as np, pickle, spiceypy as sp
import pilot_field_v4a as v4a, pilot_field_v4b as b, benchmark_v4a as ba, benchmark_v4b as bb
J=__import__('json').load(open('benchmark_v4b_results.json'))
ETP=float(np.load('plot_data_v4b.npz')['perigee_et'])
def ll(p):
    p=np.atleast_2d(p); r=np.linalg.norm(p,axis=1)
    return np.degrees(np.arctan2(p[:,1],p[:,0])), np.degrees(np.arcsin(p[:,2]/r)), r
for O in [0,45,90,135,180]:
    s=ba.llo_ic(raan_deg=O); rel=s[:3]-v4a.MOON; p=np.array([-rel[0],-rel[1],rel[2]])*v4a.LU_KM
    print('4a raan',O,'start lon/lat',[round(float(x[0]),2) for x in ll(p)])
s=ba.flyby_ic()[0]; rel=s[:3]-v4a.MOON; p=np.array([-rel[0],-rel[1],rel[2]])*v4a.LU_KM
print('4a flyby start lon/lat/r',[round(float(x[0]),2) for x in ll(p)])
R=b.EPH.get(ETP)[2]
s=np.array(J['trajectory_A']['perigee']['state0_moon_centred_icrf_km_kms']); print('4b LLO start PA lon/lat',[round(float(x[0]),2) for x in ll(R@s[:3])])
s=np.array(J['trajectory_B']['state0']); print('4b flyby start PA lon/lat/r',[round(float(x[0]),2) for x in ll(R@s[:3])])
print('sub-earth',b.sub_earth_lonlat(ETP))
# pointwise error along 4a track vs random, by longitude band, medium tricubic
sh=pickle.load(open('diag_v4b/shells.pkl','rb'))
direct=b.LunarSH(50,2)
ref=np.load('/tmp/llo_ref.npy').T; rel=ref[:,:3]-v4a.MOON
P=np.stack([-rel[:,0],-rel[:,1],rel[:,2]],1)*v4a.LU_KM
lon,lat,rr=ll(P)
d=np.stack(direct.accel_pa(*P.T),1)
for k,S in sh.items():
    e=np.linalg.norm(np.stack(S.residual_pa(*P.T),1)-d,axis=1)*1e8
    near=np.abs(lon)<90
    print(k,'4a track accel err mGal: near(|lon|<90) rms %.4f, far rms %.4f, |lat|>80 rms %.4f'%(np.sqrt(np.mean(e[near]**2)),np.sqrt(np.mean(e[~near]**2)),np.sqrt(np.mean(e[np.abs(lat)>80]**2))))
# random points near vs far
rng=np.random.default_rng(2)
uv=rng.normal(size=(4000,3)); uv/=np.linalg.norm(uv,axis=1)[:,None]; Q=uv*(b.R_REF_KM+100)
lon,lat,rr=ll(Q)
d=np.stack(direct.accel_pa(*Q.T),1)
for k,S in sh.items():
    e=np.linalg.norm(np.stack(S.residual_pa(*Q.T),1)-d,axis=1)*1e8
    near=np.abs(lon)<90
    # longitude bins of 30 deg
    bins=[np.sqrt(np.mean(e[(lon>=a)&(lon<a+30)]**2)) for a in range(-180,180,30)]
    print(k,'random: near rms %.4f far rms %.4f; 30-deg lon bins from -180:'%(np.sqrt(np.mean(e[near]**2)),np.sqrt(np.mean(e[~near]**2))),np.round(bins,3))
    seam=np.abs(np.abs(lon)-180)<3
    print('   seam(|lon|>177) rms %.4f ; poles(|lat|>87) rms %.4f ; rest %.4f'%(np.sqrt(np.mean(e[seam]**2)),np.sqrt(np.mean(e[np.abs(lat)>87]**2)),np.sqrt(np.mean(e[~seam&(np.abs(lat)<=87)]**2))))
