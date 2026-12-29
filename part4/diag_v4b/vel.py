import numpy as np, spiceypy as sp, json
import pilot_field_v4a as v4a, pilot_field_v4b as b, benchmark_v4a as ba
ETP=float(np.load('plot_data_v4b.npz')['perigee_et'])
X=np.array(sp.sxform('J2000','MOON_PA',ETP))
# PA angular velocity from sxform
Xi=np.linalg.inv(X)
# state transform: [r';v'] = [[R,0],[Rdot,R]] [r;v]; omega from Rdot R^T
R=X[:3,:3]; Rd=X[3:,:3]; W=Rd@R.T
w=np.array([W[2,1],W[0,2],W[1,0]])
print('PA omega in PA rad/s',w, '|.|',np.linalg.norm(w), 'period d',2*np.pi/np.linalg.norm(w)/86400)
for O in [0,180]:
    s=ba.llo_ic(raan_deg=O)
    rel=s[:3]-v4a.MOON
    p=np.array([-rel[0],-rel[1],rel[2]])
    # rotating-frame velocity -> selenographic components of rotating velocity
    vr=s[3:]
    vs=np.array([-vr[0],-vr[1],vr[2]])
    # inertial velocity in rotating axes = vrot + omega x r, omega=+z
    vi_rot=vr+np.array([-rel[1],rel[0],0])
    vi_sel=np.array([-vi_rot[0],-vi_rot[1],vi_rot[2]])
    print('4a raan',O,'pos sel',p*v4a.LU_KM,'v_rotating sel km/s',vs*v4a.LU_KM/v4a.TU_S,'v_inertial sel km/s',vi_sel*v4a.LU_KM/v4a.TU_S)
r=b.R_REF_KM+100
for lon0 in [0,180]:
    L=np.radians(lon0)
    rp=np.array([r*np.cos(L),r*np.sin(L),0]); vp=np.array([0.,0,np.sqrt(b.GM_MOON/r)])
    ri,vi=b.pa_to_icrf_state(ETP,rp,vp)
    st=X@np.concatenate([ri,vi])
    print('4b lon',lon0,'PA pos',st[:3],'PA-frame velocity (body-relative)',st[3:], 'inertial vel in PA axes', R@vi)
