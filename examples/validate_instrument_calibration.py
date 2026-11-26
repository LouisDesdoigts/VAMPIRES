"""Held-out source checks for the internal calibration (not on-sky validation)."""
import sys,json,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import triple_diff_server as server
base=dict(source_kind='virgil_components',star_profile='point',star_pol=0,star_angle=0,disk_profile='none',comp_profile='none',aperture='vampires_18hNudged',pupil_n=256,image_n=257,pixel_scale=.25,atm=0,drift=0,ncpa1=0,ncpa2=0,visibility_floor=0,simulation_enabled=True,n_images=16,photon_noise=True,exposure_electrons=1e7,read_noise=1,noise_seed=42,calibration_enabled=True,calibration_mode='mueller',effects=[dict(stage='middle',type='retarder',amount=30,angle=15)])
cases={'point':{},'gaussian':dict(star_profile='gaussian',star_sigma=.45),'halo':dict(disk_profile='halo',disk_radius=.6,disk_flux=.45,disk_pol=.5,disk_angle=25),'disk':dict(disk_profile='ring',disk_radius=.8,disk_flux=.45,disk_pol=.5,disk_angle=0,disk_pa=25),'arc':dict(disk_profile='arc',disk_radius=.8,disk_flux=.45,disk_pol=.5,disk_angle=0,disk_pa=25),'binary':dict(comp_profile='point',comp_x=1.,comp_y=.5,comp_flux=.2,comp_pol=.5,comp_angle=22.5)}
report={}
for name,params in cases.items():
 p=dict(base,**params);token=server.staged('propagate',p)['job'];server.staged('generate',dict(job=token));r=server.staged('extract',dict(job=token))['interferometry'];t=r['benchmark']['analytic'];record={}
 for label,m,u in [('differential_only',r['differential']['measured'],r['uncertainty']),('mueller_calibrated',r['calibrated']['measured'],r['calibrated']['uncertainty'])]:
  stats={}
  for q in range(2):
   for kind,key,err in [('visibility','ratio','log_ratio_sigma'),('closure','cp_deg','cp_sigma_deg')]:
    a=np.asarray(m[key][2][q]);b=np.asarray(t[key][2][q]);delta=np.log(a/b) if kind=='visibility' else (a-b+180)%360-180;sigma=np.asarray(u[err][2][q]);good=np.isfinite(delta)&np.isfinite(sigma)&(sigma>0)
    stats['QU'[q]+' '+kind]=dict(rms=float(np.sqrt(np.nanmean(delta**2))),chi2_diagonal=float(np.mean((delta[good]/sigma[good])**2)),count=int(good.sum()))
  record[label]=stats
 report[name]=record
 print(name,json.dumps(record),flush=True)
 Path('outputs/validation/internal-calibration-benchmarks.json').write_text(json.dumps(report,indent=2))
