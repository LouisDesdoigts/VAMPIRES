import sys,json,time
from pathlib import Path
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples'))
import triple_diff_server as server
p=json.loads((ROOT/'outputs/triple_diff/explorer/point-cancellation.json').read_text())
job=server.staged('propagate',p)['job'];samples={key:[] for key in ['Q vis','U vis','Q CP','U CP']}; errors={k:[] for k in samples}; resid={k:[] for k in samples}
for i in range(24):
 server.staged('generate',dict(job=job,simulation=dict(p,noise_seed=42+i)))
 r=server.staged('extract',dict(job=job))['interferometry'];m=r['differential']['measured'];truth=r['benchmark']['analytic'];unc=r['uncertainty']
 for q,name in enumerate('QU'):
  for kind in ['vis','CP']:
   if kind=='vis':delta=np.log(np.array(m['ratio'][2][q])/np.array(truth['ratio'][2][q]));sigma=np.array(unc['log_ratio_sigma'][2][q])
   else:delta=(np.array(m['cp_deg'][2][q])-np.array(truth['cp_deg'][2][q])+180)%360-180;sigma=np.array(unc['cp_sigma_deg'][2][q])
   k=name+' '+kind;samples[k].append(delta/sigma);errors[k].append(sigma);resid[k].append(delta)
 if i%4==0:print('completed',i+1,flush=True)
report={'n_images':p['n_images'],'repetitions':24,'photons':p['exposure_electrons'],'read_noise':p['read_noise'],'statistics':{}}
for k,values in samples.items():
 z=np.array(values);chi=np.nanmean(z*z,axis=1)
 report['statistics'][k]=dict(mean_pull=float(np.nanmean(z)),rms_pull=float(np.sqrt(np.nanmean(z*z))),coverage_1sigma=float(np.nanmean(abs(z)<=1)),coverage_196sigma=float(np.nanmean(abs(z)<=1.96)),chi2_mean=float(chi.mean()),chi2_range=[float(chi.min()),float(chi.max())],first_run_chi2=float(chi[0]),empirical_to_reported_sigma=float(np.sqrt(np.nanmean(np.nanvar(resid[k],axis=0,ddof=1)))/np.sqrt(np.nanmean(np.array(errors[k])**2))))
df=p['n_images']-1
report['finite_sample_expectations']={'mean_diagonal_chi2':df/(df-2),'coverage_1sigma':float(2*t.cdf(1,df)-1),'coverage_196sigma':float(2*t.cdf(1.96,df)-1),'note':'Gaussian high-SNR approximation with estimated sample SEM; correlated baselines/triangles are not independent trials.'}
report['checks']={k:bool(abs(v['mean_pull'])<.1 and .9<v['empirical_to_reported_sigma']<1.1 and abs(v['coverage_1sigma']-report['finite_sample_expectations']['coverage_1sigma'])<.04 and abs(v['chi2_mean']-df/(df-2))<.2) for k,v in report['statistics'].items()}
(ROOT/'outputs/validation/noisy-point-benchmark.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
assert all(report['checks'].values()), report['checks']
