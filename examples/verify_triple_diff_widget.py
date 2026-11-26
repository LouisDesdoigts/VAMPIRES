import json
import numpy as np
import jax
jax.config.update('jax_enable_x64',True)
import dLux as dl
from pathlib import Path
p=Path(__file__).resolve().parents[1] / 'outputs/triple_diff/widget_checks'
f=json.loads((p/'fixture.json').read_text());s=f['state'];n=64
x=(2*np.arange(n)+1)/n-1;z=x*x;z=(z-z.mean())/z.std()
def optic(e):
 if e['type']=='retarder':return dl.Jones.Retarder(np.deg2rad(e['amount']),np.deg2rad(e['angle']))
 if e['type']=='birefringence':
  phase=e['amount']*z
  # dLux's retarder delays its second axis: add the common phase to yield +/-.
  a=np.asarray(dl.Jones.Retarder(-2*phase,np.deg2rad(e['angle'])).evaluate())
  return dl.JonesMatrix(a*np.exp(1j*phase)[:,None,None])
 if e['type']=='phase':return dl.JonesMatrix(np.exp(1j*e['amount']*z)[:,None,None]*np.eye(2))
 ang=np.deg2rad(e['angle']);rot=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
 return dl.JonesMatrix(rot@np.diag([1,np.sqrt(1-e['amount'])])@rot.T)
errors=[]
for frame in f['frames']:
 h,fl,c=[frame[k] for k in ['h','f','c']];chain={}
 def stage(name):
  for j,e in enumerate(s['effects']):
   if e['stage']==name:chain[f'optic{j}']=optic(e)
 stage('upstream');chain['hwp']=dl.Jones.HalfWavePlate(np.deg2rad(s['h0']+h*s['hsep']));stage('middle');chain['flc']=dl.Jones.Retarder(np.deg2rad(s['ret']),np.deg2rad(s['b'] if fl else s['a']));stage('late');chain['pbs']=dl.Jones.LinearPolariser(c*np.pi/2);stage('cam2' if c else 'cam1')
 J=np.asarray(dl.JonesChain(chain).evaluate())*np.exp(1j*(s['common']+s['drift']*(2*h+fl))*z)[:,None,None]/np.sqrt(n)
 raw=[]
 for k in range(25):
  freq=k/n;core=np.exp(-2*np.pi**2*.5**2*freq**2)
  src=np.array([(1+s['q'])/2*(.8*core+.2*np.exp(-2*np.pi**2*3**2*freq**2)),(1-s['q'])/2*(.8*core+.2*np.exp(-2*np.pi**2*1.2**2*freq**2))])
  otf=(J[:n-k]*J[k:].conj()).sum(axis=(0,1))
  raw.append(abs((src*otf).sum()))
 errors.append(np.max(np.abs(np.array(raw)-frame['raw'])))
assert max(errors)<1e-12,errors
(p/'verification.json').write_text(json.dumps({'dlux_max_absolute_difference':max(errors),'samples':200,'branch_commit':'25a6cf20c38a5ea34352bf73bc2d555b2a09aa1a'},indent=2))
print('dLux independent 8-frame / 25-frequency comparison:',max(errors))
