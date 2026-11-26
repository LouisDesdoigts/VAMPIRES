import sys,unittest,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import triple_diff_server as s
from instrument_calibration import signature,CACHE
class CalibrationTests(unittest.TestCase):
 def settings(self):
  return dict(source_kind='virgil_components',star_profile='point',star_pol=.22,star_angle=28,disk_profile='none',comp_profile='none',aperture='interferometer',pupil_n=32,image_n=65,pixel_scale=.25,atm=0,drift=0,ncpa1=0,ncpa2=0,visibility_floor=0,simulation_enabled=False,calibration_enabled=True,effects=[dict(stage='middle',type='retarder',amount=30,angle=15)])
 def test_known_polarization_recovered_without_source_truth(self):
  p=self.settings();cal=s.staged('calibrate',p)['calibration']
  self.assertEqual(cal['rank_dc'],3);self.assertLess(cal['uniform_validation_relative_error'],1e-10)
  job=s.staged('propagate',p)['job'];s.staged('generate',dict(job=job));r=s.staged('extract',dict(job=job))['interferometry']['calibrated']
  flux=np.array(r['recovered_flux_stokes']);np.testing.assert_allclose(flux/flux[0],[1,.22*np.cos(np.deg2rad(56)),.22*np.sin(np.deg2rad(56))],atol=1e-10)
  self.assertIsNone(r['uncertainty'])
  changed=dict(p,star_pol=.7,star_angle=-20,atm=60);self.assertEqual(signature(changed),signature(p))
  changed=copy.deepcopy(p);changed['effects'][0]['amount']=40;self.assertNotEqual(signature(changed),signature(p))
 def test_resolved_heldout_and_noise(self):
  p=self.settings();p.update(disk_profile='arc',disk_radius=.6,disk_flux=.4,disk_pol=.5,disk_pa=25,disk_angle=0,simulation_enabled=True,n_images=8,photon_noise=True,exposure_electrons=1e8,read_noise=1,noise_seed=33)
  job=s.staged('propagate',p)['job'];s.staged('generate',dict(job=job));r=s.staged('extract',dict(job=job))['interferometry'];cal=r['calibrated'];truth=np.array(r['benchmark']['analytic']['ratio'][2]);before=np.log(np.array(r['differential']['measured']['ratio'][2])/truth);after=np.log(np.array(cal['measured']['ratio'][2])/truth)
  self.assertLess(np.sqrt(np.nanmean(after**2)),np.sqrt(np.nanmean(before**2))*.5)
  self.assertEqual(cal['uncertainty']['samples'],8);self.assertGreater(np.nanmax(cal['uncertainty']['log_ratio_sigma']),0)
 def test_image_mueller_correction(self):
  p=self.settings();job=s.staged('propagate',p)['job'];s.staged('generate',dict(job=job));r=s.staged('extract',dict(job=job))
  images=r['image_calibration'];self.assertTrue(all(images['valid']))
  for stage in images['stages']:
   np.testing.assert_allclose(stage,r['reference'],atol=2e-8)
  self.assertLess(np.max(np.abs(images['leakage'])),1e-10)
 def test_spatial_response_extension(self):
  p=self.settings();p['effects']=[dict(stage='middle',components=dict(differential=dict(enabled=True,count=1,start=6,coefficient=80,angle=20)))];p['calibration_mode']='baseline'
  cal=s.staged('calibrate',p)['calibration'];self.assertLess(cal['baseline_validation_relative_error'],1e-10);self.assertGreater(cal['uniform_validation_relative_error'],1e-4)
if __name__=='__main__':unittest.main()
