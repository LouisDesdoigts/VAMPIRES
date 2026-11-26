import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import numpy as np
import triple_diff_server as s
from unittest.mock import patch

class StagedWorkflow(unittest.TestCase):
    def parameters(self,**kw):
        return dict(source_kind='virgil_components',star_profile='point',star_pol=.2,star_angle=23,aperture='interferometer',pupil_n=24,image_n=25,pixel_scale=.3,atm=30,drift=.2,ncpa1=0,ncpa2=0,visibility_floor=0,**kw)
    def test_noise_free_and_extraction_reuses_propagation(self):
        p=self.parameters(simulation_enabled=False,photon_noise=True,read_noise=5,n_images=5)
        token=s.staged('propagate',p)['job'];s.staged('generate',dict(job=token))
        np.testing.assert_array_equal(s.JOBS[token]['stack'][0],s.JOBS[token]['bundle']['frames'])
        with patch.object(s,'propagate',side_effect=AssertionError('Extraction must not propagate')):
            out=s.staged('extract',dict(job=token))
        self.assertEqual(out['image_stack']['n_images'],1)
        self.assertIsNone(out['interferometry']['uncertainty'])
    def test_evolving_images_and_reproducible_noise(self):
        p=self.parameters(simulation_enabled=True,photon_noise=True,read_noise=2,n_images=3,evolve_atmosphere=True)
        token=s.staged('propagate',p)['job'];s.staged('generate',dict(job=token))
        first=s.JOBS[token]['stack'].copy();s.staged('generate',dict(job=token))
        np.testing.assert_array_equal(first,s.JOBS[token]['stack'])
        self.assertFalse(np.allclose(s.JOBS[token]['expected_mean'],s.JOBS[token]['bundle']['frames']))
        out=s.staged('extract',dict(job=token))
        self.assertEqual(out['interferometry']['uncertainty']['samples'],3)
        self.assertGreater(np.nanmax(out['interferometry']['uncertainty']['log_ratio_sigma']),0)

    def test_closure_error_uses_sample_dispersion(self):
        from nrm_splodge import DirectFourierExtractor
        from nrm_splodge.reduction import MaskGeometry, differential_observables
        p=self.parameters(simulation_enabled=True,photon_noise=True,read_noise=1,n_images=8,noise_seed=72)
        token=s.staged('propagate',p)['job'];s.staged('generate',dict(job=token))
        out=s.staged('extract',dict(job=token))
        g=MaskGeometry(np.array([[-2.4,-1.3],[2.,-1.5],[-.5,2.4]]),s.WAVE)
        ex=DirectFourierExtractor(g.baselines_m/s.WAVE,s.DX*s.WAVE/s.DIAM)
        phases=[]
        for frame in s.JOBS[token]['stack']:
            raw=ex.extract(frame)
            phases.append(differential_observables(raw['coefficients']/raw['fourier_dc'][...,None],g)['cp_deg'])
        # High-SNR circular errors must approach ordinary sample SEM.
        expected=np.std(phases,axis=0,ddof=1)/np.sqrt(8)
        actual=np.asarray(out['interferometry']['uncertainty']['cp_sigma_deg'])
        np.testing.assert_allclose(actual,expected,rtol=.001,atol=1e-8)
