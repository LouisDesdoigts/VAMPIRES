import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import unittest
import numpy as np
import triple_diff_server as sim
from virgil_sources import source,analytic_reads
from nrm_splodge.reduction import MaskGeometry

class Benchmarks(unittest.TestCase):
    def test_source_flux_orientation_and_physical_stokes(self):
        for n in (64,65):
            p=dict(source_kind='virgil_polarized_binary',bench_x=1,bench_y=-.5,bench_fraction=.3,bench_pol=.7)
            S=source(p,n,.125,750e-9,8)
            self.assertAlmostEqual(float(S[0].sum()),1,12)
            self.assertTrue(np.all(np.hypot(S[1],S[2])<=S[0]+1e-12))
            y,x=np.unravel_index(np.argmax(np.hypot(S[1],S[2])),S.shape[1:])
            self.assertGreater(x,n//2);self.assertLess(y,n//2)

    def test_analytic_gaussian(self):
        g=MaskGeometry([[0,0],[1,0],[0,1]],750e-9)
        p=dict(source_kind='virgil_gaussian',bench_sigma=.6)
        v=analytic_reads(p,g)
        sigma=.6*750e-9/8
        expected=np.exp(-2*np.pi**2*sigma**2*np.sum((g.baselines_m/750e-9)**2,axis=1))
        np.testing.assert_allclose(v,np.broadcast_to(expected,v.shape),atol=1e-12)

    def test_finite_detector_parameter_recovery(self):
        base=dict(aperture='vampires_7h',pupil_n=64,image_n=65,atm=0,ncpa1=0,ncpa2=0,_fit=True)
        for kind,params,expected in [
            ('virgil_gaussian',dict(bench_sigma=.7),{'sigma_lambda_D':.7}),
            ('virgil_polarized_binary',dict(bench_x=.8,bench_y=-.6,bench_fraction=.25,bench_pol=.5),{'x_lambda_D':.8,'y_lambda_D':-.6,'companion_fraction':.25,'companion_polarization':.5})]:
            fit=sim.simulate(dict(base,source_kind=kind,**params))['interferometry']['benchmark']['fit']
            self.assertTrue(fit['success']);self.assertLess(fit['objective_rms'],1e-6)
            for key,value in expected.items():self.assertAlmostEqual(fit['parameters'][key],value,places=5)

    def test_map_recovery_and_residuals_across_sources(self):
        cases=[('virgil_point',{},{}),
               ('virgil_binary',dict(bench_x=-.7,bench_y=.45,bench_fraction=.28),dict(x_lambda_D=-.7,y_lambda_D=.45,companion_fraction=.28)),
               ('virgil_polarized_binary',dict(bench_x=.65,bench_y=-.4,bench_fraction=.3,bench_pol=.6,bench_angle=-20),dict(x_lambda_D=.65,y_lambda_D=-.4,companion_fraction=.3,companion_polarization=.6))]
        for kind,params,expected in cases:
            result=sim.simulate(dict(source_kind=kind,aperture='vampires_7h',pupil_n=64,image_n=64,pixel_scale=.125,atm=0,ncpa1=0,ncpa2=0,_fit=True,**params))
            fit=result['interferometry']['benchmark']['fit']
            self.assertEqual(len(fit['ordinary']['v2']),16)
            measured=np.asarray(result['interferometry']['measured']['v2'])[1:]
            np.testing.assert_allclose(fit['ordinary']['v2'],measured,atol=1e-7)
            self.assertTrue(fit['success']);self.assertLess(fit['map']['v2_rms'],1e-7)
            self.assertLess(fit['map']['cp_rms_deg'],1e-5)
            self.assertLess(np.max(np.abs(fit['source_residual'])),1e-6)
            for key,value in expected.items():self.assertAlmostEqual(fit['parameters'][key],value,places=5)

    def test_resolved_polarized_benchmarks(self):
        for kind in ('virgil_halo','virgil_ring','virgil_arc'):
            p=dict(source_kind=kind,bench_sigma=.8,bench_fraction=.4,bench_pol=.6,bench_angle=25,aperture='vampires_7h',pupil_n=64,image_n=65,pixel_scale=.125,atm=0,ncpa1=0,ncpa2=0,_fit=True)
            result=sim.simulate(p)
            S=source(p,65,.125,750e-9,8)
            self.assertTrue(np.all(np.hypot(S[1],S[2])<=S[0]+1e-12))
            self.assertGreater(np.sum(np.hypot(S[1],S[2])),.1)
            if kind=='virgil_ring':
                self.assertLess(np.hypot(S[1].sum(),S[2].sum()),1e-10)
                self.assertTrue(S[1].min()<0<S[1].max())
            diff=result['interferometry']['benchmark']['analytic']
            self.assertGreater(np.max(np.abs(np.asarray(diff['ratio'])[2]-1)),.01)
            if kind=='virgil_arc':self.assertGreater(np.max(np.abs(np.asarray(diff['cp_deg'])[2])),.01)
            fit=result['interferometry']['benchmark']['fit']
            self.assertTrue(fit['success']);self.assertLess(fit['map']['v2_rms'],1e-7)
            self.assertLess(np.max(np.abs(fit['source_residual'])),1e-6)
            self.assertAlmostEqual(fit['parameters']['extended_fraction'],.4,places=5)
            self.assertAlmostEqual(fit['parameters']['extended_polarization'],.6,places=5)
            self.assertAlmostEqual(fit['parameters']['sigma_lambda_D' if kind=='virgil_halo' else 'radius_lambda_D'],.8,places=5)

    def test_resolved_ring_ncpa_cancellation(self):
        result=sim.simulate(dict(source_kind='virgil_ring',bench_sigma=.8,bench_fraction=.45,bench_pol=.65,bench_angle=25,aperture='vampires_7h',pupil_n=64,image_n=65,pixel_scale=.125,atm=0,ncpa1=45,ncpa2=-30))
        reference=np.asarray(result['reference'])[1:]
        errors=np.sqrt(np.mean((np.asarray(result['demod'])-reference)**2,axis=(1,2,3)))
        self.assertLess(errors[1],errors[0]/5)
        self.assertLess(np.max(np.abs(result['leakage'])),1e-9)

    def test_legacy_rejected_and_invalid_likelihood_rejected(self):
        with self.assertRaisesRegex(ValueError,'Only VIRGIL'):
            sim.simulate(dict(source_kind='ring'))
        with self.assertRaisesRegex(ValueError,'likelihood scales'):
            sim.simulate(dict(source_kind='virgil_gaussian',aperture='interferometer',pupil_n=32,image_n=33,atm=0,_fit=True,fit_sigma_v2=0))

    def test_aberrated_fit_exposes_model_mismatch(self):
        p=dict(source_kind='virgil_polarized_binary',aperture='vampires_7h',pupil_n=64,image_n=65,pixel_scale=.125,bench_x=.8,bench_y=.4,bench_fraction=.25,atm=70,ncpa1=60,ncpa2=-40,_fit=True)
        fit=sim.simulate(p)['interferometry']['benchmark']['fit']
        self.assertGreater(fit['map']['v2_rms'],1e-3)
        self.assertGreater(np.max(np.abs(fit['source_residual'])),1e-5)

if __name__=='__main__':unittest.main()
