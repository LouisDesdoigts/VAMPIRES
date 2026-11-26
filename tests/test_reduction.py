import unittest
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
from nrm_splodge.reduction import MaskGeometry, observables, reduce_images, calibrate_coefficients

class ReductionTests(unittest.TestCase):
    def setUp(self):
        self.g = MaskGeometry([[0,0],[1,.1],[.2,1.3],[1.7,1.8]], 1.)

    def test_closure_cancels_station_pistons(self):
        g=self.g; b=g.baselines_m
        v=(1+.3*np.exp(-2j*np.pi*(b @ [.17,-.11])))/1.3
        p=np.array([.3,-2.,1.7,.9]); a,c=g.pairs.T
        corrupted=v*np.exp(1j*(p[a]-p[c]))
        result=observables(corrupted,g)
        np.testing.assert_allclose(result['closure_phase_rad'],observables(v,g)['closure_phase_rad'],atol=1e-14)
        np.testing.assert_allclose(result['squared_visibility'],abs(v)**2,atol=1e-14)

    def test_binary_from_pixels_and_all_modulation_axes(self):
        # Independent analytic binary truth: exact point pixels, odd/even grids.
        for n in [15,16]:
            ref=np.zeros((n,n)); ref[6,7]=1
            im=ref.copy(); im[9,10]=.4
            gains=np.arange(1,17).reshape(2,2,2,2)
            result=reduce_images(gains[...,None,None]*im,ref,self.g,.03)
            truth=(1+.4*np.exp(-2j*np.pi*(self.g.baselines_m @ [.09,.09])))/1.4
            np.testing.assert_allclose(result['visibility'],np.broadcast_to(truth,(2,2,2,2,6)),atol=1e-13)
            self.assertEqual(result['closure_phase_rad'].shape,(2,2,2,2,4))

    def test_missing_transfer_and_zero_flux_are_flagged(self):
        r=np.ones(6,complex);r[1]=0
        out=calibrate_coefficients(np.ones((2,6)),[1,0],r,1,self.g)
        self.assertTrue(out['flags'][0,1]);self.assertTrue(out['flags'][1].all())
        self.assertTrue(np.isnan(out['visibility'][0,1]))
        zero=observables(np.zeros(6),self.g)
        self.assertFalse(zero['flags'].any());self.assertTrue(zero['closure_flags'].all())

    def test_complex_transfer_and_flux(self):
        v=np.exp(1j*np.arange(6))*.8
        transfer=np.arange(1,7)*np.exp(-.7j*np.arange(6))
        out=calibrate_coefficients(5*v*transfer,5,2*transfer,2,self.g)
        np.testing.assert_allclose(out['visibility'],v,atol=1e-14)

if __name__=='__main__':unittest.main()
