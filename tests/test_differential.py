import unittest
import numpy as np
from nrm_splodge.reduction import MaskGeometry,differential_observables

class Differential(unittest.TestCase):
    def test_ratio_roots_and_phase_factors(self):
        g=MaskGeometry([[0,0],[1,0],[.2,1]],1)
        plus=np.array([.7,.8,.9])*np.exp(1j*np.array([.08,-.03,.05]))
        minus=np.array([.6,.75,.85])*np.exp(1j*np.array([-.02,.01,.03]))
        v=np.empty((2,2,2,2,3),complex)
        for q,h,f,c in np.ndindex(2,2,2,2):
            # Per-exposure common transfer, static camera transfer and an
            # FLC-dependent term; only triple removes the latter.
            common=(.7+.02*(h+f))*np.exp(.1j*(h+f))
            cam=(1.2 if c==0 else .8)*np.exp(.03j*c)
            flc=(1.04 if f==0 and c==0 else 1)*np.exp(.02j*(f==0 and c==0))
            v[q,h,f,c]=(plus if (h+f+c)%2==0 else minus)*common*cam*flc
        out=differential_observables(v,g)
        np.testing.assert_allclose(out['ratio'][2],np.tile(abs(plus/minus),(2,1)),atol=1e-14)
        def cp(a):return np.angle(a[0]*a[2]*a[1].conj())
        np.testing.assert_allclose(out['cp_deg'][2],np.rad2deg(cp(plus)-cp(minus)),atol=1e-13)
        self.assertGreater(abs(out['ratio'][1,0,0]-abs(plus[0]/minus[0])),.001)

    def test_large_wrapped_closure_phase(self):
        g=MaskGeometry([[0,0],[1,0],[.2,1]],1)
        for phase in (120.,179.,-120.,-179.):
            v=np.ones((2,2,2,2,3),complex)
            for q,h,f,c in np.ndindex(2,2,2,2):
                v[q,h,f,c,0]=np.exp(1j*np.deg2rad(phase if (h+f+c)%2==0 else 0))
            result=differential_observables(v,g)
            np.testing.assert_allclose(result['cp_deg'][2],phase,atol=1e-12)

    def test_binary_closure_against_independent_image_dft(self):
        from nrm_splodge import DirectFourierExtractor
        from nrm_splodge.reduction import observables
        g=MaskGeometry([[0,0],[1.1,.1],[.2,1.3]],1)
        n=41; pitch=.05; dx,dy=5,-3
        image=np.zeros((n,n)); image[n//2,n//2]=1
        image[n//2+dy,n//2+dx]=.4
        result=DirectFourierExtractor(g.baselines_m,pitch).extract(image)
        v=np.asarray(result['coefficients'])/np.asarray(result['fourier_dc'])
        # Independent analytic binary transform, no reducer used for truth.
        expected=(1+.4*np.exp(-2j*np.pi*(g.baselines_m @ np.array([dx,dy])*pitch)))/1.4
        a,b,c=g.triangles[0]
        truth=np.angle(expected[a]*expected[b]*expected[c].conjugate())
        self.assertGreater(abs(truth),.01)
        np.testing.assert_allclose(observables(v,g)['closure_phase_rad'],truth,atol=1e-6)

    def test_unpolarized_and_invalid_support(self):
        g=MaskGeometry([[0,0],[1,0],[.2,1]],1)
        v=np.ones((2,2,2,2,3),complex)
        out=differential_observables(v,g)
        np.testing.assert_array_equal(out['ratio'],1);np.testing.assert_array_equal(out['cp_deg'],0)
        v[0,1,1,1,0]=0
        out=differential_observables(v,g)
        self.assertTrue(out['flags'][2,0,0]);self.assertTrue(out['closure_flags'][2,0,0])
        self.assertFalse(out['flags'][1].any())

if __name__=='__main__':unittest.main()
