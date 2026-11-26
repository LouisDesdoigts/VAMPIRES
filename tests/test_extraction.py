"""Numerical convention and recovery checks; no external test runner needed."""
import unittest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import equinox as eqx
import numpy as np
from nrm_splodge import NRMModel, SplodgeExtractor, image_fft

CENTRES = [[.18604924,-2.63696755],[2.32210473,-2.48195921],
           [-2.60558865,-.26909803],[1.86198217,1.68939950],
           [-2.47439406,1.88288245]]


class FourierConvention(unittest.TestCase):
    def test_physical_fft_against_direct_sum_odd_and_even(self):
        rng=np.random.default_rng(4)
        for ny,nx in [(7,9),(8,10),(7,10)]:
            image=rng.normal(size=(ny,nx))+1j*rng.normal(size=(ny,nx))
            x=np.arange(nx)-(nx-1)/2; y=np.arange(ny)-(ny-1)/2
            fx=np.fft.fftshift(np.fft.fftfreq(nx));fy=np.fft.fftshift(np.fft.fftfreq(ny))
            direct=np.exp(-2j*np.pi*fy[:,None]*y[None,:])@image@np.exp(-2j*np.pi*x[:,None]*fx[None,:])/np.sqrt(nx*ny)
            np.testing.assert_allclose(image_fft(image),direct,atol=2e-13)


class Recovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=NRMModel(CENTRES)
        cls.fields=cls.model.fields()
        cls.ex=SplodgeExtractor(cls.fields,cls.model.pairs)
        cls.p=jnp.array([0,.45,-.72,1.1,-.35])
        cls.image=cls.model.image(cls.p,cls.fields)
        i,j=cls.model.pairs.T
        cls.truth=jnp.exp(1j*(cls.p[i]-cls.p[j]))

    def test_piston_coefficients_and_flat_source(self):
        for p,truth in [(self.p,self.truth),(jnp.zeros(5),jnp.ones(10))]:
            result=self.ex.extract(self.model.image(p,self.fields))
            np.testing.assert_allclose(result['coefficients'],truth,atol=3e-6,rtol=0)
            expected_dc=jnp.sum(self.model.image(p,self.fields))/256
            np.testing.assert_allclose(result['fourier_dc'],expected_dc,atol=1e-14)

    def test_peak_positions_match_declared_baseline_orientation(self):
        n=256;delta=float(self.model.image_grid.d[0]);wl=float(self.model.wavelength)
        freq=np.fft.fftshift(np.fft.fftfreq(n,delta))*wl
        pixel=freq[1]-freq[0]
        for kernel,baseline in zip(np.asarray(self.ex.kernels),np.asarray(self.model.baselines)):
            iy,ix=np.unravel_index(abs(kernel).argmax(),kernel.shape)
            self.assertLess(np.linalg.norm(np.array([freq[ix],freq[iy]])-baseline),1.1*pixel)

    def test_coherent_forward_image_matches_pair_expansion(self):
        i,j=self.model.pairs.T
        dc=jnp.sum(abs(self.fields)**2,axis=0)
        cross=self.fields[i]*self.fields[j].conj()
        reconstructed=dc+2*jnp.real(jnp.einsum('b,byx->yx',self.truth,cross))
        np.testing.assert_allclose(reconstructed,self.image,rtol=0,atol=float(self.image.max())*3e-14)

    def test_full_response_matrix_predicts_projection_leakage(self):
        full=jnp.concatenate([jnp.ones(1),self.truth,self.truth.conj()])
        prediction=(self.ex.response_matrix()@full)[1:11]
        c=self.ex.extract(self.image)['coefficients']
        np.testing.assert_allclose(c,prediction,atol=2e-12,rtol=0)
        self.assertGreater(float(jnp.max(abs(c-self.truth))),1e-9)

    def test_jit_batch_and_raw_flux_scaling(self):
        batch=jnp.stack([self.image,2.5*self.image])
        run=eqx.filter_jit(lambda ex,im:ex.extract(im))
        result=run(self.ex,batch)
        single=self.ex.extract(self.image)
        np.testing.assert_allclose(result['coefficients'][0],single['coefficients'],atol=2e-13)
        np.testing.assert_allclose(result['coefficients'][1],2.5*single['coefficients'],atol=2e-13)
        np.testing.assert_allclose(result['fourier_dc'][1],2.5*single['fourier_dc'],atol=2e-13)

    def test_piston_autodiff_against_analytic_and_finite_difference(self):
        fn=lambda p:jnp.angle(self.ex.extract(self.model.image(p,self.fields))['coefficients'])
        jac=np.asarray(jax.jacfwd(fn)(self.p))
        i,j=np.asarray(self.model.pairs).T
        analytic=np.zeros((10,5));analytic[np.arange(10),i]=1;analytic[np.arange(10),j]=-1
        np.testing.assert_allclose(jac,analytic,atol=5e-6,rtol=0)
        step=1e-5;pert=jnp.eye(5)*step
        finite=np.stack([np.asarray((fn(self.p+v)-fn(self.p-v))/(2*step)) for v in pert],axis=1)
        np.testing.assert_allclose(jac,finite,atol=2e-9,rtol=0)


if __name__=='__main__':unittest.main(verbosity=2)
