"""Independent tests of arbitrary-frequency evaluation and its conventions."""
import unittest
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import equinox as eqx
from nrm_splodge import DirectFourierExtractor, image_fft


class DirectSampling(unittest.TestCase):
    def test_off_grid_against_explicit_sum_rectangular_odd_even(self):
        rng=np.random.default_rng(82)
        f=rng.uniform(-2,2,(9,2));scale=np.array([.13,.17])
        for ny,nx in [(7,10),(8,9)]:
            im=rng.normal(size=(2,ny,nx))+1j*rng.normal(size=(2,ny,nx))
            y,x=np.meshgrid((np.arange(ny)-(ny-1)/2)*scale[0],
                            (np.arange(nx)-(nx-1)/2)*scale[1],indexing='ij')
            expected=np.array([[np.sum(a*np.exp(-2j*np.pi*(u*x+v*y)))/np.sqrt(nx*ny)
                                for u,v in f] for a in im])
            out=DirectFourierExtractor(f,scale).extract(im)
            np.testing.assert_allclose(out['coefficients'],expected,atol=4e-14,rtol=0)
            np.testing.assert_allclose(out['fourier_dc'],im.sum(axis=(1,2))/np.sqrt(nx*ny),atol=1e-14)

    def test_on_grid_matches_physical_fft(self):
        rng=np.random.default_rng(35)
        for n in [9,10]:
            a=rng.normal(size=(n,n));pitch=.2
            f=np.fft.fftshift(np.fft.fftfreq(n,pitch));u,v=np.meshgrid(f,f)
            direct=DirectFourierExtractor(np.column_stack((u.ravel(),v.ravel())),pitch).extract(a)['coefficients']
            np.testing.assert_allclose(direct.reshape(n,n),image_fft(a),atol=2e-14,rtol=0)

    def test_delta_phase_jit_batch_and_frequency_derivative(self):
        n=12;pitch=.1;im=jnp.zeros((n,n)).at[3,8].set(2.)
        f=jnp.array([[.321,-.847],[.932,.127]])
        ex=DirectFourierExtractor(f,pitch)
        result=eqx.filter_jit(lambda e,a:e.extract(a))(ex,jnp.stack([im,3*im]))['coefficients']
        xy=jnp.array([8-(n-1)/2,3-(n-1)/2])*pitch
        expected=2/n*jnp.exp(-2j*jnp.pi*(f@xy))
        np.testing.assert_allclose(result[0],expected,atol=1e-14)
        np.testing.assert_allclose(result[1],3*expected,atol=1e-14)
        fn=lambda freq:jnp.real(DirectFourierExtractor(freq,pitch).extract(im)['coefficients']).sum()
        grad=jax.grad(fn)(f)
        analytic=jnp.real(expected[:,None]*(-2j*jnp.pi)*xy[None,:])
        np.testing.assert_allclose(grad,analytic,atol=1e-13)

if __name__=='__main__':unittest.main()
