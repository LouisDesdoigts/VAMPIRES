"""Independent checks on the new analytic injection reference and hole geometry."""
import sys
from pathlib import Path
import unittest
import numpy as np
from numpy.polynomial.legendre import leggauss
import jax
jax.config.update('jax_enable_x64', True)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
from analytic_injections import aperture_amplitude, source_image, visibility
from nrm_splodge import NRMModel


class AnalyticReference(unittest.TestCase):
    def test_hex_boundary_integral_against_independent_area_quadrature(self):
        # Integrate six triangles by a square-to-triangle map, independent of
        # the boundary formula used to inject the actual images.
        z,w=leggauss(32);z=(z+1)/2;w=w/2
        u,v=np.meshgrid(z,z);weights=w[:,None]*w[None,:]
        vertices=np.column_stack((np.cos(np.arange(6)*np.pi/3),np.sin(np.arange(6)*np.pi/3)))/np.sqrt(3)
        xy=np.array([[0,0],[1e-7,-2e-7],[.3,.1],[1.2,-.7],[3.,2.]])
        reference=np.zeros(len(xy),complex)
        for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
            r=u[...,None]*a+(1-u[...,None])*v[...,None]*b
            jac=abs(a[0]*b[1]-a[1]*b[0])*(1-u)
            reference += np.array([np.sum(weights*jac*np.exp(-2j*np.pi*(r@q))) for q in xy])
        reference/=np.sqrt(3)/2
        analytic=aperture_amplitude(xy[:,0],xy[:,1],1.,1.,'regular_hexagon')
        np.testing.assert_allclose(analytic,reference,atol=2e-10,rtol=0)

    def test_point_and_equal_binary_analytic_limits(self):
        b=np.array([[1.,0],[0,1],[1,1]])
        v=visibility(b,1.,[[.12,-.21]],[2.5])
        np.testing.assert_allclose(abs(v),1,atol=1e-14)
        self.assertAlmostEqual(np.angle(v[0]*v[1]*v[2].conj()),0)
        # Equal binary at half a fringe: exact null on the x baseline.
        v=visibility(b,1.,[[0,0],[.5,0]],[1,1])
        self.assertLess(abs(v[0]),1e-14)
        self.assertAlmostEqual(abs(v[1]),1)

    def test_physical_binary_is_incoherent_shifted_psf_sum(self):
        centres=np.array([[-1,0],[1,0],[0,1]])
        args=(centres,1.,.4,'circle',32,.02)
        a=source_image(*args,[[0,0]],[1.])
        b=source_image(*args,[[.1,-.05]],[1.])
        mixture=source_image(*args,[[0,0],[.1,-.05]],[.7,.3])
        np.testing.assert_allclose(mixture,.7*a+.3*b,atol=1e-14)

    def test_dlux_hex_size_orientation_and_mixed_shapes(self):
        model=NRMModel([[-1.,0],[1.,0]],hole_diameter=[.6,1.],
            hole_shape=['circle','regular_hexagon'],pupil_n=512,pupil_extent=4.,edge=None)
        p=np.asarray(model.pupils())
        np.testing.assert_allclose(np.sum(p*p,axis=(1,2)),1,atol=1e-12)
        y,x=np.where(p[1]>0);step=4/512
        self.assertAlmostEqual((y.max()-y.min()+1)*step,1.,delta=2*step)
        self.assertAlmostEqual((x.max()-x.min()+1)*step,2/np.sqrt(3),delta=2*step)

if __name__=='__main__':unittest.main()
