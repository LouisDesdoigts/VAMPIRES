import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import unittest
import numpy as np
import triple_diff_server as sim
from virgil_sources import source,analytic_reads
from nrm_splodge.reduction import MaskGeometry

class Components(unittest.TestCase):
    def test_point_star_polarization_and_gaussian_width(self):
        p=dict(source_kind='virgil_components',star_profile='point',star_pol=.4,star_angle=30)
        S=source(p,65,.125,750e-9,8)
        self.assertEqual(np.count_nonzero(S[0]),1)
        np.testing.assert_allclose(S.sum(axis=(1,2)),[1,.2,.4*np.sin(np.pi/3)],atol=1e-12)
        a=source(dict(p,star_profile='gaussian',star_sigma=.5),65,.125,750e-9,8)
        self.assertGreater(np.count_nonzero(a[0]>.001),10)
        np.testing.assert_allclose(analytic_reads(p,MaskGeometry([[0,0],[1,0],[0,1]],750e-9)),1,atol=1e-12)

    def test_components_add_physically_and_independently(self):
        p=dict(source_kind='virgil_components',star_profile='point',star_pol=.2,star_angle=0,disk_profile='ring',disk_flux=.6,disk_pol=.7,comp_profile='point',comp_x=.5,comp_y=-.5,comp_flux=.3,comp_pol=.4,comp_angle=45)
        S=source(p,65,.125,750e-9,8)
        self.assertAlmostEqual(S[0].sum(),1,places=12)
        np.testing.assert_allclose(S.sum(axis=(1,2)),[1,.2/1.9,.12/1.9],atol=1e-12)
        self.assertTrue(np.all(np.hypot(S[1],S[2])<=S[0]+1e-12))
        for key in ('disk_radius','comp_x','star_pol'):
            modified=source(dict(p,**{key:.3}),65,.125,750e-9,8)
            self.assertGreater(np.max(np.abs(modified-S)),1e-4)

    def test_disk_dominated_arc_fit(self):
        p=dict(source_kind='virgil_components',star_profile='point',star_pol=0,
            disk_profile='arc',disk_radius=2.,disk_flux=5.,disk_pol=.99,disk_pa=52,disk_angle=52,
            comp_profile='gaussian',comp_sigma=.15,comp_x=1.025,comp_y=-.2,comp_flux=1.8,comp_pol=.13,comp_angle=-30.5,
            aperture='vampires_18hNudged',mask_diameter=1.2,mask_rotation=-23,
            pupil_n=64,image_n=97,pixel_scale=.2,atm=0,ncpa1=0,ncpa2=0,visibility_floor=.01,_fit=True)
        f=sim.simulate(p)['interferometry']['benchmark']['fit']
        self.assertLess(f['map']['cp_rms_deg'],.01)
        self.assertLess(f['map']['v2_rms'],1e-5)
        for key,value in f['parameters'].items():self.assertAlmostEqual(value,p[key],places=3)

    def test_component_fit(self):
        common=dict(source_kind='virgil_components',star_profile='point',star_pol=.1,star_angle=20,aperture='vampires_7h',pupil_n=64,image_n=65,pixel_scale=.125,atm=0,ncpa1=0,ncpa2=0,_fit=True)
        for extra,expected in [
            (dict(disk_profile='ring',disk_radius=.7,disk_flux=.5,disk_pol=.6,comp_profile='point',comp_x=.63,comp_y=-.42,comp_flux=.3,comp_pol=.5),{'disk_radius':.7,'disk_flux':.5,'disk_pol':.6,'comp_x':.63,'comp_y':-.42,'comp_flux':.3,'comp_pol':.5}),
            (dict(star_profile='gaussian',star_sigma=.4),{'star_sigma':.4}),
            (dict(disk_profile='ring',disk_radius=.7,disk_flux=.5,disk_pol=.6),{'disk_radius':.7,'disk_flux':.5,'disk_pol':.6}),
            (dict(comp_profile='point',comp_x=.63,comp_y=-.42,comp_flux=.3,comp_pol=.5),{'comp_x':.63,'comp_y':-.42,'comp_flux':.3,'comp_pol':.5})]:
            f=sim.simulate(dict(common,**extra))['interferometry']['benchmark']['fit']
            self.assertLess(f['map']['v2_rms'],1e-6)
            for key,value in expected.items():self.assertAlmostEqual(f['parameters'][key],value,places=4)

if __name__=='__main__':unittest.main()
