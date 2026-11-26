import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import unittest
import numpy as np
import triple_diff_server as sim

class LiveReduction(unittest.TestCase):
    def test_ideal_read_projection_and_aberration_response(self):
        p=dict(aperture='interferometer',pupil_n=64,image_n=97,pixel_scale=.25,atm=0,ncpa1=0,ncpa2=0,source_kind='virgil_polarized_binary',bench_x=.5,bench_y=.3,bench_fraction=.25)
        clean=sim.simulate(p)['interferometry']
        self.assertEqual(np.shape(clean['measured']['amplitude']),(17,3))
        # All nominal modulations, including U, match the independently
        # constructed analyser truth within finite-field extraction tolerance.
        np.testing.assert_allclose(clean['measured']['amplitude'],clean['truth']['amplitude'],atol=.025)
        delta=np.deg2rad(np.array(clean['measured']['cp_deg'])-clean['truth']['cp_deg'])
        self.assertLess(np.max(abs(np.angle(np.exp(1j*delta)))),.08)
        disturbed=sim.simulate(dict(p,atm=100,ncpa1=80))['interferometry']
        self.assertGreater(np.max(abs(np.array(disturbed['measured']['amplitude'])-clean['measured']['amplitude'])),.01)
        np.testing.assert_array_equal(disturbed['truth']['amplitude'],clean['truth']['amplitude'])

    def test_exclusion_report_matches_baselines_and_triangles(self):
        p=dict(aperture='interferometer',pupil_n=32,image_n=65,pixel_scale=.25,atm=0,ncpa1=0,ncpa2=0,source_kind='virgil_gaussian',bench_sigma=.8,visibility_floor=.5)
        result=sim.simulate(p)['interferometry']
        self.assertTrue(result['rejected_reads'])
        for q,name in enumerate('QU'):
            bad={r['baseline'] for r in result['rejected_reads'] if r['stokes']==name}
            for r in result['rejected_reads']:
                self.assertEqual(r['reason'],'below visibility threshold')
                self.assertLessEqual(r['amplitude'],p['visibility_floor'])
                self.assertEqual(r['holes'],result['pairs'][r['baseline']])
            np.testing.assert_array_equal(result['differential']['measured']['flags'][2][q],[k in bad for k in range(len(result['pairs']))])
            np.testing.assert_array_equal(result['differential']['measured']['closure_flags'][2][q],[any(k in bad for k in tri) for tri in result['triangles']])

    def test_even_source_origin_and_rotation(self):
        from live_interferometry import analyse
        n=20;source=np.zeros((3,n,n));source[0,n//2,n//2]=1
        psf=np.zeros((n,n));psf[8,9]=1
        frames=np.broadcast_to(psf/2,(2,2,2,2,n,n))
        p=dict(aperture='interferometer',mask_rotation=30)
        result=analyse(p,{},frames,source,psf,psf,750e-9,8,.25)
        np.testing.assert_allclose(result['truth']['amplitude'],1,atol=1e-13)
        np.testing.assert_allclose(result['truth']['cp_deg'],0,atol=1e-13)
        np.testing.assert_allclose(result['measured']['amplitude'],1,atol=1e-13)
        self.assertFalse(analyse({}, {},frames,source,psf,psf,750e-9,8,.25)['available'])

if __name__=='__main__':unittest.main()
