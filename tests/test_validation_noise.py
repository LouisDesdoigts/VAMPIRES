import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import numpy as np
import triple_diff_server as sim
from detector_noise import configuration,draw,uncertainty
from nrm_splodge import DirectFourierExtractor
from nrm_splodge.reduction import MaskGeometry,differential_observables

class Validation(unittest.TestCase):
    def test_independent_stokes_analyser_signs(self):
        # Known uniform polarization: I±Q at 0°, I±U at 22.5°.
        for angle in (0,45,-45,23):
            p=dict(source_kind='virgil_components',star_profile='point',star_pol=.6,star_angle=angle,
                aperture='interferometer',pupil_n=32,image_n=33,pixel_scale=.25,atm=0,ncpa1=0,ncpa2=0)
            r=sim.simulate(p);frames=np.array(r['frames']);total=frames.sum(axis=(-1,-2))
            for q,h,f in np.ndindex(2,2,2):
                expected=.6*(np.cos if q==0 else np.sin)(2*np.deg2rad(angle))*(-1)**(h+f)
                self.assertAlmostEqual((total[q,h,f,0]-total[q,h,f,1])/sum(total[q,h,f]),expected,places=5)

    def test_upstream_halfwave_flips_u_not_q(self):
        p=dict(source_kind='virgil_components',star_profile='point',comp_profile='gaussian',comp_x=.6,comp_y=.3,comp_sigma=.2,comp_flux=.4,comp_pol=.7,comp_angle=27,
            aperture='vampires_7h',pupil_n=48,image_n=65,pixel_scale=.2,atm=0,ncpa1=0,ncpa2=0,visibility_floor=0)
        clean=sim.simulate(p)
        optic={'stage':'upstream','components':{'retarder':{'enabled':True,'angle':0,'retardance':180}}}
        changed=sim.simulate(dict(p,effects=[optic]))
        a=np.array(clean['interferometry']['differential']['measured']['ratio'])[2]
        b=np.array(changed['interferometry']['differential']['measured']['ratio'])[2]
        np.testing.assert_allclose(b[0],a[0],atol=1e-12)
        np.testing.assert_allclose(b[1],1/a[1],atol=1e-12)
        np.testing.assert_allclose(np.array(changed['recovered'])[2],-np.array(clean['recovered'])[2],atol=2e-9)

    def test_pixel_noise_mean_variance_and_seed(self):
        expected=np.full(200000,.003)
        for photon,read in [(True,0),(False,4),(True,4)]:
            cfg=configuration(dict(photon_noise=photon,read_noise=read,exposure_electrons=10000))
            x=draw(expected,cfg,np.random.default_rng(9))*cfg['flux']
            self.assertAlmostEqual(x.mean(),30,delta=.05)
            self.assertAlmostEqual(x.var(),(30 if photon else 0)+read**2,delta=.5)
            np.testing.assert_array_equal(x,draw(expected,cfg,np.random.default_rng(9))*cfg['flux'])

    def test_uncertainty_scaling_and_coverage(self):
        n=17;g=MaskGeometry([[0,0],[1,0],[0,1]],1);ex=DirectFourierExtractor(g.baselines_m,.02)
        yy,xx=np.mgrid[:n,:n];im=np.exp(-((xx-8)**2+(yy-8)**2)/8);im/=im.sum()
        mean=np.broadcast_to(im/2,(2,2,2,2,n,n));ref=ex.extract(im);transfer=np.asarray(ref['coefficients'])/np.asarray(ref['fourier_dc'])
        cfg=configuration(dict(photon_noise=True,exposure_electrons=1e5,noise_samples=128))
        a=uncertainty(mean,cfg,ex,g,transfer,0)
        b=uncertainty(mean,dict(cfg,flux=4e5),ex,g,transfer,0)
        ratio=np.array(b['log_ratio_sigma'])/np.array(a['log_ratio_sigma'])
        self.assertTrue(np.all((ratio>.35)&(ratio<.7)))
        sigma=np.array(a['log_ratio_sigma'])[2];z=[]
        for seed in range(48):
            out=ex.extract(draw(mean,cfg,np.random.default_rng(seed)))
            v=np.asarray(out['coefficients'])/np.asarray(out['fourier_dc'])[...,None]
            z.extend((np.log(differential_observables(v,g)['ratio'][2])/sigma).ravel())
        self.assertTrue(.8<np.std(z)<1.2)
        self.assertTrue(.85<np.mean(abs(np.array(z))<2)<1.)

if __name__=='__main__':unittest.main()
