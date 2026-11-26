"""Physical checks for the live dLux server (no HTTP needed)."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location('optics',Path(__file__).parents[1]/'examples/triple_diff_server.py')
optics=importlib.util.module_from_spec(spec);spec.loader.exec_module(optics)

class OpticalControls(unittest.TestCase):
    def test_point_benchmark_requires_triple_calibration(self):
        import json
        preset = Path(__file__).parents[1] / 'outputs/triple_diff/explorer/point-cancellation.json'
        params = json.loads(preset.read_text())
        params.update(simulation_enabled=False, photon_noise=False, read_noise=0)
        result = optics.simulate(params)
        measured = result['interferometry']['differential']['measured']
        ratios = np.asarray(measured['ratio'])
        phases = np.asarray(measured['cp_deg'])
        self.assertGreater(np.max(np.abs(ratios[1] - 1)), .001)
        self.assertGreater(np.max(np.abs(phases[1])), .1)
        np.testing.assert_allclose(ratios[2], 1, atol=1e-10, rtol=0)
        np.testing.assert_allclose(phases[2], 0, atol=1e-8, rtol=0)

    def test_scalar_jones_matches_vector_path(self):
        effects=[{'stage':'upstream','angle':23,'loss':.15,'opd':12,'retardance':35},
                 {'stage':'middle','angle':-11,'retardance':-50,'opd':-8},
                 {'stage':'late','angle':9,'loss':.2},
                 {'stage':'cam1','angle':31,'retardance':70,'opd':14}]
        arms=[{'components':{'zernikes':{'enabled':True,'count':3,'seed':4,'std':15},'retarder':{'enabled':True,'angle':17,'retardance':40}}}, {'opd':-9,'loss':.1,'angle':-30}]
        for drift in (0,.7):
            params={'pupil_n':48,'image_n':33,'effects':effects,'armOptics':arms,'atm':25,'drift':drift,'a':3,'b':48,'ret':171,'herror':2,'pbsangle':4}
            fast=optics.simulate(params);slow=optics.simulate({**params,'_force_vector':True})
            for key in ('frames','recovered','leakage'):
                np.testing.assert_allclose(fast[key],slow[key],atol=1e-12,rtol=1e-10)
            self.assertEqual(fast['metrics']['camera_field_propagations'],2 if drift==0 else 16)
        fallback=optics.simulate({**params,'effects':[{'type':'polarized','stage':'middle','amount':20}]})
        self.assertEqual(fallback['metrics']['propagation_mode'],'spatial Jones')
        optics.configure_sampling({})

    def test_small_pupil_grids(self):
        for n in (1,8,24):
            result=optics.simulate({'pupil_n':n,'image_n':17,'atm':0})
            self.assertEqual(np.shape(result['pupil']),(n,n))
            self.assertTrue(np.isfinite(result['frames']).all())
        optics.configure_sampling({})

    def test_vampires_geometry_and_field_sampling(self):
        from scipy.ndimage import label
        optics.configure_sampling({'pupil_n':256,'image_n':65})
        for name,count in [('vampires_7h',7),('vampires_9h',9),('vampires_18hNudged',18)]:
            amp=optics.pupil(name)
            self.assertEqual(label(amp>0)[1],count)
            self.assertAlmostEqual(float((amp*amp).sum()),1)
        params={'aperture':'vampires_18hNudged','atm':0,'ncpa1':0,'ncpa2':0}
        narrow=optics.simulate(params)
        wide=optics.simulate({**params,'image_n':257})
        self.assertEqual(np.shape(wide['frames']), (2,2,2,2,257,257))
        self.assertGreater(wide['metrics']['captured_psf_flux'],narrow['metrics']['captured_psf_flux'])
        np.testing.assert_allclose(np.array(wide['ideal_psf'])[96:161,96:161],narrow['ideal_psf'],atol=1e-8)
        fine=optics.simulate({**params,'pupil_n':512,'image_n':65})
        self.assertEqual(np.shape(fine['pupil']),(512,512))
        restored=optics.simulate(params)
        np.testing.assert_allclose(restored['ideal_psf'],narrow['ideal_psf'],atol=1e-10)

    def test_compile_and_wide_detector_field(self):
        params={'pupil_n':32,'image_n':129,'pixel_scale':.5,'atm':0}
        compiled=optics.compile_configuration(params)
        self.assertEqual((compiled['pupil_n'],compiled['n']),(32,129))
        before=np.asarray(optics.propagate(np.ones((1,32,32),dtype=complex)))
        optics.compile_configuration(params)
        np.testing.assert_allclose(optics.propagate(np.ones((1,32,32),dtype=complex)),before)
        result=optics.simulate(params)
        self.assertEqual(np.shape(result['ideal_psf']),(129,129))
        self.assertTrue(np.isfinite(result['ideal_psf']).all())
        optics.configure_sampling({})

    def test_arbitrary_pixel_counts(self):
        for n,m in [(192,80),(193,81)]:
            d=optics.simulate({'pupil_n':n,'image_n':m,'atm':0})
            self.assertEqual(np.shape(d['pupil']),(n,n))
            self.assertEqual(np.shape(d['ideal_psf']),(m,m))
            point=np.zeros((m,m));point[m//2,m//2]=1
            np.testing.assert_allclose(optics.convolve(point,np.array(d['ideal_psf'])),d['ideal_psf'],atol=1e-12)
        optics.configure_sampling({})

    def test_detector_pixel_scale(self):
        params={'aperture':'circle','atm':0,'ncpa1':0,'ncpa2':0}
        coarse=optics.simulate(params)
        fine=optics.simulate({**params,'pixel_scale':.125,'image_n':129})
        self.assertEqual(fine['dx'],.125)
        np.testing.assert_allclose(np.array(fine['ideal_psf'])[::2,::2]*4,coarse['ideal_psf'],atol=1e-8)
        restored=optics.simulate(params)
        np.testing.assert_allclose(restored['ideal_psf'],coarse['ideal_psf'],atol=1e-10)

    def test_combined_optic_matches_component_product(self):
        mask=optics.pupil('circle')>0
        settings={'angle':27,'loss':.3,'retardance':41,'opd':35,'differential':-12,'mode':'coma'}
        combined=np.asarray(optics.InsertedOptic(settings).jones(mask).evaluate())
        product=np.broadcast_to(np.eye(2,dtype=complex),combined.shape).copy()
        for kind,key in [('polarizer','loss'),('retarder','retardance'),('wavefront','opd'),('polarized','differential')]:
            single=optics.optic({'type':kind,'amount':settings[key],'angle':27,'mode':'coma'},mask)
            product=np.asarray(single.evaluate())@product
        np.testing.assert_allclose(combined,product,atol=1e-12)
        identity=np.asarray(optics.InsertedOptic({}).jones(mask).evaluate())
        np.testing.assert_allclose(identity,np.broadcast_to(np.eye(2),identity.shape),atol=1e-12)

    def test_component_switches_and_seed(self):
        mask=optics.pupil('circle')>0
        cfg={'zernikes':{'enabled':True,'count':6,'std':20,'seed':4},'polarizer':{'enabled':False,'loss':1},'retarder':{'enabled':False}}
        def matrix():return np.asarray(optics.InsertedOptic({'components':cfg}).jones(mask).evaluate())
        first=matrix();np.testing.assert_allclose(first,matrix())
        cfg['zernikes']['seed']=5
        self.assertGreater(np.max(abs(matrix()-first)),.01)
        cfg['zernikes']['enabled']=False
        np.testing.assert_allclose(matrix(),np.broadcast_to(np.eye(2),first.shape),atol=1e-12)
        cfg['polarizer'].update(enabled=True,angle=0)
        cfg['retarder'].update(enabled=True,angle=45,retardance=180)
        J=matrix()
        self.assertGreater(abs(J[0,0,1,0]),.99)
        self.assertLess(abs(J[0,0,0,0]),1e-12)
        self.assertLess(np.max(abs(J[...,1])),1e-12)

    def test_default_arm_optics_preserve_ncpa(self):
        settings={'armOptics':[{'components':{'zernikes':{'enabled':True,'count':1,'start':j,'coefficient':v}}} for j,v in [(4,20),(6,-15)]]}
        old=optics.simulate({});new=optics.simulate(settings)
        np.testing.assert_allclose(new['frames'],old['frames'],atol=2e-9)
        np.testing.assert_allclose(new['ncpa'],old['ncpa'],atol=2e-9)
        for c in settings['armOptics']:c['components']['zernikes']['enabled']=False
        off=optics.simulate(settings)
        self.assertLess(np.nanmax(np.abs(off['ncpa'])),1e-12)
        np.testing.assert_allclose(off['frames'],optics.simulate({'ncpa1':0,'ncpa2':0})['frames'],atol=2e-9)

    def test_ideal_stokes_and_flux(self):
        r=optics.simulate({'atm':0,'ncpa1':0,'ncpa2':0})
        np.testing.assert_allclose(r['recovered'],r['reference'],atol=2e-9)
        self.assertLess(np.max(np.abs(r['leakage'])),1e-9)
        self.assertGreater(r['metrics']['captured_reference_flux'],.95)
        self.assertEqual(np.array(r['frames']).shape,(2,2,2,2,65,65))
        self.assertGreaterEqual(np.min(r['frames']),-1e-9)
    def test_camera_leakage_cancels_when_frozen(self):
        r=optics.simulate({'atm':50,'drift':0,'ncpa1':70,'ncpa2':-40,'pol':0})
        dem=np.array(r['demod'])
        self.assertGreater(np.max(abs(dem[0])),1e-4)
        self.assertLess(np.max(abs(dem[1:])),1e-9)
    def test_evolving_atmosphere_leaves_leakage(self):
        r=optics.simulate({'atm':80,'drift':1,'ncpa1':70,'ncpa2':-40,'pol':0})
        self.assertGreater(np.max(np.abs(r['leakage'])),1e-5)
    def test_polarizer_position_changes_calibration(self):
        e={'type':'polarizer','stage':'middle','angle':0,'amount':.4}
        settings={'atm':0,'ncpa1':0,'ncpa2':0,'pol':0,'effects':[e]}
        middle=optics.simulate(settings)
        self.assertLess(np.max(np.abs(middle['leakage'])),1e-9)
        e['stage']='upstream'
        upstream=optics.simulate(settings)
        self.assertGreater(np.max(np.abs(upstream['leakage'])),1e-4)
    def test_obscuration_and_modes(self):
        r=optics.simulate({'aperture':'spiders','mode1':'spherical','mode2':'coma','effects':[{'type':'polarized','stage':'middle','mode':'astigmatism','amount':20,'angle':30}]})
        self.assertTrue(np.isfinite(np.array(r['recovered'])).all())
        self.assertTrue(np.isnan(np.array(r['pupil'])[24,24]))
        mask=optics.pupil('spiders')>0
        for array in [r['pupil'],*r['ncpa']]:
            np.testing.assert_array_equal(np.isnan(array),~mask)
        for array in r['atmosphere']:
            np.testing.assert_array_equal(np.isnan(array), optics.r>1)
        import json
        json.dumps(optics.json_safe(r),allow_nan=False)
        self.assertEqual(np.array(r['optic_previews']['hwp'][0]['power']).shape,(2,2))

    def test_interferometric_aperture(self):
        from scipy.ndimage import label
        amp=optics.pupil('interferometer')
        self.assertEqual(label(amp>0)[1],3)
        self.assertAlmostEqual(np.sum(amp**2),1)
        self.assertFalse(np.allclose(amp,optics.pupil('interferometer',rotation=25)))
        r=optics.simulate({'aperture':'interferometer','atm':0,'ncpa1':0,'ncpa2':0})
        self.assertTrue(np.isfinite(r['frames']).all())
        np.testing.assert_allclose(r['recovered'],r['reference'],atol=2e-9)

    def test_source_models_are_physical(self):
        for kind in ['virgil_point','virgil_gaussian','virgil_binary','virgil_polarized_binary']:
            I,Q,U=optics.source({'source_kind':kind,'inclination':65,'source_pa':32})
            self.assertAlmostEqual(I.sum(),1)
            self.assertTrue(np.isfinite([I,Q,U]).all())
            self.assertTrue((np.hypot(Q,U)<=I+1e-12).all())
        r=optics.simulate({'source_kind':'virgil_polarized_binary','atm':0,'ncpa1':0,'ncpa2':0})
        np.testing.assert_allclose(r['recovered'],r['reference'],atol=2e-9)

if __name__=='__main__':unittest.main()
