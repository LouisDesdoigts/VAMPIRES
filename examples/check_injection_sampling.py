"""Selected finite-field and detector-sampling controls with continuous pupils."""
from pathlib import Path
import json
import numpy as np
from analytic_injections import source_image,aperture_amplitude

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/injection_recoveries'
MAS=np.pi/(180*3600*1000)

def continuous_projection(m,n,pix,cases):
    g=m['geometry'];xy=np.array(g['centers_m']);wl=m['wavelength_m'];size=m['shape_size_m'];shape=g['hole_shape']
    cube=np.array([source_image(xy,wl,size,shape,n,pix,c['positions'],c['fluxes']) for c in cases])
    axis=(np.arange(n)-(n-1)/2)*pix;x,y=np.meshgrid(axis,axis)
    env=aperture_amplitude(x,y,wl,size,shape)**2
    # Direct real-space integral equals the Fourier matched projection by Parseval.
    # Generate each baseline separately to bound memory for 153 baselines.
    rows=[]
    for i in range(len(xy)-1):
        for j in range(i+1,len(xy)):
            b=xy[j]-xy[i]
            term=env*np.exp(-2j*np.pi*(b[0]*x+b[1]*y)/wl)
            rows.append(np.einsum('yx,syx->s',term,cube))
    raw=np.array(rows).T
    return raw/raw[0]/np.array([sum(c['fluxes']) for c in cases])[:,None]

if __name__=='__main__':
    for mask in ['vampires_7h','vampires_9h','vampires_18hNudged','niriss']:
        p=OUT/mask;m=json.loads((p/'metrics.json').read_text());data=np.load(p/'recovery.npz')
        sel=data['convergence_indices'];cases=[m['cases'][k] for k in sel]
        n=m['image_n'];pix=m['pixel_scale_mas']*MAS
        base=continuous_projection(m,n,pix,cases)
        np.testing.assert_allclose(base,data['continuous_template'][sel],atol=2e-12,rtol=0)
        wide=continuous_projection(m,2*n,pix,cases)
        fine=continuous_projection(m,2*n,pix/2,cases)
        check=dict(cases=[c['name'] for c in cases],
            twice_field_of_view_max_change=float(np.max(abs(wide-base))),
            half_pixel_pitch_same_field_max_change=float(np.max(abs(fine-base))),
            note='Continuous-template matched projections; doubled image width at fixed pitch, or doubled sampling at fixed field. No pixel integration.')
        (p/'sampling.json').write_text(json.dumps(check,indent=2)+'\n')
        np.savez(p/'sampling.npz',base=base,wide=wide,fine=fine)
        print(mask,check,flush=True)
