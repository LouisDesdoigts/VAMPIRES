"""Execute pinned AMICAL extraction core; no AMICAL choices enter our estimator.

Uses unmodified function ASTs to avoid installing the package's I/O/plotting stack.
Only instrument lookup and progress/container adapters are supplied. This includes
make_mf, its overlap correction, complex extraction and bispectra, but NOT the
extract_bs wrapper's noise debiasing, covariance, FITS handling or calibrate API.
"""
from pathlib import Path
from types import SimpleNamespace
import ast
import numpy as np

REF=Path(__file__).resolve().parents[1]/'reference/amical_1_8_1'
SHA='3cc75f51060192929d002defad53e0157445c7fd'


def namespace(centres, wavelength, pixel_scale):
    ns=dict(np=np,dict2class=lambda d:SimpleNamespace(**d),
            norm_max=lambda a:a/np.max(a),rprint=print,
            track=lambda x,**kw:x,_CHUNK_PIXELS=2**20,
            get_mask=lambda *a:centres.copy(),
            get_wavelength=lambda *a:np.array([wavelength,0.]),
            get_pixel_size=lambda *a:pixel_scale)
    selected={
        'idl_function.py':['dist','array_coords'],
        'ami_function.py':['_compute_uv_coord','_peak_fft_method','_normalize_gain',
             '_compute_center_splodge','_make_overlap_mat','make_mf','compute_index_mask','give_peak_info2d'],
        'bispect.py':['_construct_ft_arr','_flatten_fringe_peaks','_compute_complex_bs']}
    for file,names in selected.items():
        tree=ast.parse((REF/file).read_text())
        nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
        assert {node.name for node in nodes}==set(names)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(REF/file),'exec'),ns)
    return ns


def extract(cube,centres,wavelength,pixel_scale,hole_size):
    ns=namespace(centres,wavelength,pixel_scale)
    n=cube.shape[-1];index=ns['compute_index_mask'](len(centres))
    mf=ns['make_mf']('reviewed','CUSTOM','MONO',n,n_wl=1,peakmethod='fft',
                     hole_diam=hole_size,cutoff=1e-4,display=False,index_mask=index)
    peaks=ns['give_peak_info2d'](mf,index.n_baselines,n,n)
    raw,_,_=ns['_construct_ft_arr'](cube)
    # Native AMICAL uses origin n//2; also run with the known half-pixel phase
    # correction to isolate origin convention without changing extraction code.
    f=np.fft.fftfreq(n)
    aligned=raw*np.exp(-1j*np.pi*(f[:,None]+f[None,:]))
    native=ns['_compute_complex_bs'](raw,index,peaks,mf,verbose=False)
    corrected=ns['_compute_complex_bs'](aligned,index,peaks,mf,verbose=False)
    pairs=index.bl2h_ix.T
    assert np.allclose(np.column_stack((mf.u,mf.v)),centres[pairs[:,0]]-centres[pairs[:,1]])
    # AMICAL samples r_i-r_j; our extractor samples r_j-r_i.
    return dict(native=native['vis_arr']['complex'].conj(),
                aligned=corrected['vis_arr']['complex'].conj(),
                bispectra=corrected['bs_arr'].conj(),
                triangles=index.bs2bl_ix.T,pairs=pairs,
                weight_map=mf.uv,scope=__doc__,commit=SHA,
                overlap_max=float(np.max(abs(mf.rmat-np.eye(index.n_baselines)))))
