"""Source-level AMICAL cross-reference and controlled precision diagnostics.

Runs the pinned AMICAL FFT-kernel, weight-normalisation and image-FFT helpers
directly from their AST definitions (no package installation). This is not a
full extract_bs run. The common-input kernel comparison removes scalar response
and origin conventions deliberately; it must not be called AMICAL V² parity.
"""
from pathlib import Path
from types import SimpleNamespace
import ast
import json
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'/'amical_crosscheck'
OUT.mkdir(exist_ok=True)
REF=ROOT/'reference'/'amical_1_8_1'
SHA='3cc75f51060192929d002defad53e0157445c7fd'


def source_functions(filename,names,namespace):
    tree=ast.parse((REF/filename).read_text())
    nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(REF/filename),'exec'),namespace)


def main():
    data=np.load(ROOT/'outputs'/'experiment.npz')
    image=data['image']; fields=data['fields']; truth=data['expected']; pairs=data['pairs'];n=image.shape[-1]
    from nrm_splodge import NRMModel,SplodgeExtractor,image_fft

    metrics={};precision={}
    for bits in [64,32]:
        jax.config.update('jax_enable_x64',bits==64)
        dtype=jnp.complex128 if bits==64 else jnp.complex64
        real=jnp.float64 if bits==64 else jnp.float32
        frozen=SplodgeExtractor(jnp.asarray(fields,dtype=dtype),pairs)
        c=np.asarray(frozen.extract(jnp.asarray(image,dtype=real))['coefficients'])
        model=NRMModel(data['centres'])
        f=model.fields();ex=SplodgeExtractor(f,model.pairs)
        im=model.image(jnp.asarray(data['pistons'],dtype=real),f)
        all_c=np.asarray(ex.extract(im)['coefficients'])
        precision[bits]={'frozen':c,'full':all_c}
        metrics[f'float{bits}_frozen_input_error_vs_truth']=float(np.max(abs(c-truth)))
        metrics[f'float{bits}_full_forward_and_extraction_error_vs_truth']=float(np.max(abs(all_c-truth)))
        metrics[f'float{bits}_coefficient_dtype']=str(c.dtype)
    jax.config.update('jax_enable_x64',True)
    ex=SplodgeExtractor(jnp.asarray(fields),pairs)
    k=np.asarray(ex.kernels);d=np.asarray(image_fft(jnp.asarray(image)))
    c64=precision[64]['frozen']
    metrics['float32_minus_float64_frozen_inputs']=float(np.max(abs(precision[32]['frozen']-c64)))
    metrics['float32_minus_float64_full_pipeline']=float(np.max(abs(precision[32]['full']-precision[64]['full'])))
    numpy_projection=np.sum(k.conj()*d,axis=(-2,-1))/np.sum(abs(k)**2,axis=(-2,-1))
    metrics['numpy_vs_jax_float64_projection_same_spectrum_and_kernels']=float(np.max(abs(numpy_projection-c64)))
    all_k=np.asarray(ex.all_kernels()).reshape(21,-1)
    gram=all_k.conj()@all_k.T
    rhs=all_k.conj()@d.ravel()
    solved=np.linalg.solve(gram,rhs)
    metrics['joint_full_basis_solve_error_vs_truth']=float(np.max(abs(solved[1:11]-truth)))
    full_truth=np.concatenate([[1],truth,truth.conj()])
    predicted=(np.asarray(ex.response_matrix())@full_truth)[1:11]
    metrics['overlap_prediction_minus_extracted']=float(np.max(abs(predicted-c64)))

    # The actual AMICAL helper implementations, with only norm_max supplied.
    namespace={'np':np,'norm_max':lambda a:a/np.max(a)}
    source_functions('ami_function.py',['_peak_fft_method','_normalize_gain'],namespace)
    source_functions('bispect.py',['_construct_ft_arr'],namespace)
    raw,_,_=namespace['_construct_ft_arr'](image[None])
    freq=np.fft.fftshift(np.fft.fftfreq(n))
    # AMICAL's origin is at index n//2, ours at (n-1)/2.
    origin_phase=np.exp(-1j*np.pi*(freq[:,None]+freq[None,:]))
    aligned=np.fft.fftshift(raw[0])/n*origin_phase
    metrics['amical_fft_helper_vs_our_fft_after_scale_and_origin_alignment']=float(np.max(abs(aligned-d)))

    index=SimpleNamespace(n_holes=5,bl2h_ix=pairs.T[::-1])
    # Reverse each pair to put the AMICAL kernel on our chosen r_j-r_i side.
    weights=[];coeff=[];response=[];support=[]
    for baseline in range(len(pairs)):
        mf=namespace['_peak_fft_method'](baseline,n,data['centres'],np.array([750e-9]),index,
             6*np.pi/(180*3600*1000),np.array([],dtype=int),np.array([],dtype=int))
        selected=np.where(mf['centered']>=1e-4)[0]
        gain,_=namespace['_normalize_gain'](mf['centered'],mf['centered'],selected,selected)
        w=np.zeros(n*n);w[selected]=gain;w=w.reshape(n,n)
        # Verify convention matching before making a coefficient comparison.
        assert np.linalg.norm(np.array(np.unravel_index(w.argmax(),w.shape))-
                              np.array(np.unravel_index(abs(k[baseline]).argmax(),w.shape)))<=2
        scalar=np.sum(w*k[baseline])
        weights.append(w);support.append(len(selected));response.append(scalar)
        coeff.append(np.sum(w*d)/scalar)
    weights=np.asarray(weights);coeff=np.asarray(coeff);response=np.asarray(response)
    metrics['amical_fft_support_pixels']=support
    metrics['amical_kernel_common_input_unit_response_error_vs_truth']=float(np.max(abs(coeff-truth)))
    metrics['amical_kernel_common_input_unit_response_minus_ours']=float(np.max(abs(coeff-c64)))
    metrics['amical_commit']=SHA
    metrics['scope']='Actual FFT-kernel, normalisation and image-FFT helpers only; common input and explicit per-kernel unit-response normalisation. Not full AMICAL extract_bs or V2/CP parity.'
    metrics['amical_comparison_settings']={'peakmethod':'fft','wavelengths_m':[750e-9],
       'cutoff':1e-4,'inner_DC_exclusion':'empty: selected baseline core pixels are away from DC',
       'pair_mapping':'each pair reversed to match our Fourier side',
       'overlap_correction':'not run for this helper comparison; compact baseline supports are disjoint'}
    metrics['amical_weight_max_cross_support_overlap']=float(np.max(abs(weights.reshape(10,-1)@weights.reshape(10,-1).T-np.diag(np.sum(weights**2,axis=(1,2))))))
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')

    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    x=np.arange(10);labels=[f'{i+1}–{j+1}' for i,j in pairs]
    for values,label in [(c64,'Our projection · float64'),(precision[32]['frozen'],'Our projection · float32'),
                         (coeff,'AMICAL fft weights · aligned + unit response'),(solved[1:11],'Joint-basis diagnostic · float64')]:
        ax[0].semilogy(x,np.maximum(abs(values-truth),1e-17),'o-',label=label)
    ax[0].set_xticks(x,labels,rotation=45);ax[0].set(xlabel='Hole pair',ylabel='|coefficient − analytic truth|',title='Precision versus estimator choice');ax[0].legend(fontsize=8)
    peak=np.unravel_index(abs(k[0]).argmax(),k[0].shape);row=peak[0]
    coords=np.arange(n)-peak[1]
    ax[1].plot(coords,abs(k[0,row])/abs(k[0]).max(),'o-',label='Our propagated finite-hole kernel')
    ax[1].plot(coords,weights[0,row]/weights[0].max(),'s-',label='AMICAL fft helper')
    ax[1].set(xlim=(-10,10),xlabel='Fourier pixel offset from peak',ylabel='Peak-normalised weight',title='Baseline 1–2: kernels differ in shape');ax[1].legend(fontsize=8)
    fig.suptitle('AMICAL source cross-check and floating-point isolation',fontsize=15)
    fig.savefig(OUT/'comparison.png',dpi=170);fig.savefig(OUT/'comparison.pdf');plt.close(fig)
    np.savez(OUT/'comparison.npz',ours64=c64,ours32=precision[32]['frozen'],amical_weights_aligned=coeff,
             joint_solve=solved,truth=truth,amical_weights=weights,response=response)
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
