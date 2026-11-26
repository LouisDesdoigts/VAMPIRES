// Display-only source crop: identical coordinates for input and fitted Stokes maps.
let sourceViewMode=localStorage.getItem('source-view-mode')||'auto';
let sourceViewPixels=Number(localStorage.getItem('source-view-pixels'))||41;
function sourceWindow(){
  const n=data.source[0].length, arrays=[...data.source,...(data.interferometry?.benchmark?.fit?.stokes||[])];
  let x0=n,y0=n,x1=-1,y1=-1;
  for(const a of arrays){const peak=maxabs(a);if(!peak)continue;for(let y=0;y<n;y++)for(let x=0;x<n;x++)if(Math.abs(a[y][x])>peak*.01){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);}}
  if(x1<0){x0=y0=x1=y1=Math.floor(n/2);}
  const size=sourceViewMode==='full'?n:sourceViewMode==='manual'?Math.min(n,Math.max(3,Math.round(sourceViewPixels))):Math.min(n,Math.max(9,Math.ceil(Math.max(x1-x0+1,y1-y0+1)*1.4)));
  return {size,x:Math.max(0,Math.min(n-size,Math.round((x0+x1-size+1)/2))),y:Math.max(0,Math.min(n-size,Math.round((y0+y1-size+1)/2)))};
}
function sourceFigure(title,a,scale,signed){const w=sourceWindow();return figure(title,a.slice(w.y,w.y+w.size).map(row=>row.slice(w.x,w.x+w.size)),scale,signed,true);}
function sourceViewControls(){
  const box=document.createElement('div');box.className='source-view-controls';
  box.innerHTML='<label>Source view <select aria-label="Source view"><option value="auto">Fit components</option><option value="manual">Custom crop</option><option value="full">Full detector field</option></select></label><label>Custom crop pixels per side <input aria-label="Source crop pixels" type="number" min="3" step="1"></label><button type="button">Apply crop</button><span class="caption">Display crop only · shared I/Q/U field · angular scale follows zoom</span>';
  const select=box.querySelector('select'),input=box.querySelector('input');select.value=sourceViewMode;input.value=sourceViewPixels;
  box.addEventListener('input',e=>e.stopPropagation());
  const apply=e=>{e.stopPropagation();if(e.target===input||e.target===box.querySelector('button')){if(!input.validity.valid)return;sourceViewPixels=Number(input.value);sourceViewMode='manual';}else sourceViewMode=select.value;
    localStorage.setItem('source-view-mode',sourceViewMode);localStorage.setItem('source-view-pixels',sourceViewPixels);
    document.querySelectorAll('.source-view-controls select').forEach(el=>el.value=sourceViewMode);document.querySelectorAll('.source-view-controls input').forEach(el=>el.value=sourceViewPixels);
    if(data){renderOptics();renderInterferometry();}
  };box.addEventListener('change',apply);box.querySelector('button').onclick=apply;return box;
}
/* Fixed VAMPIRES-style differential diagnostics; both Stokes states visible. */
let residualReference='analytic',useInternalCalibration=true;
let interferometryMode='triple',fitRunning=false,visibilityLog=false,showPredictions=true,showFit=true,showMeasured=true,showAnalytic=true,showInstrument=true,showErrors=true,fitError='';
function renderInterferometry(){
  let panel=document.getElementById('interferometry');
  if(!panel){panel=document.createElement('section');panel.id='interferometry';(document.getElementById('analysis-pane')||document.querySelector('.main-content')).append(panel);let previousWidth=panel.clientWidth,resizeTimer;new ResizeObserver(()=>{const width=panel.clientWidth;if(Math.abs(width-previousWidth)<2)return;previousWidth=width;clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{if(data)renderInterferometry();},120);}).observe(panel);}
  panel.innerHTML='<h2>Polarimetric interferometry</h2>';const plotControls=document.getElementById('plot-controls');if(plotControls)plotControls.replaceChildren();
  const generating=(busy||fullRun)&&completedRevision!==revision&&!fitRunning;
  let d=data?.interferometry;
  if(generating){const p=document.createElement('p');p.className='caption';p.setAttribute('role','status');p.textContent='Generating results… Propagating optics, generating images and extracting visibilities.';panel.append(p);return;}
  if(!d?.available){const p=document.createElement('p');p.className='caption';p.textContent=d?.message||'Run the simulator.';panel.append(p);return;}
  const usingCalibration=!!(useInternalCalibration&&d.calibrated);
  if(d.calibrated){const control=document.createElement('label');const checkbox=document.createElement('input');checkbox.type='checkbox';checkbox.checked=useInternalCalibration;checkbox.onchange=()=>{useInternalCalibration=checkbox.checked;renderInterferometry();};control.append(checkbox,document.createTextNode(' Show instrument-calibrated recovery (untick for differential-only)'));(plotControls||panel).append(control);if(usingCalibration){const cal=d.calibrated;d={...d,differential:{...d.differential,measured:cal.measured},uncertainty:cal.uncertainty,instrument_prediction:cal.instrument_prediction,benchmark:{...d.benchmark,fit:null}};const note=document.createElement('p');note.className='caption';note.textContent=`${cal.summary.mode==='mueller'?'Uniform Mueller':'Experimental baseline-dependent'} calibration · ${cal.summary.excluded_baselines} ill-conditioned baselines · I/Q/U flux = ${cal.recovered_flux_stokes.map(v=>v.toPrecision(4)).join(' / ')}. Calibration exposures noiseless; input V = 0.`;panel.append(note);}}
  const tools=document.createElement('div');tools.className='interferometry-tools';
  const label=document.createElement('label');label.textContent='Calibration ';const select=document.createElement('select');
  for(const [v,t]of [['single','Single'],['double','Double'],['triple','Triple']])select.add(new Option(t,v));
  select.value=interferometryMode;select.onchange=()=>{interferometryMode=select.value;renderInterferometry();};label.append(select);if(!usingCalibration)tools.append(label);
  (plotControls||panel).append(tools);
  const axisLabel=document.createElement('label');const axis=document.createElement('input');axis.type='checkbox';axis.checked=visibilityLog;axis.onchange=()=>{visibilityLog=axis.checked;renderInterferometry();};axisLabel.append(axis,document.createTextNode(' Log visibility ratio'));tools.append(axisLabel);
  const legend=document.createElement('fieldset');legend.className='observable-legend marker-legend';legend.innerHTML='<legend>Plot legend · tick to show</legend>';
  for(const [name,symbol,checked,update,available,description] of [
    ['Input truth','○',showPredictions,v=>showPredictions=v,true,'Fourier transform of the pixelized input source'],
    ['Measured markers','×',showMeasured,v=>showMeasured=v,true,'Extracted measurements; independent of error-bar visibility'],
    ['Analytic VIRGIL','◇',showAnalytic,v=>showAnalytic=v,!!d.benchmark?.analytic,'Continuous source-model prediction'],
    ['Instrument prediction','+',showInstrument,v=>showInstrument=v,!!d.instrument_prediction,'Noiseless prediction through the configured instrument'],
    ['MAP fit','□',showFit,v=>showFit=v,!!d.benchmark?.fit,'Best-fit source prediction; available after fitting'],
    ['1σ error bars','↕',showErrors,v=>showErrors=v,!!d.uncertainty,'Uncertainty on the mean; can remain visible with measured markers hidden']
  ]){const lab=document.createElement('label'),input=document.createElement('input'),mark=document.createElement('span');input.type='checkbox';input.checked=available&&checked;input.disabled=!available;input.setAttribute('aria-label',name);input.onchange=()=>{update(input.checked);renderInterferometry();};mark.className='legend-symbol';mark.textContent=symbol;if(name==='Analytic VIRGIL')mark.style.color='var(--analytic)';if(name==='Instrument prediction')mark.style.color='var(--prediction)';if(name==='MAP fit')mark.style.color='var(--model)';mark.setAttribute('aria-hidden','true');lab.title=available?description:description+' (not available in this view)';lab.classList.toggle('unavailable',!available);lab.append(input,mark,document.createTextNode(name));legend.append(lab);}
  const legendNote=document.createElement('p');legendNote.className='caption';legendNote.textContent='Shape identifies the series. Measured/truth colour shows baseline length. Toggles apply to visibility, closure-phase and residual plots; hiding markers leaves error bars independent.';legend.append(legendNote);

  if(d.uncertainty){const note=document.createElement('p');note.className='caption';note.textContent=d.uncertainty.samples+' images per state · 1σ uncertainty on the mean. '+(data.image_stack?.evolving_atmosphere?'Atmospheric variation included.':'Atmosphere held fixed.')+' Systematic calibration errors are not included.';panel.append(note);}
  const convention=document.createElement('p');convention.className='caption';convention.textContent='Input truth / VIRGIL describe the source before the optics. Instrument prediction includes the configured optics and atmosphere, without detector noise; it is a forward-model check, not an independent calibration.';panel.append(convention);
  const coverageNote=document.createElement('p');coverageNote.className='caption';coverageNote.textContent='Crosses are valid measurements; circles can remain where a measurement is excluded. Closure phases require three valid baselines. Hover over a point or count for details.';panel.append(coverageNote);
  const longest=Math.max(...d.length_m),color=l=>`hsl(${265-225*l/longest} 80% ${document.documentElement.dataset.theme==='light'?35:64}%)`;
  const bar=document.createElement('div');bar.className='interferometry-colorbar';bar.innerHTML=`<span>Baseline length (m); closure plots use the longest triangle side</span><div style="height:8px;background:linear-gradient(to right,${Array.from({length:12},(_,k)=>color(longest*k/11)).join(',')})"></div><span>0 <span style="float:right">${longest.toFixed(2)} m</span></span>`;panel.append(bar);
  panel.append(legend);const grid=document.createElement('div');grid.className='interferometry-plots';panel.append(grid);
  const ns='http://www.w3.org/2000/svg';
  function el(tag,attrs={},text){const e=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;return e;}
  function chart(title,xlabel,ylabel,xmin,xmax,ymin,ymax,square=false){
    const wide=/^[QU] (differential |visibility residuals|closure phase residuals)/.test(title),width=wide?Math.max(440,grid.clientWidth):440;const box=document.createElement('div');box.className='interferometry-chart'+(wide?' wide-observable':'');box.style.order=title==='Q closure phase residuals'?7:title==='U closure phase residuals'?8:title==='Q visibility residuals'?5:title==='U visibility residuals'?6:title.startsWith('Q differential visibility')?1:title.startsWith('U differential visibility')?2:title.startsWith('Q differential closure')?3:4;const svg=el('svg',{viewBox:`0 0 ${width} 310`,role:'img','aria-label':title});box.append(svg);grid.append(box);
    const titleText=el('text',{x:width/2,y:18,'text-anchor':'middle',class:'plot-title'},title);svg.append(titleText);
    const left=square?105:108,right=square?335:width-20,top=48,bottom=265;
    const X=x=>left+(x-xmin)/(xmax-xmin)*(right-left),Y=y=>bottom-(y-ymin)/(ymax-ymin)*(bottom-top);
    for(let k=0;k<=4;k++){const x=xmin+(xmax-xmin)*k/4,y=ymin+(ymax-ymin)*k/4;
      svg.append(el('line',{x1:X(x),x2:X(x),y1:top,y2:bottom,class:'plot-grid'}),el('line',{x1:left,x2:right,y1:Y(y),y2:Y(y),class:'plot-grid'}));
      svg.append(el('text',{x:X(x),y:281,'text-anchor':'middle'},Number(x.toPrecision(3))),el('text',{x:left-7,y:Y(y)+4,'text-anchor':'end'},Number(y.toPrecision(3))));}
    svg.append(el('text',{x:(left+right)/2,y:304,'text-anchor':'middle'},xlabel),el('text',{transform:'translate(15 150) rotate(-90)','text-anchor':'middle'},ylabel));
    const predictions=el('g',{'data-layer':'predictions'}),measurements=el('g',{'data-layer':'measurements'});svg.append(predictions,measurements);
    return {statistic(chi2,n){titleText.textContent=title+` · reduced χ² = ${n?(chi2/n).toPrecision(3):'—'}`;if(width<650)titleText.style.fontSize='11px';svg.setAttribute('aria-label',titleText.textContent);svg.append(el('text',{x:width/2,y:35,'text-anchor':'middle',class:'plot-statistic'},`ν = ${n} · diagonal approximation`));},errorbar(x,low,high,color){if(![x,low,high].every(Number.isFinite))return;low=Math.max(ymin,low);high=Math.min(ymax,high);if(low>high)return;predictions.append(el('path',{d:`M${X(x)},${Y(low)}V${Y(high)}M${X(x)-5},${Y(low)}h10M${X(x)-5},${Y(high)}h10`,stroke:color,'stroke-width':2,opacity:.9,fill:'none'}));},coverage(valid,total,unit){if(valid===total)return;const caption=document.createElement('p');caption.className='caption measurement-coverage';caption.textContent=`Measurements: ${valid} / ${total} ${unit} · ${total-valid} excluded`;caption.title='Only numerically undefined ratios, non-finite values or undefined circular phase averages are omitted; no amplitude cutoff is applied. A closure phase requires all three baselines. Input predictions may still exist for excluded measurements.';box.append(caption);},point(x,y,color,tooltip,cross=false){if(cross===true&&!showMeasured)return;if(!Number.isFinite(x)||!Number.isFinite(y))return;const mark=cross==='plus'?el('path',{d:`M${X(x)-6},${Y(y)}h12M${X(x)},${Y(y)-6}v12`,stroke:color,'stroke-width':2}):cross==='square'?el('rect',{x:X(x)-6,y:Y(y)-6,width:12,height:12,fill:'none',stroke:color,'stroke-width':2}):cross==='diamond'?el('path',{d:`M${X(x)},${Y(y)-7}l7,7l-7,7l-7,-7z`,fill:'none',stroke:color,'stroke-width':1.8}):cross?el('path',{d:`M${X(x)-5},${Y(y)-5}l10,10m-10,0l10,-10`,stroke:color,'stroke-width':2.5,'stroke-linecap':'round'}):el('circle',{cx:X(x),cy:Y(y),r:5,fill:'none',stroke:color,'stroke-width':2});mark.append(el('title',{},tooltip));(cross===true?measurements:predictions).append(mark);}};
  }
  const differentialTitle=document.createElement('h3');differentialTitle.textContent='Differential Q/U · polarization diagnostics';panel.insertBefore(differentialTitle,bar);
  const tier=usingCalibration?2:{single:0,double:1,triple:2}[interferometryMode],m=d.differential.measured,t=d.differential.truth;
  const az=d.uv_mlambda.map(([u,v])=>(Math.atan2(v,u)*180/Math.PI+180)%180);
  const all=[...m.ratio[tier].flat(),...t.ratio[tier].flat(),...(d.instrument_prediction?.ratio[tier]?.flat()||[]),...(d.benchmark?.analytic?.ratio[tier]?.flat()||[]),...(d.benchmark?.fit?.differential?.ratio[tier]?.flat()||[])].filter(v=>Number.isFinite(v)&&v>0);const V=v=>visibilityLog?Math.log10(v):v;
  const spread=Math.max(.005,...all.map(v=>Math.abs(V(v)-(visibilityLog?0:1))))*1.12;
  for(let q=0;q<2;q++){
    const name=['Q','U'][q],p=chart(name+' differential visibility','Baseline azimuth (deg)',visibilityLog?'log₁₀(V+ / V−)':'V+ / V−',0,180,visibilityLog?-spread:Math.max(0,1-spread),visibilityLog?spread:1+spread);
    p.coverage(m.ratio[tier][q].filter((v,k)=>!m.flags[tier][q][k]&&Number.isFinite(V(v))).length,d.length_m.length,'baselines');
    d.length_m.forEach((length,k)=>{const info=`${name} · holes ${d.pairs[k].join('–')} · ${length.toFixed(3)} m · ${az[k].toFixed(2)}°`;
      if(showPredictions)p.point(az[k],V(t.ratio[tier][q][k]),color(length),info+' · truth '+t.ratio[tier][q][k].toPrecision(5));
      if(showAnalytic&&d.benchmark?.analytic){const value=d.benchmark.analytic.ratio[tier][q][k];p.point(az[k],V(value),'var(--analytic)','Continuous VIRGIL input prediction '+value.toPrecision(5),'diamond');}
      if(showFit&&d.benchmark?.fit){const value=d.benchmark.fit.differential.ratio[tier][q][k];p.point(az[k],V(value),'var(--model)','Best-fit model · V+/V− = '+value.toPrecision(5),'square');}
      if(showInstrument&&d.instrument_prediction)p.point(az[k],V(d.instrument_prediction.ratio[tier][q][k]),'var(--prediction)','Noiseless instrument prediction','plus');
      if(showErrors&&d.uncertainty&&!m.flags[tier][q][k]){const sigma=d.uncertainty.log_ratio_sigma[tier][q][k],value=m.ratio[tier][q][k];p.errorbar(az[k],V(value*Math.exp(-sigma)),V(value*Math.exp(sigma)),color(length));}
      if(!m.flags[tier][q][k])p.point(az[k],V(m.ratio[tier][q][k]),color(length),info+' · recovered '+m.ratio[tier][q][k].toPrecision(5),true);
    });
  }
  const cpAll=[...m.cp_deg[tier].flat(),...t.cp_deg[tier].flat(),...(d.instrument_prediction?.cp_deg[tier]?.flat()||[]),...(d.benchmark?.analytic?.cp_deg[tier]?.flat()||[]),...(d.benchmark?.fit?.differential?.cp_deg[tier]?.flat()||[])].filter(Number.isFinite),cpRange=Math.min(180,Math.max(.1,...cpAll.map(Math.abs))*1.12);
  for(let q=0;q<2;q++){
    const name=['Q','U'][q],p=chart(name+' differential closure phase','Longest triangle baseline (m)','ΔCP (degrees)',0,longest*1.08,-cpRange,cpRange);
    p.coverage(m.cp_deg[tier][q].filter((v,k)=>!m.closure_flags[tier][q][k]&&Number.isFinite(v)).length,d.triangles.length,'triangles');
    d.triangles.forEach((tri,k)=>{const length=Math.max(...tri.map(j=>d.length_m[j])),holes=[...new Set(tri.flatMap(j=>d.pairs[j]))].sort((a,b)=>a-b).join('–');
      if(showPredictions)p.point(length,t.cp_deg[tier][q][k],color(length),`${name} · triangle ${holes} · truth ${t.cp_deg[tier][q][k].toFixed(4)}°`);
      if(showFit&&d.benchmark?.fit)p.point(length,d.benchmark.fit.differential.cp_deg[tier][q][k],'var(--model)','Best-fit CP prediction','square');
      if(showAnalytic&&d.benchmark?.analytic)p.point(length,d.benchmark.analytic.cp_deg[tier][q][k],'var(--analytic)','Continuous VIRGIL source closure phase','diamond');
      if(showInstrument&&d.instrument_prediction)p.point(length,d.instrument_prediction.cp_deg[tier][q][k],'var(--prediction)','Noiseless instrument closure phase','plus');
      if(showErrors&&d.uncertainty&&!m.closure_flags[tier][q][k]){const sigma=d.uncertainty.cp_sigma_deg[tier][q][k],value=m.cp_deg[tier][q][k];for(const offset of [-360,0,360])p.errorbar(length,value+offset-sigma,value+offset+sigma,color(length));}
      if(!m.closure_flags[tier][q][k])p.point(length,m.cp_deg[tier][q][k],color(length),`${name} · triangle ${holes} · recovered ${m.cp_deg[tier][q][k].toFixed(4)}°`,true);
    });
  }
  const references={analytic:{label:'Analytic VIRGIL source',values:d.benchmark?.analytic},truth:{label:'Pixelized input truth',values:t},instrument:{label:'Noiseless instrument',values:d.instrument_prediction}};
  if(!references[residualReference]?.values)residualReference='truth';
  const refControl=document.createElement('label');refControl.textContent='Residual reference ';const refSelect=document.createElement('select');refSelect.setAttribute('aria-label','Residual reference');
  for(const [key,ref]of Object.entries(references))if(ref.values)refSelect.add(new Option(ref.label,key));
  refSelect.value=residualReference;refSelect.onchange=()=>{residualReference=refSelect.value;renderInterferometry();};refControl.append(refSelect);tools.append(refControl);
  const reference=references[residualReference],ref=reference.values;
  const residual=m.ratio[tier].map((row,q)=>row.map((v,k)=>m.flags[tier][q][k]?NaN:v-ref.ratio[tier][q][k]));
  const statistics=[];
  for(let q=0;q<2;q++){
    const bounds=residual[q].map((v,k)=>{const sigma=d.uncertainty?.log_ratio_sigma[tier][q][k],value=m.ratio[tier][q][k],base=ref.ratio[tier][q][k];return Number.isFinite(sigma)&&sigma>=0?[value*Math.exp(-sigma)-base,value*Math.exp(sigma)-base]:[v,v];});
    const range=Math.max(1e-6,...bounds.flat().filter(Number.isFinite).map(Math.abs))*1.12;
    const rp=chart(['Q','U'][q]+' visibility residuals','Baseline azimuth (deg)','Measured − reference',0,180,-range,range);
    let chi2=0,n=0;
    residual[q].forEach((v,k)=>{if(!Number.isFinite(v))return;const sigma=d.uncertainty?.log_ratio_sigma[tier][q][k],value=m.ratio[tier][q][k],base=ref.ratio[tier][q][k];
      if(showErrors&&Number.isFinite(sigma))rp.errorbar(az[k],...bounds[k],color(d.length_m[k]));rp.point(az[k],v,color(d.length_m[k]),`${['Q','U'][q]} · holes ${d.pairs[k].join('–')} · residual ${v.toPrecision(5)}`,true);
      if(Number.isFinite(sigma)&&sigma>0&&value>0&&base>0){chi2+=(Math.log(value/base)/sigma)**2;n++;}
    });
    rp.statistic(chi2,n);
    statistics.push(`${['Q','U'][q]} visibility: χ²ν = ${n?(chi2/n).toPrecision(4):'unavailable'} (ν = ${n})`);
  }
  for(let q=0;q<2;q++){
    const name=['Q','U'][q];
    const cpResidual=m.cp_deg[tier][q].map((value,k)=>m.closure_flags[tier][q][k]?NaN:((value-ref.cp_deg[tier][q][k]+540)%360+360)%360-180);
    const extent=cpResidual.map((value,k)=>{const sigma=d.uncertainty?.cp_sigma_deg[tier][q][k];return Number.isFinite(value)?Math.abs(value)+(Number.isFinite(sigma)&&sigma>=0?sigma:0):0;});
    const range=Math.min(180,Math.max(.001,...extent)*1.12);
    const plot=chart(name+' closure phase residuals','Longest triangle baseline (m)','Measured − reference (deg)',0,longest*1.08,-range,range);
    let chi2=0,n=0;
    d.triangles.forEach((tri,k)=>{
      const value=cpResidual[k];if(!Number.isFinite(value))return;
      const length=Math.max(...tri.map(j=>d.length_m[j])),sigma=d.uncertainty?.cp_sigma_deg[tier][q][k];
      if(showErrors&&Number.isFinite(sigma)&&sigma>=0)for(const offset of [-360,0,360])plot.errorbar(length,value+offset-sigma,value+offset+sigma,color(length));
      if(Number.isFinite(sigma)&&sigma>0){chi2+=(value/sigma)**2;n++;}
      plot.point(length,value,color(length),`${name} · triangle ${k+1} · wrapped residual ${value.toPrecision(5)}°`,true);
    });
    plot.statistic(chi2,n);
    statistics.push(`${name} closure phase: χ²ν = ${n?(chi2/n).toPrecision(4):'unavailable'} (ν = ${n})`);
  }
  const chiNote=document.createElement('p');chiNote.className='caption';chiNote.textContent=`Reduced χ² (diagonal approximation), against ${reference.label}: Visibility uses log-ratio residuals; closure phase uses wrapped angular residuals, each divided by its 1σ error. ν = included baselines or triangles, with zero fitted parameters for these fixed references. Baseline and triangle correlations are ignored; these are diagonal diagnostics, not independent-data goodness-of-fit tests. Zero/undefined errors are omitted; at least two images with nonzero scatter are needed.`;panel.append(chiNote);
  const rms=a=>{a=a.filter(Number.isFinite);return a.length?Math.sqrt(a.reduce((s,v)=>s+v*v,0)/a.length).toPrecision(3):'—';};
  const note=document.createElement('p');note.className='caption';
  note.textContent=['Q','U'].map((name,q)=>{const cp=m.cp_deg[tier][q].map((v,k)=>m.closure_flags[tier][q][k]?NaN:((v-ref.cp_deg[tier][q][k]+540)%360-180));return `${name}: visibility RMS ${rms(residual[q])}, CP RMS ${rms(cp)}°, flagged ${m.flags[tier][q].filter(Boolean).length} baselines / ${m.closure_flags[tier][q].filter(Boolean).length} triangles`;}).join(' · ');panel.append(note);
  const methods=document.createElement('details');methods.className='analysis-methods';methods.innerHTML='<summary>Method & fit details</summary>';
  const detail=document.createElement('p');detail.className='caption';detail.innerHTML='Azimuth is measured from detector +x toward +y, modulo 180°; sky orientation is not calibrated. A symmetric source can have zero/180° individual closure phases and zero differential CP despite strong visibility modulation. Use the VIRGIL polarized binary to test asymmetry. Triangle CPs are correlated; their longest baseline is only a plotting coordinate. Circles and crosses share baseline-length colours; no curve is fitted through different baseline lengths. <a href="https://arxiv.org/pdf/1405.7426" target="_blank" rel="noopener">Visibility convention: Norris et al. 2015, Figs. 4 & 7</a>.';methods.append(detail);
  if(d.uncertainty){const note=document.createElement('p');note.className='caption';note.textContent=d.uncertainty.method;methods.append(note);}
  if(d.benchmark){
    const info=document.createElement('p');info.className='caption';info.textContent='VIRGIL 0.4.1 supplies the brightness components. This simulator assigns their Stokes weights; ring/arc benchmarks are overlapping Gaussian mixtures with tangential polarization. Input circles use the sampled source; fits include the same ideal PSF and finite detector. Magenta diamonds evaluate the continuous VIRGIL source at each baseline, form the two polarized-channel normalized visibility amplitudes, then apply the selected difference/ratio sequence. They do not include PSF convolution, source pixelization or finite detector cropping; Squares show finite-detector best-fit predictions. Ratio plots default to a linear scale about unity; the log option is useful near visibility nulls. All finite measurements are shown, including near-null ratios; these can have large or non-Gaussian uncertainties.';methods.append(info);
    if(data.settings.source_kind?.includes('binary')){const sampling=document.createElement('p');sampling.className='caption';sampling.textContent=`Binary component σ = 0.15 λ/D = ${(0.15/data.dx).toFixed(2)} pixels. ${data.dx>.05?'Coarse sampling: reduce detector pixel scale to 0.05 λ/D or below and increase detector pixels to preserve the field. Zoom shows actual samples, not additional resolution.':'The preview shows actual source samples.'}`;methods.append(sampling);}
    const reconstruction=document.createElement('section');reconstruction.id='polarimetric-reconstruction';
    const title=document.createElement('h2');title.textContent='Polarimetric image reconstruction';reconstruction.append(title);
    const fitTools=document.createElement('div');fitTools.className='source-view-controls';
    const fitButton=document.createElement('button');fitButton.type='button';fitButton.className='fit-source-button';fitButton.textContent=fitRunning?'Fitting source…':d.benchmark.fit?'Refit VIRGIL source':'Fit VIRGIL source';fitButton.disabled=fitRunning||usingCalibration;if(usingCalibration)fitButton.title='Existing fit uses uncorrected camera frames. Switch to differential-only to use it.';fitButton.onclick=fitBenchmark;fitTools.append(fitButton);
    const status=document.createElement('span');status.className='caption';status.setAttribute('role','status');status.textContent=usingCalibration?'Source fitting currently uses differential-only data; untick calibrated recovery to fit.':fitError|| (fitRunning?'Searching source models and reconstructing I, Q and U…':d.benchmark.fit?'Fit complete':'Fit the current camera measurements to reconstruct I, Q and U.');fitTools.append(status);reconstruction.append(fitTools);
    const fitSettings=document.createElement('details');fitSettings.innerHTML='<summary>Fit settings</summary>';const fitFields=document.createElement('div');fitFields.className='source-view-controls';fitSettings.append(fitFields);
    for(const [key,label,value] of [['fit_sigma_v2','V² error scale',.01],['fit_sigma_cp_deg','Closure-phase error scale (°)',1]]){
      const lab=document.createElement('label');lab.textContent=label;const inp=document.createElement('input');inp.type='number';inp.min='.000001';inp.step='any';inp.value=state[key]??value;inp.setAttribute('aria-label',label);inp.onchange=()=>{if(inp.validity.valid){state[key]=+inp.value;delete data.interferometry.benchmark.fit;renderInterferometry();}};lab.append(inp);fitFields.append(lab);
    }
    reconstruction.append(fitSettings);
    const modelNote=document.createElement('p');modelNote.className='caption';modelNote.textContent='Parametric VIRGIL fit · selected source family · ideal-optics forward model.';reconstruction.append(modelNote);
    panel.append(reconstruction);
    const fit=d.benchmark.fit;
    if(fit){
      const stats=document.createElement('p');stats.className='caption';stats.textContent=`${fit.success?(fit.objective_rms<1e-4?'Good ideal-model agreement':'Converged, but model mismatch remains'):'Optimizer did not converge'} · objective RMS ${fit.objective_rms.toPrecision(4)} (likelihood-scaled) · ${fit.starts} starting points · `+Object.entries(fit.parameters).map(([k,v])=>`${k}: ${v.toPrecision(5)}`).join(' · ');reconstruction.append(stats);
      reconstruction.append(sourceViewControls());const imgs=document.createElement('div');imgs.className='benchmark-fit-images';const si=Math.max(max(data.source[0]),max(fit.stokes[0])),sp=Math.max(maxabs(data.source.slice(1)),maxabs(fit.stokes.slice(1)),1e-20);
      for(const [label,arrays]of [['Input',data.source],['MAP',fit.stokes]])for(let k=0;k<3;k++)imgs.append(sourceFigure(label+' '+['I','Q','U'][k],arrays[k],k?sp:si,k>0));reconstruction.append(imgs);
      const residualTitle=document.createElement('h3');residualTitle.textContent='MAP − input truth · source residuals';reconstruction.append(residualTitle);
      const residualMaps=document.createElement('div');residualMaps.className='benchmark-fit-images';const resI=Math.max(maxabs(fit.source_residual[0]),1e-20),resP=Math.max(maxabs(fit.source_residual.slice(1)),1e-20);
      fit.source_residual.forEach((a,k)=>residualMaps.append(sourceFigure('Δ'+['I','Q','U'][k],a,k?resP:resI,true)));reconstruction.append(residualMaps,colorbar('I residual · flux / pixel',resI,true),colorbar('Q/U residual · flux / pixel',resP,true));
      const residualHeading=document.createElement('h3');residualHeading.textContent='Measured − MAP · observable residuals';reconstruction.append(residualHeading);
      const residualGrid=document.createElement('div');residualGrid.className='interferometry-plots';reconstruction.append(residualGrid);
      for(const quantity of ['ratio','cp'])for(let q=0;q<2;q++){
        const values=quantity==='ratio'?fit.ratio_residual[tier][q]:fit.cp_residual_deg[tier][q];
        const range=Math.max(quantity==='ratio'?1e-6:1e-4,...values.filter(Number.isFinite).map(Math.abs))*1.1;
        const plot=chart(['Q','U'][q]+' '+(quantity==='ratio'?'ratio residual':'CP residual'),quantity==='ratio'?'Baseline azimuth (deg)':'Longest triangle baseline (m)',quantity==='ratio'?'Measured − MAP':'Measured − MAP (degrees)',0,quantity==='ratio'?180:longest*1.08,-range,range);
        residualGrid.append(grid.lastElementChild);
        values.forEach((v,k)=>{const flags=quantity==='ratio'?m.flags[tier][q]:m.closure_flags[tier][q];if(flags[k])return;const length=quantity==='ratio'?d.length_m[k]:Math.max(...d.triangles[k].map(j=>d.length_m[j]));plot.point(quantity==='ratio'?az[k]:length,v,color(length),'Measured − MAP: '+v,true);});
      }
      const assumptions=document.createElement('p');assumptions.className='caption';assumptions.textContent=`MAP likelihood: V² σ=${fit.map.sigma_v2}, CP scale=${fit.map.sigma_cp_deg}°. V² residual RMS=${fit.map.v2_rms.toExponential(3)}, CP residual RMS=${fit.map.cp_rms_deg.toExponential(3)}°. Uniform prior bounds: `+Object.entries(fit.map.prior_bounds).map(([k,v])=>`${k} [${v.join(', ')}]`).join(' · ');methods.append(assumptions);
      const caution=document.createElement('p');caution.className='caption';caution.textContent=fit.engine+'. '+fit.note;methods.append(caution);
    }else{
      const preview=document.createElement('div');preview.className='benchmark-fit-images';
      for(let k=0;k<3;k++){const cell=document.createElement('div');cell.className='reconstruction-placeholder';cell.textContent=['I','Q','U'][k]+' reconstruction';preview.append(cell);}reconstruction.append(preview);
    }
  }
  const limits=document.createElement('p');limits.className='caption';limits.textContent='Direct DFT of each read → DC-normalized visibility → camera ratios / closure differences → FLC → HWP. Phase states are sign-aligned and circularly averaged, with antipodal pairs flagged. The ratios themselves use no point reference; no user amplitude cutoff is applied. Finite detector fields and non-ideal optics remain sources of error. Each image is extracted before combining log ratios and circular closure phases. Error bars estimate uncertainty on the mean from image-to-image scatter; at least two images are required. No ensemble power/bispectrum bias correction. Fit likelihood scales remain user-specified.';methods.append(limits);panel.append(methods);
}

async function fitBenchmark(){
  if(busy)return;busy=true;fitRunning=true;fitError='';const rev=revision;renderInterferometry();$('status').textContent='Searching multiple VIRGIL source models · this can take about a minute…';
  try{const res=await fetch('/api/extract',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({job:pipelineJob,_fit:true})});const r=await res.json();if(!res.ok)throw Error(r.error);if(rev===revision){data=restoreMasks(r);$('status').textContent='VIRGIL fit complete';}}
  catch(e){fitError='Fit failed: '+e.message;$('status').textContent=fitError;}
  finally{busy=false;fitRunning=false;if(rev===revision)render();else $('status').textContent='Settings changed · run steps 1–3 again.';}
}
