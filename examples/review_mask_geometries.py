"""Source-based pupil review only: no optical propagation or injection recovery."""
from pathlib import Path
import json
import re
import hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from scipy.ndimage import label, center_of_mass

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference/geometry_audit"
OUT = ROOT / "outputs/geometry_review"
OUT.mkdir(parents=True, exist_ok=True)
BN = "7925aa040d1c2dfd4930750287872c7403de7e84"
bnbase = f"https://github.com/bdawg/MaskingPipelineBN/blob/{BN}/masking/templates/vampires/"
official = "https://www.naoj.org/Projects/SCEXAO/scexaoWEB/030openuse.web/040vampires.web/indexm.html"
jwstsource = "https://github.com/spacetelescope/jwst/blob/1.12.5/jwst/ami/mask_definitions.py"
spheresource = "https://www.eso.org/sci/libraries/SPIE2016/9907-102.pdf"
manual = "https://www.eso.org/sci/facilities/paranal/instruments/sphere/doc/VLT-MAN-SPH-14690-0430_P104.pdf"
catalog = []
for name, diameter in [("7h", 1.), ("9h", .64), ("18h", .324), ("18hNudged", .324)]:
    source = REF / f"get_info_vamp{name}.script"
    code = source.read_text()
    # Lists are multiplied by 1e3 to become millimetres in IDL. Here retain metres.
    xy = np.array([[float(v) for v in re.search(rf"g_{axis}=\s*\[([^\]]+)\]", code)[1].split(",")] for axis in ("x", "y")]).T
    catalog.append(dict(id=f"vampires_{name}", title=f"VAMPIRES {name}", centers_m=xy.tolist(),
        hole_shape="circle", hole_diameter_m=diameter,
        frame="Native g_x/g_y lists before IDL g_x reflection and empirical rotation; not detector or sky axes.",
        centers_source=bnbase+source.name, size_source=official,
        status="Historical numeric geometry; current installation/orientation requires confirmation.",
        hole_size_note="Official current radii doubled. Applying SAM-18 radius to original 18h is a review assumption; historical diameter not independently established."))

design = np.array([[0,-2.64],[-2.2863100,0],[2.2863100,-1.3200001],
    [-2.2863100,1.3200001],[-1.1431500,1.98],[2.2863100,1.3200001],[1.1431500,1.98]])
# Reflect design V2, then +90 deg CCW, as in official STScI implementation.
detector = np.column_stack((-design[:,1], -design[:,0]))
catalog.append(dict(id="niriss",title="JWST / NIRISS AMI",centers_m=(design*np.array([-1,1])).tolist(),
    hole_shape="regular_hexagon",hole_flat_to_flat_m=.82,vertex_angle_deg=0.,
    hole_labels=["B4","C2","B5","B2","C1","B6","C6"],
    design_centers_m=design.tolist(), asbuilt_v2v3_centers_m=(design*np.array([-1,1])).tolist(),
    rotated_centers_m=detector.tolist(),
    frame="As-built primary V2/V3: design x reflected; flat-top hexagons per instrument paper Fig 8. Detector mapping kept separate.",
    centers_source=jwstsource,size_source="https://arxiv.org/abs/2210.17434",
    status="Published ideal as-built model, consistent with STScI v1.12.5. No observation-specific CRDS reference selected."))

for name, xy in {
    "IRDIS":[[-1.46,2.87],[1.46,2.87],[-2.92,.34],[-1.46,-.51],[-2.92,-1.35],[2.92,-1.35],[0,-3.04]],
    "IFS":[[-2.07,2.71],[.98,3.27],[-3.11,-.20],[-1.43,-.81],[-2.79,-1.96],[3.30,-.85],[.58,-3.17]],
    "ZIMPOL":[[3.06,1.50],[3.02,-1.60],[.41,3.09],[-.51,1.56],[-1.38,3.12],[-1.48,-3.07],[-3.22,.05]]
}.items():
    catalog.append(dict(id=f"sphere_{name.lower()}",title=f"SPHERE / {name}",centers_m=xy,
        hole_shape="circle",hole_diameter_m=1.,frame="July 2015 detector-projected coordinates, metres at primary.",
        centers_source=spheresource,size_source=manual,
        status="Published July 2015 coordinates; nominal 1 m diameter only, exact per-channel diameter unresolved.",
        hole_size_note="Manual p13 gives generic 1 m holes; not per-channel metrology. ZIMPOL earlier design literature gives 1.1 m; do not silently substitute."))

plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})
def pupil(ax, geom, extent=4.3, labels=True, color="#127d9e", linestyle="-", xy=None):
    xy = np.array(geom["centers_m"]) if xy is None else xy
    for i, (x,y) in enumerate(xy):
        kw = dict(facecolor=color,edgecolor=color,alpha=.65,lw=1.3,linestyle=linestyle)
        if geom["hole_shape"] == "circle":
            patch = Circle((x,y),geom["hole_diameter_m"]/2,**kw)
        else:
            angle=np.arange(6)*np.pi/3 + np.deg2rad(geom["vertex_angle_deg"])
            radius=geom["hole_flat_to_flat_m"]/np.sqrt(3)
            patch=Polygon(np.column_stack((x+radius*np.cos(angle),y+radius*np.sin(angle))),**kw)
        ax.add_patch(patch)
        if labels:
            ax.text(x,y,geom.get("hole_labels",list(range(1,len(xy)+1)))[i],ha="center",va="center",fontsize=8)
    ax.axhline(0,color=".8",lw=.6,zorder=-1);ax.axvline(0,color=".8",lw=.6,zorder=-1)
    ax.set(xlim=(-extent,extent),ylim=(-extent,extent),aspect="equal",xlabel="x [m]",ylabel="y [m]")
    ax.grid(alpha=.12)
def save(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=180,bbox_inches="tight")
    fig.savefig(OUT/(name+".svg"),bbox_inches="tight")
    plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(14,5.6))
fig.subplots_adjust(top=.74,wspace=.25,bottom=.12)
for ax,g in zip(axes,[catalog[0],catalog[1],catalog[3]]):
    pupil(ax,g)
    ax.set_title(g["title"]+"\n"+f"circular; d = {g['hole_diameter_m']:.3f} m")
fig.suptitle("VAMPIRES: archived numerical layouts consistent with the current pupil diagram\nNative source coordinates; numbering follows the lists; no detector rotation applied",fontsize=14,y=.98)
save(fig,"01_vampires_native")

fig,axes=plt.subplots(1,2,figsize=(11,5.5),layout="constrained")
g=catalog[4]
pupil(axes[0],g,3.5)
axes[0].set(xlabel="V2 [m]",ylabel="V3 [m]",title="As-built primary-mirror frame\nreflection of design V2")
pupil(axes[1],dict(g,vertex_angle_deg=30),3.5,xy=detector)
axes[1].set_title("Whole pupil rotated +90° for comparison\nHole shapes rotate with their centres")
fig.suptitle("NIRISS AMI: seven hexagons, 0.82 m flat-to-flat\nCircumradius = 0.82 / √3 m; orientation is part of the geometry",fontsize=14)
save(fig,"02_niriss_frames")

fig,axes=plt.subplots(1,3,figsize=(14,5.6))
fig.subplots_adjust(top=.74,wspace=.25,bottom=.12)
for ax,g in zip(axes,catalog[5:]):
    pupil(ax,g,linestyle="--")
    ax.set_title(g["title"]+"\n7 circles; nominal d = 1.0 m")
for xy in catalog[-1]["centers_m"]:
    axes[-1].add_patch(Circle(xy,.55,fill=False,color="#ce5815",lw=1))
axes[-1].set_title("SPHERE / ZIMPOL\n1.0 m nominal; orange = 1.1 m design")
fig.suptitle("SPHERE SAM: published July 2015 coordinates (Cheetham et al., Table 1)\nDashed hole edges: nominal sizes; orange: earlier ZIMPOL design specification",fontsize=14,y=.98)
save(fig,"03_sphere_channels")

fig,axes=plt.subplots(1,2,figsize=(11,5.5),layout="constrained")
for ax,a,b,title in [
    (axes[0],np.array(catalog[2]["centers_m"]),np.array(catalog[3]["centers_m"]),"VAMPIRES original → nudged 18-hole"),
    (axes[1],np.array(catalog[5]["centers_m"]),np.array(catalog[5]["centers_m"])*1.05,"SPHERE IRDIS: publication → AMICAL ×1.05")]:
    ax.scatter(*a.T,label="Source centres",color="#127d9e",s=36)
    ax.scatter(*b.T,label="Alternative centres",color="#ce5815",marker="x",s=36)
    for i in range(len(a)):
        ax.plot([a[i,0],b[i,0]],[a[i,1],b[i,1]],color=".45",lw=.8)
    ax.set(aspect="equal",xlim=(-4,4),ylim=(-4,4),xlabel="x [m]",ylabel="y [m]",title=title)
    ax.legend(fontsize=9);ax.grid(alpha=.2)
fig.suptitle("Geometry differences to preserve explicitly; neither is floating-point round-off",fontsize=14)
save(fig,"04_geometry_differences")

# Source-diagram comparison only. These digitised positions never become mask inputs.
# Extract enclosed white components, then compare pair-distance spectra independent of rotation/parity.
im=plt.imread(REF/"vampires_official_sams.png")[:,:,:3]
checks=[]
for panel,n in enumerate([7,9,18]):
    x0=[50,365,680][panel]; x1=[313,628,943][panel]
    crop=im[48:310,x0+1:x1]
    lab,num=label(np.min(crop,axis=2)>.9)
    areas=np.bincount(lab.ravel())
    indices=[i for i in range(1,num+1) if 35<areas[i]<1100]
    pix=np.array(center_of_mass(np.ones(lab.shape),lab,indices))
    pix=pix[np.linalg.norm(pix-np.array(crop.shape[:2])/2,axis=1)<128]
    assert len(pix)==n,(n,len(pix))
    # Plot axes extend ±3.96 m (7.92-m pupil); pixel calibration is approximate.
    pxy=np.column_stack((-(pix[:,1]+x0+1-(x0+x1)/2),178.5-(pix[:,0]+48)))/(263/7.92)
    def distances(q):
        return np.sort(np.linalg.norm(q[:,None]-q[None,:],axis=-1)[np.triu_indices(len(q),1)])
    targets=catalog[:2] if n<18 else catalog[2:4]
    for candidate in targets:
        if len(candidate["centers_m"])!=n:continue
        a=distances(np.array(candidate["centers_m"]));b=distances(pxy)
        scale=float(a@b/(a@a))
        checks.append(dict(mask=candidate["id"],diagram_fit_scale=scale,
            pair_distance_rms_m=float(np.sqrt(np.mean((scale*a-b)**2))),
            note="Digitised diagram check only; no coordinates inferred for simulation. Pair-distance spectrum is not a full registration."))

metrics=[]
for g in catalog:
    xy=np.array(g["centers_m"]); ds=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)[np.triu_indices(len(xy),1)]
    metrics.append(dict(id=g["id"],holes=len(xy),baselines=len(ds),min_baseline_m=float(ds.min()),max_baseline_m=float(ds.max())))
payload=dict(review_only=True,approved_for_injection=False,retrieved="2026-10-30",geometries=catalog,
             metrics=metrics,source_diagram_checks=checks)
(OUT/"geometries.json").write_text(json.dumps(payload,indent=2)+"\n")
(OUT/"source_checksums.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in REF.iterdir() if p.is_file()},indent=2)+"\n")
print(json.dumps(dict(metrics=metrics,diagram_checks=checks),indent=2))

# A compact, local review page keeps plots beside their source and limitations.
rows = "".join(f"<tr><td>{g['title']}</td><td>{m['holes']}</td><td>{m['baselines']}</td>"
    f"<td>{m['min_baseline_m']:.3f}–{m['max_baseline_m']:.3f}</td>"
    f"<td><a href='{g['centers_source']}'>centres</a> · <a href='{g['size_source']}'>size</a></td></tr>"
    for g,m in zip(catalog,metrics))
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>NRM geometry review — VAMPIRES, NIRISS, SPHERE</title>
<style>
body{font:17px/1.6 system-ui,sans-serif;color:#18323e;max-width:1150px;margin:40px auto;padding:0 24px;background:#fafcfd}
h1,h2{line-height:1.2}h2{margin-top:48px}a{color:#126787}
figure{margin:24px 0;background:white;padding:14px;border:1px solid #dbe4e7;border-radius:8px}
img{max-width:100%;height:auto}figcaption{font-size:15px;color:#425b66}
table{border-collapse:collapse;width:100%;background:white}th,td{padding:9px;text-align:left;border-bottom:1px solid #dbe4e7}
.status{padding:16px 20px;background:#fff3d8;border-left:4px solid #bb7a0c}
details{margin:16px 0}code{background:#e8eff2;padding:2px 4px}li{margin:7px 0}
</style>
<h1>NRM mask geometry review</h1>
<p>30 October 2026 · All dimensions are projected metres at the primary.
These are ideal hole geometries, with source conventions preserved separately from detector transforms.</p>
<p class="status"><b>Review only — no injection recoveries run.</b>
VAMPIRES and NIRISS have source-backed ideal geometries. SPHERE has published centres and nominal hole sizes;
exact per-channel aperture dimensions still need confirmation. Historical geometry is not an epoch-specific calibration.</p>
<h2>VAMPIRES: all three sparse masks</h2>
<p>The <a href="VAMPURL">official SCExAO page</a> explicitly labels <b>radii</b>:
0.500, 0.320 and 0.162 m. We therefore use circular-hole diameters of 1.000, 0.640 and 0.324 m.
Numeric centres come from <a href="BNURL">Barnaby Norris’s archived geometry scripts</a>.</p>
<figure><img src="01_vampires_native.png"><figcaption>Reconstructed directly from the numeric lists.
The scripts subsequently reflect x and apply empirical rotations; those detector-specific operations are not applied here.
Hole numbers preserve the archive's ordering. <a href="01_vampires_native.svg">Vector plot</a>.</figcaption></figure>
<figure><img src="../../reference/geometry_audit/vampires_official_sams.png"><figcaption>
Original SCExAO pupil figure. Its x axis increases to the left. Compare layouts allowing for coordinate parity and global rotation.
The circles are mask holes, not the complete telescope pupil model.
<a href="VAMPURL">Source page</a>.</figcaption></figure>
<p>As a cross-check, we measured white-hole centres in this figure and compared sorted pair distances
with the numerical lists. Best-scale distance RMS is about 0.002 m for SAM-7, SAM-9 and the nudged SAM-18,
versus 0.028 m for the original SAM-18. This is agreement at the diagram's resolution, not millimetre hardware metrology.
Image-derived positions are never used as simulation inputs.</p>
<p><b>Keep both 18-hole definitions.</b> The archive contains original and nudged lists.
The current diagram favours the nudged list; old data need their own mask identification.
AMICAL's g18 uses the original list with one hole commented out, leaving 17 active centres.
We have not treated that as the physical 18-hole mask. Applying today's 0.324 m diameter to the historical original
layout in the catalogue remains an explicit review assumption.</p>
<h2>JWST / NIRISS AMI</h2>
<p><a href="https://arxiv.org/abs/2210.17434">Sivaramakrishnan et al., Appendix A and Figure 8</a>
specify seven identical hexagons with 0.82 m flat-to-flat extent.
The <a href="JWSTURL">STScI geometry implementation</a> supplies the numeric centres, as-built labels and reflection.
The overview documentation rounds the size to 0.8 m; our plotted value is the explicit paper/code value.</p>
<figure><img src="02_niriss_frames.png"><figcaption>Left: as-built V2/V3 geometry matching the paper’s Figure 8.
Right: the same physical geometry rotated by 90 degrees, including each hexagon.
This right panel illustrates a coordinate transformation, not a validated detector mapping.
<a href="02_niriss_frames.svg">Vector plot</a>.</figcaption></figure>
<p>Hexagon vertices lie at radius 0.82/√3 ≈ 0.4734 m; 0.82 m is neither a radius nor a corner-to-corner diameter.
The as-built mask has C2 open and C5 closed. Design coordinates without the documented reflection describe the wrong handedness.
Baseline lengths span 1.320–5.280 m, consistent with the instrument paper.</p>
<details><summary>Original NIRISS pupil figure and implementation caveat</summary>
<img src="../../reference/geometry_audit/niriss_figure8.png">
<p>The archived numeric implementation is STScI jwst v1.12.5. The inspected newer implementation
reads dimensions/centres from an NRM calibration reference and retains the reflection/rotation operations.
No observation-specific CRDS reference has been selected or validated here.
Array-axis conventions must be checked when importing the pipeline’s rotated coordinates into our (x,y) model.</p></details>
<h2>SPHERE SAM: IRDIS, IFS and ZIMPOL</h2>
<p><a href="SPHEREURL">Cheetham et al. (2016), Table 1</a> provides three distinct centre tables.
They are projected onto each detector, measured in July 2015.
The paper explicitly says to check scale and rotation for each observing epoch.</p>
<figure><img src="03_sphere_channels.png"><figcaption>Centres are the published values without AMICAL's extra scale factor.
The <a href="MANUALURL">ESO manual, p.13</a> gives nominal 1 m circular holes.
Orange outlines show the 1.1 m ZIMPOL design stated in
<a href="https://www.eso.org/public/archives/messengers/pdfsm/messenger_0146.pdf">The Messenger 146, p.22, Figure 7</a>.
The latter is an earlier hardware description, not confirmation of the 2015 effective diameter.
<a href="03_sphere_channels.svg">Vector plot</a>.</figcaption></figure>
<p><b>Unresolved:</b> exact effective hole diameters for each channel, and how to reconcile the generic 1 m manual
description with the 1.1 m ZIMPOL design. These are explicitly nominal plots, not certified as-built SPHERE models.</p>
<details><summary>Original SPHERE table and pupil diagram</summary>
<img src="../../reference/geometry_audit/cheetham2016_page3.png"></details>
<h2>Differences that matter for cross-checking AMICAL</h2>
<figure><img src="04_geometry_differences.png"><figcaption>Left: archived original and nudged VAMPIRES
lists in their native coordinates (includes a global rotation).
Right: published IRDIS positions versus AMICAL's 1.05 multiplier.
This source comparison does not establish that the multiplier is incorrect for the data it was intended to fit.
<a href="04_geometry_differences.svg">Vector plot</a>.</figcaption></figure>
<p><a href="https://github.com/SAIL-Labs/AMICAL/blob/3cc75f51060192929d002defad53e0157445c7fd/src/amical/get_infos_obs.py">
AMICAL reference source</a>: keep the 17-hole subset, 18-hole geometry variant and SPHERE scaling separate from numerical precision tests.
The <a href="https://github.com/scexao-org/vampires_dpp/blob/7ecf95de87aa309b360f11975829483f057b8159/src/vampires_dpp/nrm/params.py">VAMPIRES reduction configuration's</a> <code>hole_diam=0.162</code> also matches the official <em>radius</em> numerically;
its extraction semantics must be checked before interpreting it as a physical diameter. This alone is not evidence of a reduction bug.</p>
<h2>Numeric catalogue and provenance</h2>
<table><tr><th>Mask</th><th>Holes</th><th>Baselines</th><th>Baseline range [m]</th><th>Sources</th></tr>ROWS</table>
<p><a href="geometries.json">Geometry arrays, conventions, qualifications and checks</a> ·
<a href="source_checksums.json">Local source SHA-256 checksums</a> ·
<a href="../../examples/review_mask_geometries.py">Reproduce plots</a></p>
<p>This review supersedes the arbitrary instrument-sized masks in the earlier injection-design gallery.
No extraction algorithm, pipeline model or calibration has been changed.</p>
</html>"""
for old,new in {"VAMPURL":official,"BNURL":bnbase,"JWSTURL":jwstsource,
                "SPHEREURL":spheresource,"MANUALURL":manual,"ROWS":rows}.items():
    html=html.replace(old,new)
(OUT/"index.html").write_text(html)
