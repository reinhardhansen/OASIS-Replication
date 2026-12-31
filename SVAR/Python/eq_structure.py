# eq_structure.py: studentized structural equations W = A'Λσ (OASIS: C^{-1/2}; Cholesky: L_C^{-1}).
# Per equation, kappa (κ) = second-largest / largest absolute coefficient. Cholesky stats exclude the
# first equation (kappa = 0 by construction). Reports min/median/max of kappa per specification.
import json,os,re,numpy as np
nb=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","Julia","SVARidentification.ipynb")))
def parse_mat(s):
    s=re.sub(r'#.*','',s); rows=[r.strip() for r in s.split(';') if r.strip()]
    return np.array([[float(v) for v in re.split(r'[\s,]+',r) if v] for r in rows])
base={13:"B86",16:"B86-b",19:"S95",22:"LSZ96",43:"CEE99",46:"CEE05",49:"BL09",61:"BP02",65:"BP02-b",68:"RZ11",71:"FG16",74:"FG16-b",79:"B09",82:"CCG14",85:"BB17",88:"BO23",93:"GZ12",96:"FGMS24",101:"LS04",104:"LP18",107:"LP18-b",112:"FGKV25",119:"EI95",122:"DP05",126:"FHT25"}
CELLS={(i+2 if i>=43 else i):nm for i,nm in base.items()}
_first=next(i for i,c in enumerate(nb['cells']) if 'Bernanke (1986) [Trend Level]' in ''.join(c['source']))+1
CELLS={i+_first-13:nm for i,nm in CELLS.items()}
def kappa(W,skip_first=False):
    a=np.abs(W); srt=np.sort(a,axis=1); r=srt[:,-2]/srt[:,-1]
    ownmax=np.all(np.diag(a)==a.max(axis=1))
    if skip_first: r=r[1:]
    return r,ownmax
out={}
for i,name in CELLS.items():
    src=''.join(nb['cells'][i]['source']); m=re.search(r'(?:Σ|Sigma|C)\s*=\s*\[(.*?)\]',src,re.S)
    S=parse_mat(m.group(1)); sd=np.sqrt(np.diag(S)); C=S/np.outer(sd,sd)
    w,V=np.linalg.eigh(C); Wo=(V/np.sqrt(w))@V.T; Wc=np.linalg.inv(np.linalg.cholesky(C))
    ro,oo=kappa(Wo); rc,oc=kappa(Wc,skip_first=True)
    out[name]=(C.shape[0],ro.min(),np.median(ro),ro.max(),oo,rc.min(),np.median(rc),rc.max(),oc)
    print(f"{name:8s} {C.shape[0]:>2} | OASIS {ro.min():.2f} {np.median(ro):.2f} {ro.max():.2f} {'' if oo else '*'} | Chol {rc.min():.2f} {np.median(rc):.2f} {rc.max():.2f} {'' if oc else '*'}")
print("* = in some equation the largest coefficient is not the own innovation")
json.dump({k:[float(x) if not isinstance(x,(bool,np.bool_)) else bool(x) for x in v] for k,v in out.items()},open("eqstats.json","w"))
