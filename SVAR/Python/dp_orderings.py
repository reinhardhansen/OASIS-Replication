# Exact min/max of the average Cholesky correlation over all n! orderings,
# via a dynamic program over predecessor subsets: O(n 2^n).
# F_opt(S ∪ {j}) = opt_{j∉S} { F_opt(S) + sqrt(1 - C_{jS} C_SS^{-1} C_Sj) }.
import json, os, re, numpy as np
nb=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","Julia","SVARidentification.ipynb")))
def parse_mat(s):
    s=re.sub(r'#.*','',s)
    rows=[r.strip() for r in s.split(';') if r.strip()]
    return np.array([[float(v) for v in re.split(r'[\s,]+',r) if v] for r in rows])
# FGKV25: locate the cell by the matrix that follows the 'Fry-McKibbin' heading (already a correlation matrix)
hdr=[i for i,c in enumerate(nb['cells']) if c['cell_type']=='markdown' and 'Fry-Mc' in ''.join(c['source'])][0]
src=next(''.join(c['source']) for c in nb['cells'][hdr+1:] if c['cell_type']=='code' and re.search(r'(?:Σ|Sigma|C)\s*=\s*\[',''.join(c['source'])))
m=re.search(r'(?:Σ|Sigma|C)\s*=\s*\[(.*?)\]',src,re.S)
Sig=parse_mat(m.group(1))
sd=np.sqrt(np.diag(Sig)); C=Sig/np.outer(sd,sd); n=C.shape[0]
# increment: for shock j with predecessor set S, contribution sqrt(1 - q_{j,S})
def contrib(j,S):
    if not S: return 1.0
    S=list(S)
    x=np.linalg.solve(C[np.ix_(S,S)],C[S,j])
    return np.sqrt(max(0.0,1.0-C[j,S]@x))
import itertools
full=(1<<n)-1
Fmin=np.full(1<<n, np.inf); Fmax=np.full(1<<n,-np.inf)
Fmin[0]=0.0; Fmax[0]=0.0
# iterate subsets in increasing popcount order
order=sorted(range(1<<n), key=lambda m: bin(m).count('1'))
for mset in order:
    if mset==0: continue
    js=[j for j in range(n) if mset>>j & 1]
    best_lo=np.inf; best_hi=-np.inf
    for j in js:
        prev=mset & ~(1<<j)
        S=[k for k in range(n) if prev>>k & 1]
        c=contrib(j,S)
        if Fmin[prev]+c<best_lo: best_lo=Fmin[prev]+c
        if Fmax[prev]+c>best_hi: best_hi=Fmax[prev]+c
    Fmin[mset]=best_lo; Fmax[mset]=best_hi
print(f"exact min rho_bar_c = {Fmin[full]/n:.10f}")
print(f"exact max rho_bar_c = {Fmax[full]/n:.10f}")
print("note claims:          0.9163202123 / 0.9217342716")
