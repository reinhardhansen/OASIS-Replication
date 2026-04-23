### Computational Requirements and Reproducibility

The core **OASIS** identification results are computed via a symmetric inverse square root, which is computationally instantaneous for VARs of any standard dimension. 

#### Cholesky Permutation Search (`SVARidentification.ipynb`)
The comparative analysis involving Cholesky permutations requires more significant resources:

* **Permutation Search:** For the 14-variable SVAR from Fry-McKibbin et al. (2025), there are $14!$ (over 87 billion) possible variable orderings. Evaluating the average correlation $\bar{\rho}_c$ for every permutation takes several days on a standard desktop workstation.
* **Default Behavior:** To ensure exact reproducibility without an excessive computational burden, the replication script (`SVARidentification.ipynb`) defaults to:
    1.  Using a fixed pseudo-random seed (`MersenneTwister(2026)`) to evaluate a representative subset of $10^6$ permutations.
    2.  Loading the pre-computed globally optimal permutations from the serialized Julia data file `OASIS_FGKV25best.jld2` to reproduce Table 2 (Table \ref{tab:EmpiricalResults} in the text) instantaneously.
* **Executing the Full Search:** For researchers wishing to execute the complete search over all 87 billion permutations, the logic is retained in the script. Note that this requires a high-performance environment or several days of uptime.

#### Proxy-VAR SVAR-IV Replication (`ProxyVARreplication.ipynb`)
The newly added proxy-VAR replications are computationally lightweight and can be executed seamlessly on a standard machine:

* **Mertens and Ravn (2013):** The structural impact matrix reconstruction and economic multiplier calculations rely on direct algebraic operations and execute instantaneously.
* **Stock and Watson (2012):** This estimation calculates standard errors using a MATLAB-style wild bootstrap procedure. By default, the script executes $1000$ bootstrap iterations (`n_boot = 1000`), which completes in a matter of seconds. 
* **Data Requirements:** Reproducing the Stock and Watson (2012) results requires the accompanying dataset, which the script loads directly from the local path `SW2012DATA/SW2012DATA.xlsx`.
