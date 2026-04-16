from functools import partial

import anndata as ad
import flax.linen as nn
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import umap
from ott.solvers import utils as solver_utils
from scipy.sparse import csr_matrix
from sklearn.preprocessing import OneHotEncoder

import cellflow
import cellflow.preprocessing as cfpp


adata = cellflow.datasets.ineurons()

morphogens = ["FGF8", "XAV", "RA", "CHIR", "SHH", "BMP4"]
dataset_enc = OneHotEncoder()
dataset_enc.fit(np.array(morphogens).reshape(-1, 1))
condition_dict = {}
condition_keys = []

for mol in morphogens:
    mol_onehot = (
        dataset_enc.transform(np.array([mol]).reshape(-1, 1)).toarray().flatten()
    )
    concs = adata.obs[mol + "_conc"].unique()
    for conc in concs:
        cond_cells = adata.obs[mol + "_conc"] == conc
        cond_id = mol + "_" + str(conc)
        if cond_id in condition_keys:
            continue
        condition_keys.append(cond_id)
        adata.obs[cond_id] = cond_cells
        condition_dict[cond_id] = mol_onehot * np.log1p(float(conc))

adata.uns["conditions"] = condition_dict


exclude_combs = ["RA+BMP4", "RA+CHIR+BMP4"]
adata_train = adata[
    ~adata.obs["comb"].isin(exclude_combs)
]
adata_eval = adata[
    adata.obs["comb"].isin(exclude_combs)
]


cfpp.centered_pca(adata_train, n_comps=30, method="scanpy")
cfpp.project_pca(adata_eval, adata_train)

n_src_cells = 10000
n_samples = 1000
sample_rep = "X_pca"
samples = []
for i in range(n_src_cells):
    sample = adata_train.obsm[sample_rep][
        np.random.choice(adata_train.n_obs, n_samples), :
    ].mean(axis=0)
    samples.append(sample)
samples = np.array(samples)
samples_obs = pd.DataFrame(
    {col: 0.0 for col in [mol + "_conc" for mol in morphogens]},
    index=range(samples.shape[0]),
)
samples_obs["dataset"] = "CTRL"
samples_obs["media"] = "CTRL"
samples_obs["condition"] = "CTRL"
adata_ctrl = sc.AnnData(
    X=csr_matrix(np.zeros((samples.shape[0], adata_train.n_vars))), obs=samples_obs
)
adata_ctrl.obsm[sample_rep] = samples
adata_ctrl.var_names = adata_train.var_names
adata_train_full = ad.concat([adata_train, adata_ctrl], join="outer")
adata_train_full.obs["CTRL"] = adata_train_full.obs["dataset"] == "CTRL"
adata_ctrl.obs["CTRL"] = True
adata_train_full.uns, adata_eval.uns = adata.uns, adata.uns

adata_eval.obs["CTRL"] = adata_eval.obs["dataset"] == "CTRL"

## Load model

cf = cellflow.model.CellFlow.load(
    "model/"
)

## Predict
adata_ctrl.uns = adata.uns
obs_pred = adata_eval.obs.drop_duplicates("condition")

x_pred = cf.predict(
    adata_ctrl,
    sample_rep=sample_rep,
    covariate_data=obs_pred,
    condition_id_key="condition"
)


# Convert to AnnData object
adatas_pred = []
for condition in x_pred.keys():
    adata_pred = ad.AnnData(X=adata_ctrl.X)
    adata_pred.obs["comb"] = adata_eval.obs["comb"][
        adata_eval.obs["condition"] == condition
    ].values[0]
    adata_pred.obs["condition"] = condition
    adata_pred.obsm[sample_rep] = x_pred[condition]
    adatas_pred.append(adata_pred)

adata_pred = ad.concat(adatas_pred, join="outer")

adata_pred.write_h5ad("predictions.h5ad")

