import json
import numpy as np
import anndata as ad
import scvi

import framework


rows = framework.unit_tests()
print(json.dumps(rows, indent=2))
assert all(row["status"] == "PASS" for row in rows)

rng = np.random.default_rng(7)
adata = ad.AnnData(X=rng.poisson(1.0, (24, 20)))
scvi.model.SCVI.setup_anndata(adata)
model = scvi.model.SCVI(adata, n_latent=4, n_hidden=8, n_layers=1, gene_likelihood="nb")
model.train(
    max_epochs=1,
    batch_size=8,
    accelerator="cpu",
    devices=1,
    enable_progress_bar=False,
    logger=False,
    enable_checkpointing=False,
)
latent = model.get_latent_representation()
print({"tiny_scvi_latent_shape": latent.shape})
assert latent.shape == (24, 4)

query = ad.AnnData(X=rng.poisson(1.0, (7, 20)))
query.var_names = adata.var_names.copy()
query_latent = model.get_latent_representation(adata=query)
print({"frozen_encoder_query_shape": query_latent.shape})
assert query_latent.shape == (7, 4)
