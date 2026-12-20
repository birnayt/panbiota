"""Donor identifiers in a paired design denote groups regardless of storage type."""

import anndata as ad
import numpy as np
import pandas as pd

from panbiota import sc


def test_numeric_donor_labels_are_categorical_blocks_in_generated_design():
    obs = pd.DataFrame(
        {"donor": [101, 101, 800, 800, 3005, 3005], "treatment": ["ctrl", "stim"] * 3},
        index=[f"cell-{i}" for i in range(6)],
    )
    adata = ad.AnnData(np.zeros((len(obs), 1)), obs=obs)

    _, design, _ = sc._resolve_sample_design(
        adata, condition="treatment", donor="donor", sample_key=None, design=None,
    )
    assert design == "~ treatment + C(donor)"
    assert adata.obs["donor"].equals(obs["donor"])
