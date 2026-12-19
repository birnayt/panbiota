"""Regression coverage for identifiers derived from paired sample metadata."""

import anndata as ad
import numpy as np
import pandas as pd

from panbiota import sc


def test_paired_sample_ids_keep_distinct_pairs_and_survive_row_reordering():
    pairs = [("X", "Z"), ("X", "Y__Z"), ("X__Y", "Z"), ("X__Y", "Y__Z")]
    obs = pd.DataFrame(pairs * 2, columns=["donor", "treatment"])
    obs.index = [f"cell-{i}" for i in range(len(obs))]
    adata = ad.AnnData(np.zeros((len(obs), 1)), obs=obs)
    shuffled = adata[[3, 0, 5, 6, 1, 7, 2, 4]].copy()

    for data in (adata, shuffled):
        sample, formula, contrast = sc._resolve_sample_design(
            data, condition="treatment", donor="donor", sample_key=None,
            design=None, auto_contrast=True,
        )
        assert (sample, formula, contrast) == ("panbiota_sample", "~ treatment + donor", "treatment")
        assert data.obs[sample].nunique() == len(pairs)
        assert data.obs.groupby(["donor", "treatment"])[sample].nunique().eq(1).all()

    pd.testing.assert_series_equal(adata.obs[sample], shuffled.obs[sample].reindex(adata.obs_names))


def test_paired_sample_ids_detect_a_collision_and_split_with_equal_cardinality():
    obs = pd.DataFrame({
        "donor": pd.Series([1, 1.0, "X", "X", "X__Y"], dtype=object),
        "treatment": ["Z", "Z", "Y__Z", "Z", "Z"],
    })
    obs.index = [f"cell-{i}" for i in range(len(obs))]
    adata = ad.AnnData(np.zeros((len(obs), 1)), obs=obs)
    shuffled = adata[[4, 1, 3, 0, 2]].copy()

    for data in (adata, shuffled):
        sample, _, _ = sc._resolve_sample_design(
            data, condition="treatment", donor="donor", sample_key=None, design=None,
        )
        ids = data.obs[sample].reindex(adata.obs_names)
        assert ids.nunique() == 4
        assert ids.iloc[0] == ids.iloc[1]
        assert ids.iloc[2] != ids.iloc[4]

    pd.testing.assert_series_equal(adata.obs[sample], shuffled.obs[sample].reindex(adata.obs_names))


def test_paired_sample_ids_keep_unambiguous_existing_ids():
    obs = pd.DataFrame(
        {"donor": ["D__A", "D__A", "D2", "D2"], "treatment": ["control", "stimulated"] * 2},
        index=[f"cell-{i}" for i in range(4)],
    )
    adata = ad.AnnData(np.zeros((len(obs), 1)), obs=obs)
    sample, _, _ = sc._resolve_sample_design(
        adata, condition="treatment", donor="donor", sample_key=None, design=None,
    )
    assert adata.obs[sample].tolist() == [
        "D__A__control", "D__A__stimulated", "D2__control", "D2__stimulated",
    ]
