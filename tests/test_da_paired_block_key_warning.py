"""Regression tests for pb.da warnings when block_key duplicates auto-paired donor strata."""
from __future__ import annotations

import warnings
from types import SimpleNamespace
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import panbiota as pb


def _make_adata(
    *,
    paired: bool = True,
    donor_col: str = "donor",
    donor_values: list | None = None,
    cond_values: list | None = None,
    include_nested: bool = False,
) -> ad.AnnData:
    n_obs = len(cond_values) if cond_values is not None else 12
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(2.0, size=(n_obs, 4)).astype(np.float32))
    if donor_values is None:
        if paired:
            donor_values = [f"d{i % 3}" for i in range(n_obs)]
        else:
            donor_values = [f"d{i % 6}" for i in range(n_obs)]
    if cond_values is not None:
        conds = cond_values
    elif include_nested:
        # Biopsies nested in patients; condition constant within each biopsy.
        conds = ["A" if (i // 2) % 2 == 0 else "B" for i in range(n_obs)]
    elif paired:
        conds = ["A" if (i // 3) % 2 == 0 else "B" for i in range(n_obs)]
    else:
        conds = ["A" if (i % 6) < 3 else "B" for i in range(n_obs)]
    obs_data: dict[str, object] = {
        donor_col: donor_values,
        "condition": conds,
        "batch": ["b0" if i < n_obs // 2 else "b1" for i in range(n_obs)],
    }
    if include_nested:
        obs_data["patient"] = [f"p{i // 4}" for i in range(n_obs)]
        obs_data["biopsy"] = [f"b{i // 2}" for i in range(n_obs)]
    obs = pd.DataFrame(obs_data, index=[f"cell_{i}" for i in range(n_obs)])
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"G{j}" for j in range(4)]))
    adata.obsm["X_panbiota"] = rng.normal(size=(n_obs, 3)).astype(np.float32)
    return adata


def _fake_fulcrum(captured: dict, *, support_block_key: bool = True) -> SimpleNamespace:
    def _record_and_return(target, **kwargs):
        captured.clear()
        captured.update(kwargs)
        target.obs["fulcrum_da_lfc"] = np.zeros(target.n_obs, dtype=np.float32)
        target.obs["fulcrum_da_fdr"] = np.ones(target.n_obs, dtype=np.float32)
        target.obs["fulcrum_da_sig"] = np.zeros(target.n_obs, dtype=bool)
        return SimpleNamespace(
            contrast_name="condition",
            da_sig=target.obs["fulcrum_da_sig"].to_numpy(),
            n_leaves=1,
            calibration_regime="exact_permutation",
        )

    if support_block_key:
        def fit(
            target,
            design="~ condition",
            sample_key="donor",
            contrast=None,
            use_rep=None,
            layer=None,
            alpha=0.05,
            test_intrinsic=False,
            align="auto",
            n_draws=250,
            seed=0,
            device="auto",
            block_key=None,
            copy=False,
        ):
            return _record_and_return(
                target,
                design=design,
                sample_key=sample_key,
                contrast=contrast,
                use_rep=use_rep,
                layer=layer,
                alpha=alpha,
                test_intrinsic=test_intrinsic,
                align=align,
                n_draws=n_draws,
                seed=seed,
                device=device,
                block_key=block_key,
                copy=copy,
            )
    else:
        def fit(
            target,
            design="~ condition",
            sample_key="donor",
            contrast=None,
            use_rep=None,
            layer=None,
            alpha=0.05,
            test_intrinsic=False,
            align="auto",
            n_draws=250,
            seed=0,
            device="auto",
            copy=False,
        ):
            return _record_and_return(
                target,
                design=design,
                sample_key=sample_key,
                contrast=contrast,
                use_rep=use_rep,
                layer=layer,
                alpha=alpha,
                test_intrinsic=test_intrinsic,
                align=align,
                n_draws=n_draws,
                seed=seed,
                device=device,
                copy=copy,
            )

    return SimpleNamespace(fit=fit)


@pytest.mark.parametrize(
    "kwargs,donor_col,donor_values,cond_values,expected_design",
    [
        ({"donor": "donor", "block_key": "donor"}, "donor", None, None, "~ condition + donor"),
        ({"sample_key": "donor", "block_key": "donor"}, "donor", None, None, "~ condition + donor"),
        (
            {"donor": "donor", "block_key": "donor"},
            "donor",
            [101, 102, 103] * 4,
            None,
            "~ condition + C(donor)",
        ),
        (
            {"donor": "donor-id", "block_key": "donor-id"},
            "donor-id",
            None,
            None,
            '~ condition + Q("donor-id")',
        ),
        (
            {"donor": "donor", "block_key": "donor"},
            "donor",
            ["d0", "d1", "d2"] * 4,
            ["A", "A", "A", "B", "B", "B", "A", "A", "A", "B", "B", np.nan],
            "~ condition + donor",
        ),
    ],
)
def test_pb_da_warns_when_block_key_duplicates_auto_paired_donor(
    kwargs, donor_col, donor_values, cond_values, expected_design
):
    adata = _make_adata(
        paired=True,
        donor_col=donor_col,
        donor_values=donor_values,
        cond_values=cond_values,
    )
    captured: dict = {}
    fake = _fake_fulcrum(captured)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake, pb.TOOLS_BY_KEY["da"], "0.10.0")):
        with pytest.warns(UserWarning, match="leave-one-block-out") as rec:
            pb.da(adata, condition="condition", align="auto", **kwargs)
    matching = [w for w in rec if "leave-one-block-out" in str(w.message)]
    assert len(matching) == 1
    msg = str(matching[0].message)
    assert "0.9.x" not in msg
    assert "0.10.x" not in msg
    assert matching[0].filename == __file__
    assert captured["sample_key"] == "panbiota_sample"
    assert captured["design"] == expected_design
    assert captured["block_key"] == donor_col


@pytest.mark.parametrize(
    "label",
    [
        "paired_no_block",
        "paired_align_none",
        "paired_three_conditions",
        "paired_three_conditions_contrast",
        "paired_four_numeric_timepoints",
        "paired_incomplete_three_conditions",
        "single_condition_with_nan",
        "two_conditions_unpaired_with_nan",
        "unpaired_block_donor",
        "explicit_design",
        "explicit_design_precomputed_samples",
        "nested_block",
        "legacy_backend",
    ],
)
def test_pb_da_does_not_warn_outside_auto_paired_wfr_overlap(label: str):
    captured: dict = {}
    fake = _fake_fulcrum(captured, support_block_key=(label != "legacy_backend"))
    with mock.patch("panbiota.sc.load_backend", return_value=(fake, pb.TOOLS_BY_KEY["da"], "0.10.0")):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if label == "paired_no_block":
                pb.da(_make_adata(paired=True), condition="condition", donor="donor", block_key=None)
                assert captured["sample_key"] == "panbiota_sample"
                assert captured["block_key"] is None
            elif label == "paired_align_none":
                pb.da(_make_adata(paired=True), condition="condition", donor="donor", block_key="donor", align="none")
                assert captured["sample_key"] == "panbiota_sample"
                assert captured["block_key"] == "donor"
                assert captured["align"] == "none"
            elif label == "paired_three_conditions":
                donors = [f"d{i % 3}" for i in range(18)]
                conds = [["A", "B", "C"][(i // 3) % 3] for i in range(18)]
                pb.da(
                    _make_adata(paired=True, donor_values=donors, cond_values=conds),
                    condition="condition",
                    donor="donor",
                    block_key="donor",
                    align="auto",
                )
                assert captured["sample_key"] == "panbiota_sample"
                assert captured["design"] == "~ condition + donor"
                assert captured["block_key"] == "donor"
            elif label == "paired_three_conditions_contrast":
                donors = [f"d{i % 3}" for i in range(18)]
                conds = [["A", "B", "C"][(i // 3) % 3] for i in range(18)]
                pb.da(
                    _make_adata(paired=True, donor_values=donors, cond_values=conds),
                    condition="condition",
                    donor="donor",
                    contrast="condition[T.C]",
                    block_key="donor",
                    align="auto",
                )
                assert captured["sample_key"] == "panbiota_sample"
                assert captured["design"] == "~ condition + donor"
                assert captured["contrast"] == "condition[T.C]"
                assert captured["block_key"] == "donor"
            elif label == "paired_four_numeric_timepoints":
                donors = [f"d{i % 3}" for i in range(24)]
                conds = [float((i // 3) % 4) for i in range(24)]
                pb.da(
                    _make_adata(paired=True, donor_values=donors, cond_values=conds),
                    condition="condition",
                    donor="donor",
                    block_key="donor",
                    align="auto",
                )
                assert captured["sample_key"] == "panbiota_sample"
                assert captured["design"] == "~ condition + donor"
                assert captured["block_key"] == "donor"
            elif label == "paired_incomplete_three_conditions":
                donors = ["d0", "d0", "d0", "d0", "d1", "d1", "d1", "d1", "d2", "d2", "d2", "d2"]
                conds = ["A", "A", "B", "B", "A", "A", "C", "C", "B", "B", "C", "C"]
                pb.da(
                    _make_adata(paired=True, donor_values=donors, cond_values=conds),
                    condition="condition",
                    donor="donor",
                    block_key="donor",
                    align="auto",
                )
                assert captured["sample_key"] == "panbiota_sample"
                assert captured["design"] == "~ condition + donor"
                assert captured["block_key"] == "donor"
            elif label == "single_condition_with_nan":
                donors = ["d0", "d1", "d2"] * 4
                conds = ["A", "A", "A", np.nan, np.nan, np.nan, "A", "A", "A", np.nan, np.nan, np.nan]
                pb.da(
                    _make_adata(paired=True, donor_values=donors, cond_values=conds),
                    condition="condition",
                    donor="donor",
                    block_key="donor",
                    align="auto",
                )
                assert captured["sample_key"] == "panbiota_sample"
                assert captured["design"] == "~ condition + donor"
                assert captured["block_key"] == "donor"
            elif label == "two_conditions_unpaired_with_nan":
                donors = ["d0", "d0", "d0", "d0", "d1", "d1", "d1", "d1", "d2", "d2", "d2", "d2"]
                conds = ["A", "A", np.nan, np.nan, "B", "B", np.nan, np.nan, "A", "A", np.nan, np.nan]
                pb.da(
                    _make_adata(paired=True, donor_values=donors, cond_values=conds),
                    condition="condition",
                    donor="donor",
                    block_key="donor",
                    align="auto",
                )
                assert captured["sample_key"] == "panbiota_sample"
                assert captured["design"] == "~ condition + donor"
                assert captured["block_key"] == "donor"
            elif label == "unpaired_block_donor":
                pb.da(_make_adata(paired=False), condition="condition", donor="donor", block_key="donor")
                assert captured["sample_key"] == "donor"
                assert captured["design"] == "~ condition"
                assert captured["block_key"] == "donor"
            elif label == "explicit_design":
                pb.da(
                    _make_adata(paired=False),
                    condition="condition",
                    donor="donor",
                    design="~ condition + batch",
                    block_key="donor",
                )
                assert captured["sample_key"] == "donor"
                assert captured["design"] == "~ condition + batch"
                assert captured["block_key"] == "donor"
            elif label == "explicit_design_precomputed_samples":
                paired_ad = _make_adata(paired=True)
                paired_ad.obs["panbiota_sample"] = (
                    paired_ad.obs["donor"].astype(str) + "__" + paired_ad.obs["condition"].astype(str)
                )
                pb.da(
                    paired_ad,
                    condition="condition",
                    sample_key="panbiota_sample",
                    design="~ condition + donor",
                    block_key="donor",
                )
                assert captured["sample_key"] == "panbiota_sample"
                assert captured["design"] == "~ condition + donor"
                assert captured["block_key"] == "donor"
            elif label == "nested_block":
                pb.da(
                    _make_adata(paired=False, include_nested=True),
                    condition="condition",
                    sample_key="biopsy",
                    block_key="patient",
                )
                assert captured["sample_key"] == "biopsy"
                assert captured["design"] == "~ condition"
                assert captured["block_key"] == "patient"
            elif label == "legacy_backend":
                pb.da(_make_adata(paired=True), condition="condition", donor="donor", block_key="donor")
                assert captured["sample_key"] == "panbiota_sample"
                assert "block_key" not in captured
    matching = [w for w in caught if issubclass(w.category, UserWarning) and "leave-one-block-out" in str(w.message)]
    assert matching == []
