"""Regression tests for delegating raw counts to SOLSTICE when built-in normalization exists."""

from __future__ import annotations

import importlib.metadata
import importlib.util
from importlib.machinery import ModuleSpec
import re
import sys
import types
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import panbiota as pb
from panbiota import schema


def _make_raw_adata(n_spots: int = 16, n_genes: int = 8) -> ad.AnnData:
    rng = np.random.default_rng(0)
    coords = np.column_stack(np.indices((4, 4)).reshape(2, n_spots)).astype(np.float64)
    counts = sp.csr_matrix(rng.poisson(3.0, size=(n_spots, n_genes)).astype(np.int64))
    adata = ad.AnnData(
        counts,
        obs=pd.DataFrame(index=[f"s{i}" for i in range(n_spots)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]),
    )
    adata.obsm["spatial"] = coords
    return adata


def _install_fake_solstice(monkeypatch, *, with_builtin_norm: bool):
    calls: list[dict] = []

    def fake_is_raw(X):
        vals = X.data if sp.issparse(X) else np.asarray(X).ravel()
        return bool(
            len(vals) > 0
            and np.min(vals) >= 0
            and np.max(vals) >= 2
            and np.allclose(vals, np.rint(vals))
        )

    class FakeModel:
        def __init__(self, device="auto", operator="auto", seed=0):
            self._anndata_normalized_ = False
            self._anndata_count_model_ = False

        def fit_anndata(self, adata, *, normalize=None, **kwargs):
            x_arr = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
            calls.append(
                {
                    "normalize": normalize,
                    "x_dtype": adata.X.dtype,
                    "x_copy": x_arr.copy(),
                    "is_raw": fake_is_raw(adata.X),
                }
            )
            do_norm = normalize if normalize is not None else fake_is_raw(adata.X)
            self._anndata_normalized_ = bool(do_norm)
            self._anndata_count_model_ = bool(do_norm and fake_is_raw(adata.X))
            adata.obs["solstice_domain"] = pd.Categorical(["0"] * adata.n_obs)
            adata.obs["solstice_niche_score"] = np.zeros(adata.n_obs, dtype=np.float32)
            adata.obsm["X_solstice"] = np.zeros((adata.n_obs, 2), dtype=np.float32)
            adata.obsm["X_solstice_h1"] = np.zeros((adata.n_obs, 2), dtype=np.float32)
            adata.var["solstice_svg_pval"] = np.ones(adata.n_vars, dtype=np.float64)
            adata.var["solstice_svg_qval"] = np.ones(adata.n_vars, dtype=np.float64)
            adata.var["solstice_svg_category"] = ["none"] * adata.n_vars
            adata.uns["solstice_meta"] = {"normalized": bool(do_norm)}

    fake_io = types.ModuleType("solstice.anndata_io")
    fake_io._is_raw_integer_counts = fake_is_raw
    if with_builtin_norm:
        fake_io._normalize_cp10k_log1p = lambda X: X

    fake_solstice = types.ModuleType("solstice")
    fake_solstice.SOLSTICE = FakeModel
    fake_solstice.anndata_io = fake_io

    monkeypatch.setitem(sys.modules, "solstice", fake_solstice)
    monkeypatch.setitem(sys.modules, "solstice.anndata_io", fake_io)
    return fake_solstice, calls


def _patch_scanpy_spec(present: bool):
    real_find_spec = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "scanpy":
            return ModuleSpec("scanpy", None) if present else None
        return real_find_spec(name, *args, **kwargs)

    return patch("panbiota.sc.importlib.util.find_spec", side_effect=find_spec)


@pytest.mark.parametrize(
    ("version", "with_builtin_norm", "normalize"),
    [
        ("0.7.2", True, None),
        ("0.7.2", True, True),
        ("0.8.0", False, None),
    ],
)
def test_spatial_delegates_raw_counts_with_builtin_norm_or_v06_plus(
    monkeypatch, version, with_builtin_norm, normalize
):
    fake_solstice, calls = _install_fake_solstice(monkeypatch, with_builtin_norm=with_builtin_norm)
    adata = _make_raw_adata()
    expected = adata.X.toarray().copy()

    fake_spec = types.SimpleNamespace(dist_name="solstice-spatial")
    with (
        _patch_scanpy_spec(present=False),
        patch("panbiota.sc.load_backend", return_value=(fake_solstice, fake_spec, version)),
    ):
        out, model = pb.spatial(
            adata, normalize=normalize, device="cpu", seed=0, copy=False, return_model=True
        )

    assert len(calls) == 1
    assert calls[0]["normalize"] is normalize
    assert calls[0]["is_raw"] is True
    assert calls[0]["x_dtype"] == np.int64
    np.testing.assert_array_equal(calls[0]["x_copy"], expected)
    np.testing.assert_array_equal(out.X.toarray(), expected)
    assert schema.COUNTS_LAYER in out.layers
    assert model._anndata_normalized_ is True
    assert model._anndata_count_model_ is True
    assert out.uns["solstice_meta"]["normalized"] is True


def test_spatial_fit_anndata_args_match_with_and_without_scanpy(monkeypatch):
    fake_solstice, calls = _install_fake_solstice(monkeypatch, with_builtin_norm=True)
    fake_spec = types.SimpleNamespace(dist_name="solstice-spatial")

    for present in (False, True):
        adata = _make_raw_adata()
        with (
            _patch_scanpy_spec(present=present),
            patch("panbiota.sc.load_backend", return_value=(fake_solstice, fake_spec, "0.7.2")),
        ):
            pb.spatial(adata, device="cpu", seed=0, copy=False)

    assert len(calls) == 2
    assert calls[0]["normalize"] == calls[1]["normalize"]
    assert calls[0]["x_dtype"] == calls[1]["x_dtype"]
    assert calls[0]["is_raw"] == calls[1]["is_raw"]
    np.testing.assert_array_equal(calls[0]["x_copy"], calls[1]["x_copy"])


def test_spatial_keeps_legacy_cp10k_fallback_without_builtin_norm_or_scanpy(monkeypatch):
    fake_solstice, calls = _install_fake_solstice(monkeypatch, with_builtin_norm=False)
    adata = _make_raw_adata()
    expected = adata.X.toarray().copy()

    fake_spec = types.SimpleNamespace(dist_name="solstice-spatial")
    with (
        _patch_scanpy_spec(present=False),
        patch("panbiota.sc.load_backend", return_value=(fake_solstice, fake_spec, "0.5.1")),
    ):
        out, model = pb.spatial(
            adata, normalize=None, device="cpu", seed=0, copy=False, return_model=True
        )

    assert len(calls) == 1
    assert calls[0]["normalize"] is False
    assert calls[0]["is_raw"] is False
    assert calls[0]["x_dtype"] == np.float32
    np.testing.assert_array_equal(out.X.toarray(), expected)
    assert schema.COUNTS_LAYER in out.layers
    assert model._anndata_normalized_ is True
    assert out.uns["solstice_meta"]["normalized"] is True


@pytest.mark.parametrize("with_builtin_norm", [True, False])
def test_spatial_normalize_false_and_log_data_skip_fallback(monkeypatch, with_builtin_norm):
    fake_solstice, calls = _install_fake_solstice(monkeypatch, with_builtin_norm=with_builtin_norm)
    fake_spec = types.SimpleNamespace(dist_name="solstice-spatial")
    ver = "0.7.2" if with_builtin_norm else "0.5.1"

    raw = _make_raw_adata()
    expected_raw = raw.X.toarray().copy()
    with (
        _patch_scanpy_spec(present=False),
        patch("panbiota.sc.load_backend", return_value=(fake_solstice, fake_spec, ver)),
    ):
        out_raw, model_raw = pb.spatial(raw, normalize=False, device="cpu", return_model=True)
    assert calls[-1]["normalize"] is False
    assert calls[-1]["is_raw"] is True
    np.testing.assert_array_equal(out_raw.X.toarray(), expected_raw)
    assert schema.COUNTS_LAYER not in out_raw.layers
    assert model_raw._anndata_normalized_ is False

    logged = _make_raw_adata()
    logged.X = sp.csr_matrix(np.log1p(logged.X.toarray().astype(np.float64) * 1.5))
    expected_logged = logged.X.toarray().copy()
    with (
        _patch_scanpy_spec(present=False),
        patch("panbiota.sc.load_backend", return_value=(fake_solstice, fake_spec, ver)),
    ):
        out_log, model_log = pb.spatial(logged, normalize=None, device="cpu", return_model=True)
    assert calls[-1]["normalize"] is None
    assert calls[-1]["is_raw"] is False
    np.testing.assert_allclose(out_log.X.toarray(), expected_logged)
    assert schema.COUNTS_LAYER not in out_log.layers
    assert model_log._anndata_normalized_ is False


def test_spatial_live_depth_gradient_null_without_scanpy():
    pytest.importorskip("solstice")
    ver_str = importlib.metadata.version("solstice-spatial")
    match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)", ver_str)
    ver_tuple = tuple(int(g) for g in match.groups()) if match else (0, 0, 0)
    if ver_tuple < (0, 7, 2):
        pytest.skip(f"solstice-spatial {ver_str} (<0.7.2) lacks the depth-invariant count model")

    coords = np.indices((12, 12)).reshape(2, 144).T
    rng = np.random.default_rng(0)
    probs = rng.lognormal(0, 0.8, 320)
    probs /= probs.sum()
    totals = np.rint(75 * np.exp(np.log(40) * coords[:, 0] / 11)).astype(int)
    counts = sp.csr_matrix(np.stack([rng.multinomial(t, probs) for t in totals]))
    adata = ad.AnnData(counts)
    adata.obsm["spatial"] = coords.astype(np.float64)
    expected = adata.X.toarray().copy()

    with _patch_scanpy_spec(present=False):
        out, model = pb.spatial(adata, device="cpu", seed=0, copy=False, return_model=True)
    assert model._anndata_normalized_ is True
    if hasattr(model, "_anndata_count_model_"):
        assert model._anndata_count_model_ is True
    assert int(out.obs["solstice_domain"].nunique()) == 1
    assert int(out.var["solstice_svg_qval"].lt(0.05).sum()) <= 5
    np.testing.assert_array_equal(out.X.toarray(), expected)
