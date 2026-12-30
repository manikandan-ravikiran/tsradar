# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: MIT

"""Offline checks of the original UCR split and label coordinate convention."""

import inspect
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from benchopt.benchmark import Benchmark

from benchmark_utils.adapters.forecast_residual import ForecastResidualAdapter
from benchmark_utils.outputs import ForecastOutput

(Dataset,) = Benchmark(Path(__file__).parents[2]).check_dataset_patterns(
    ["UCRAnomaly"], class_only=True
)
ucr = inspect.getmodule(Dataset)


def make_archive(tmp_path, train=3, start=5, end=7, values=None, prefix="001"):
    archive = tmp_path / "records.zip"
    name = f"{prefix}_UCR_Anomaly_name_with_underscores_{train}_{start}_{end}.txt"
    values = np.arange(10) if values is None else values
    with ZipFile(archive, "w") as z:
        # An auxiliary copy must not be mistaken for the primary recording.
        z.writestr(f"examples/{name}", "999\n")
        rows = np.asarray(values)
        text = "\n".join(" ".join(map(str, np.atleast_1d(row))) for row in rows)
        z.writestr(f"release/UCR_Anomaly_FullData/{name}", text)
    return archive


def test_original_split_and_inclusive_labels(tmp_path):
    archive = make_archive(tmp_path)
    train, test, labels = ucr._load_record(archive, 1)
    np.testing.assert_array_equal(train, np.arange(3)[:, None])
    np.testing.assert_array_equal(test, np.arange(3, 10)[:, None])
    np.testing.assert_array_equal(labels, [0, 1, 1, 1, 0, 0, 0])


def test_row_vector_record_has_same_split(tmp_path):
    archive = make_archive(tmp_path, values=np.arange(10)[None, :])
    train, test, labels = ucr._load_record(archive, 1)
    np.testing.assert_array_equal(train, np.arange(3)[:, None])
    np.testing.assert_array_equal(test, np.arange(3, 10)[:, None])
    np.testing.assert_array_equal(labels, [0, 1, 1, 1, 0, 0, 0])


@pytest.mark.parametrize("position", [4, 7, 10])
def test_single_point_anomaly_at_test_boundaries(tmp_path, position):
    archive = make_archive(tmp_path, start=position, end=position)
    _, test, labels = ucr._load_record(archive, 1)
    assert len(labels) == len(test)
    assert labels.sum() == 1
    assert labels[position - 1 - 3] == 1


@pytest.mark.parametrize(
    "train,start,end", [(0, 5, 7), (10, 5, 7), (3, 3, 7), (3, 7, 5), (3, 5, 11)]
)
def test_invalid_boundaries_are_rejected(tmp_path, train, start, end):
    archive = make_archive(tmp_path, train=train, start=start, end=end)
    with pytest.raises(ValueError, match="invalid split or anomaly bounds"):
        ucr._load_record(archive, 1)


@pytest.mark.parametrize("record_id", [0, 251, True, 1.5, "1"])
def test_invalid_record_id_fails_before_download(monkeypatch, record_id):
    def fail_download():
        pytest.fail("Invalid record IDs must not trigger downloads")

    monkeypatch.setattr(ucr, "_fetch_archive", fail_download)
    with pytest.raises(ValueError, match="integer from 1 to 250"):
        Dataset.get_instance(record_id=record_id, debug=False).get_data()


@pytest.mark.parametrize("values", [np.full(10, np.nan), np.zeros((10, 2))])
def test_nonfinite_or_multicolumn_data_is_rejected(tmp_path, values):
    archive = make_archive(tmp_path, values=values)
    with pytest.raises(ValueError, match="one finite numeric series"):
        ucr._load_record(archive, 1)


def test_missing_or_duplicate_primary_record_is_rejected(tmp_path):
    archive = make_archive(tmp_path)
    with pytest.raises(ValueError, match="found 0"):
        ucr._load_record(archive, 2)
    with ZipFile(archive, "a") as z:
        z.writestr("other/UCR_Anomaly_FullData/001_UCR_Anomaly_other_3_5_7.txt", "0")
    with pytest.raises(ValueError, match="found 2"):
        ucr._load_record(archive, 1)


def test_get_data_returns_only_selected_record(tmp_path, monkeypatch):
    archive = make_archive(tmp_path)
    monkeypatch.setattr(ucr, "_fetch_archive", lambda: archive)
    data = Dataset.get_instance(record_id=1, debug=False).get_data()
    assert data["task"] == "anomaly_detection"
    assert data["y_train"] is None
    assert len(data["X_train"]) == len(data["X_test"]) == len(data["y_test"]) == 1
    assert data["metrics"] == list(ucr.AD_METRICS)
    assert data["X_train"][0].shape == (3, 1)
    assert data["X_test"][0].shape == (7, 1)


def test_debug_uses_complete_short_record(tmp_path, monkeypatch):
    archive = make_archive(tmp_path, prefix="053")
    monkeypatch.setattr(ucr, "_fetch_archive", lambda: archive)
    data = Dataset.get_instance(record_id=1, debug=True).get_data()
    assert len(data["X_train"][0]) + len(data["X_test"][0]) == 10
    assert data["y_test"][0].sum() == 3


def test_dataset_scores_each_timestep_through_objective(tmp_path, monkeypatch):
    # A zero forecast must give |x[t]|, rather than a chunk-wide broadcast
    # error (see upstream PR #123). Nonzero expected scores also catch a
    # forecast error silently swallowed by the residual adapter.
    values = np.linspace(-3.0, 5.0, 230)
    archive = make_archive(tmp_path, train=30, start=80, end=90, values=values)
    monkeypatch.setattr(ucr, "_fetch_archive", lambda: archive)
    data = Dataset.get_instance(record_id=1, debug=False).get_data()

    class ZeroForecaster:
        calls = 0

        def predict(self, x, prediction_length):
            self.calls += 1
            return ForecastOutput(
                quantiles=[
                    np.zeros((len(x.cutoff_indexes[0]), prediction_length, 1, 1))
                ],
                quantile_levels=(0.5,),
            )

    forecaster = ZeroForecaster()
    adapter = ForecastResidualAdapter(forecaster)
    predicted = []
    original_predict = adapter.predict

    def capture_scores(x):
        result = original_predict(x)
        predicted.append(result)
        return result

    monkeypatch.setattr(adapter, "predict", capture_scores)
    Objective = Benchmark(Path(__file__).parents[2]).get_benchmark_objective()
    objective = Objective.get_instance()
    objective.set_data(**data)
    result = objective.evaluate_result(model=adapter)

    expected = np.abs(values[30:])
    expected[: adapter.min_context] = 0.0
    assert forecaster.calls > 0
    assert len(predicted) == 1
    assert predicted[0].shape == data["y_test"][0].shape == (200,)
    np.testing.assert_allclose(predicted[0], expected, rtol=1e-6)
    assert data["y_test"][0].sum() == 11
    assert set(result) == {*data["metrics"], "predict_time"}
    assert all(np.isfinite(value) for value in result.values())


def test_metadata_never_downloads(monkeypatch):
    def fail_download():
        pytest.fail("Reading metadata must not download data")

    monkeypatch.setattr(ucr, "_fetch_archive", fail_download)
    assert Dataset.get_instance(record_id=1, debug=False).meta == {
        "multivariate": False
    }


@pytest.mark.parametrize("valid_hash", [True, False])
def test_download_checksum_and_cache(tmp_path, monkeypatch, valid_hash):
    payload = make_archive(tmp_path).read_bytes()
    digest = hashlib.sha256(payload).hexdigest() if valid_hash else "0" * 64
    monkeypatch.setattr(ucr, "ARCHIVE_SHA256", digest)
    monkeypatch.setattr(ucr.config, "get_data_path", lambda key: tmp_path / "cache")
    calls = []

    def download(url, output_file, pooch):
        calls.append(url)
        Path(output_file).write_bytes(payload)

    monkeypatch.setattr(
        ucr.pooch.core, "choose_downloader", lambda url, **kwargs: download
    )
    if not valid_hash:
        with pytest.raises(ValueError, match="hash"):
            ucr._fetch_archive()
        assert not (tmp_path / "cache" / ucr.ARCHIVE_FILENAME).exists()
        return

    path = ucr._fetch_archive()
    assert Path(path).read_bytes() == payload
    assert ucr._fetch_archive() == path
    assert calls == [ucr.ARCHIVE_URL]
