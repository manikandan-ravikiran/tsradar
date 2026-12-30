# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: MIT

"""UCR Anomaly Archive for point-level anomaly detection.

This is the 250-record Hexagon ML/UCR anomaly archive, not the UCR/UEA
classification archive loaded by ``datasets/ucr.py``. Each configuration loads
one recording with its original training boundary and anomaly coordinates.

Official source and archive link:
https://wu.renjie.im/research/anomaly-benchmarks-are-flawed/

The source data's license is not yet verified. The SPDX header licenses this
NVIDIA-authored loader code only, not the archive or its constituent data.
"""

from numbers import Integral
from pathlib import PurePosixPath
import re
from zipfile import ZipFile

import numpy as np
import pooch
from benchopt import BaseDataset, config

from benchmark_utils.metrics import AD_METRICS


ARCHIVE_URL = (
    "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/"
    "UCR_TimeSeriesAnomalyDatasets2021.zip"
)
ARCHIVE_SHA256 = "ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4"
ARCHIVE_FILENAME = "UCR_TimeSeriesAnomalyDatasets2021.zip"
_RECORD_PATTERN = re.compile(
    r"(?P<id>\d{3})_UCR_Anomaly_.+_"
    r"(?P<train>\d+)_(?P<start>\d+)_(?P<end>\d+)\.txt"
)


def _validate_record_id(record_id):
    if (
        isinstance(record_id, bool)
        or not isinstance(record_id, Integral)
        or not 1 <= record_id <= 250
    ):
        raise ValueError("record_id must be an integer from 1 to 250")


def _fetch_archive():
    """Retrieve and verify the official archive, reusing Benchopt's data cache."""
    return pooch.retrieve(
        url=ARCHIVE_URL,
        known_hash=f"sha256:{ARCHIVE_SHA256}",
        fname=ARCHIVE_FILENAME,
        path=config.get_data_path(key="UCRAnomaly"),
    )


def _load_record(archive_path, record_id):
    """Read only the selected primary member; do not extract auxiliary files."""
    _validate_record_id(record_id)
    with ZipFile(archive_path) as archive:
        matches = []
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            match = _RECORD_PATTERN.fullmatch(path.name)
            if (
                path.parent.name == "UCR_Anomaly_FullData"
                and match is not None
                and int(match["id"]) == record_id
            ):
                matches.append((member, match))
        if len(matches) != 1:
            raise ValueError(
                f"Expected one primary UCR record {record_id:03d}, found {len(matches)}"
            )

        member, match = matches[0]
        with archive.open(member) as stream:
            values = np.loadtxt(stream, dtype=np.float64, ndmin=2)

    if 1 not in values.shape or not np.isfinite(values).all():
        raise ValueError(f"{member.filename}: expected one finite numeric series")
    # Most files are columns, but some official records (e.g. 204) are rows.
    values = values.reshape(-1, 1)

    train, start, end = (int(match[key]) for key in ("train", "start", "end"))
    if not (0 < train < len(values) and train < start <= end <= len(values)):
        raise ValueError(f"{member.filename}: invalid split or anomaly bounds")

    # Source coordinates are one-based and inclusive. Construct labels only
    # for the test portion; a == b must retain a single anomalous observation.
    labels = np.zeros(len(values) - train, dtype=np.int32)
    labels[start - 1 - train : end - train] = 1
    return values[:train].copy(), values[train:].copy(), labels


class Dataset(BaseDataset):
    """One independent univariate recording from the UCR Anomaly Archive.

    Parameters
    ----------
    record_id : int
        Record number from 1 to 250. The default, 53, selects a short complete
        recording for development. Each record must be fitted independently;
        training prefixes from unrelated records must not be pooled.
    debug : bool
        If True, select the complete short record 53 (6684 samples), overriding
        ``record_id``. This preserves its split and labeled anomaly instead of
        truncating a recording and potentially removing its anomaly.

    Notes
    -----
    Read the final three filename fields as the
    training length N and the one-based inclusive anomaly interval [a, b].
    Return ``X_train = [values[:N, None]]``,
    ``X_test = [values[N:, None]]``, ``y_train = None``, and one binary
    ``y_test`` array aligned with the test series. In full-series Python
    coordinates the anomaly occupies ``[a - 1:b]``, including a single point
    when a equals b. Preserve the official split and raw measurements.

    No normalization or resampling is applied. TSRadar's anomaly metrics differ
    from the original competition's tolerant single-location score. The
    official archive is cached and checksum-verified; only the selected record
    is decompressed. Data licensing remains unverified; see the module notes.

    Select a record with ``-d "UCRAnomaly[record_id=1]"``. Enumerate records
    explicitly for an archive-wide evaluation: each configuration must return
    only its own training and test series. ``debug=True`` always selects record
    53, even if another record ID was requested. It does not subsample points.

    References
    ----------
    Wu and Keogh, "Current Time Series Anomaly Detection Benchmarks are Flawed
    and are Creating the Illusion of Progress", IEEE TKDE, 2023.
    https://doi.org/10.1109/TKDE.2021.3112126
    "UCR_AnomalyDataSets.pptx", slides 4-6, bundled with the official archive.
    """

    name = "UCRAnomaly"
    task = "anomaly_detection"

    requirements = ["pip::numpy", "pip::pooch>=1.8"]

    parameters = {
        "record_id": [53],
        "debug": [False],
    }

    test_config = {"record_id": 53, "debug": True}

    prepare_cache_ignore = "all"

    @property
    def meta(self):
        """Expose compatibility metadata without reading or downloading data."""
        return {"multivariate": False}

    def prepare(self):
        """Populate the shared archive cache; safe to call repeatedly."""
        _fetch_archive()

    def get_data(self):
        """Load one independent recording, preserving its official split."""
        _validate_record_id(self.record_id)
        record_id = 53 if self.debug else self.record_id
        X_train, X_test, y_test = _load_record(_fetch_archive(), record_id)
        return dict(
            X_train=[X_train],
            y_train=None,
            X_test=[X_test],
            y_test=[y_test],
            task=self.task,
            metrics=list(AD_METRICS),
        )
