import io
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from src import data
from src.model import FEATURES, prepare_data, split_data


def test_read_s3_csv_closes_body(monkeypatch):
    body = io.BytesIO(b"value,name\n1,a\n2,b\n")
    client = Mock()
    client.get_object.return_value = {"Body": body}
    monkeypatch.setattr(data, "s3_client", lambda: client)
    result = data.read_s3_csv("bucket", "prepared/train.csv")
    pd.testing.assert_frame_equal(result, pd.DataFrame({"value": [1, 2], "name": ["a", "b"]}))
    client.get_object.assert_called_once_with(Bucket="bucket", Key="prepared/train.csv")
    assert body.closed


@pytest.mark.parametrize("error", [
    ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject"),
    EndpointConnectionError(endpoint_url="https://example.invalid"),
    OSError("network unavailable"),
])
def test_fallback_and_reraise(monkeypatch, tmp_path, capsys, error):
    monkeypatch.setattr(data, "read_s3_csv", Mock(side_effect=error))
    path = tmp_path / "train.csv"
    path.write_text("value\n1\n2\n")
    assert data.read_data("bucket", "key", path)["value"].tolist() == [1, 2]
    assert "локальному" in capsys.readouterr().out
    with pytest.raises(type(error)) as caught:
        data.read_data("bucket", "key")
    assert caught.value is error
    with pytest.raises(FileNotFoundError):
        data.read_data("bucket", "key", tmp_path / "missing.csv")


def test_s3_success_does_not_read_local(monkeypatch):
    expected = pd.DataFrame({"value": [7]})
    monkeypatch.setattr(data, "read_s3_csv", lambda *args: expected)
    assert data.read_data("bucket", "key", "does-not-exist.csv") is expected


def test_parser_error_is_not_hidden(monkeypatch, tmp_path):
    client = Mock()
    body = io.BytesIO(b"a,b\n1,2\n3,4,5\n")
    client.get_object.return_value = {"Body": body}
    monkeypatch.setattr(data, "s3_client", lambda: client)
    backup = tmp_path / "valid.csv"
    backup.write_text("a,b\n1,2\n")
    with pytest.raises(pd.errors.ParserError):
        data.read_data("bucket", "key", backup)
    assert body.closed


def test_prepare_filters_invalid_targets_and_excludes_leakage(sample_frame):
    sample_frame.loc[:2, "price"] = [np.nan, -1, np.inf]
    X, y = prepare_data(sample_frame)
    assert len(X) == len(y) == 17
    assert list(X.columns) == FEATURES
    assert {"price", "listing_id", "snapshot_date"}.isdisjoint(X.columns)
    assert X.index.equals(y.index)
    assert np.isfinite(y).all() and (y > 0).all()


def test_prepare_rejects_missing_columns_and_duplicate_ids(sample_frame):
    with pytest.raises(ValueError, match="Отсутствуют"):
        prepare_data(sample_frame.drop(columns="beds"))
    sample_frame.loc[1, "listing_id"] = sample_frame.loc[0, "listing_id"]
    with pytest.raises(ValueError, match="Повторные"):
        prepare_data(sample_frame)


def test_split_is_disjoint_and_repeatable(sample_frame):
    a = split_data(sample_frame)
    b = split_data(sample_frame)
    assert len(a[0]) == 16 and len(a[1]) == 4
    assert set(a[0].index).isdisjoint(a[1].index)
    for left, right in zip(a, b):
        assert left.equals(right)
