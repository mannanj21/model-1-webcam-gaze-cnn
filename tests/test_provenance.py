import hashlib

from gaze_heatmap.provenance import write_provenance


def test_provenance_records_hash_without_copying_asset(tmp_path):
    asset = tmp_path / "asset.bin"
    asset.write_bytes(b"gaze")
    output = tmp_path / "record.json"
    record = write_provenance(asset, output, "https://example.test/data", "v1", "example terms", ["missing clip"])
    assert record["sha256"] == hashlib.sha256(b"gaze").hexdigest()
    assert output.exists()
    assert record["exclusions"] == ["missing clip"]
