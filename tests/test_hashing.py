import hashlib

from wsp.hashing import sha256_file


def test_matches_hashlib(tmp_path):
    f = tmp_path / "x.bin"
    data = bytes(range(256)) * 1000
    f.write_bytes(data)
    assert sha256_file(f, block=1000) == hashlib.sha256(data).hexdigest()
