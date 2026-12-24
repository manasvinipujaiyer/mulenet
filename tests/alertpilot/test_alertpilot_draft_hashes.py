"""The draft hashes identify the drafts kept outside git."""

import hashlib

from mulenet.alertpilot.draft_hashes import hash_version


def test_each_file_and_the_combined_hash_are_sha256(tmp_path):
    (tmp_path / "draft_0000002.json").write_bytes(b"two")
    (tmp_path / "draft_0000001.json").write_bytes(b"one")
    (tmp_path / "run.json").write_bytes(b"not a draft")
    found = hash_version(tmp_path)
    one, two = hashlib.sha256(b"one").hexdigest(), hashlib.sha256(b"two").hexdigest()
    assert found["drafts"] == 2
    assert found["files"] == {"draft_0000001.json": one, "draft_0000002.json": two}
    listing = f"{one}  draft_0000001.json\n{two}  draft_0000002.json\n"
    assert found["combined_sha256"] == hashlib.sha256(listing.encode()).hexdigest()


def test_a_changed_draft_changes_the_combined_hash(tmp_path):
    path = tmp_path / "draft_0000001.json"
    path.write_bytes(b"one")
    before = hash_version(tmp_path)["combined_sha256"]
    path.write_bytes(b"One")
    assert hash_version(tmp_path)["combined_sha256"] != before
