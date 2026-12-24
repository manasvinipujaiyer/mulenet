"""The draft hashes identify the drafts kept outside git."""

import hashlib

from mulenet.alertpilot.draft_hashes import hash_version, shared_alerts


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


def test_alerts_with_a_pack_in_both_folders_are_counted(tmp_path):
    fresh, development = tmp_path / "fresh", tmp_path / "development"
    for folder, names in ((fresh, (1, 2, 3)), (development, (3, 4))):
        folder.mkdir()
        for number in names:
            (folder / f"alert_{number}.json").write_text("{}")
    assert shared_alerts(fresh, development) == 1
