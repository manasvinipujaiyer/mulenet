"""Drafting: resuming keeps saved drafts, and each version sends and checks its own format."""

import copy
import json

from alertpilot_helpers import alert_row, at, pack_for, tx

from mulenet.alertpilot import drafts

REPLY = {
    "pattern": "no clear pattern",
    "claims": [{"type": "amount", "value": 10.0, "cites": ["field:alert.amount_paid"]}],
    "summary": "A [tx:100]. B [tx:100]. C [tx:100].",
}


class FakeChat:
    def __init__(self, reply=REPLY):
        self.reply, self.formats = reply, []

    def __call__(self, messages, model, options, format="json"):
        self.formats.append(format)
        return {"message": {"content": json.dumps(self.reply)}, "done_reason": "stop"}


def pack_files(folder, indexes=(100, 101)):
    base = pack_for([alert_row(), tx(1, at(-5), "A", "C")])
    files = []
    for index in indexes:
        pack = copy.deepcopy(base)
        pack["alert"]["tx_index"] = index
        files.append(folder / f"alert_{index}.json")
        files[-1].write_text(json.dumps(pack), encoding="utf-8")
    return files


def test_resume_keeps_saved_drafts_and_drafts_only_the_missing_ones(tmp_path):
    files, out = pack_files(tmp_path), tmp_path / "out"
    drafts.run(files[:1], out, chat=FakeChat())
    saved = (out / "draft_0000100.json").read_text(encoding="utf-8")
    chat = FakeChat()
    records = drafts.run(files, out, chat=chat, resume=True)
    assert len(chat.formats) == 1
    assert [r["tx_index"] for r in records] == [100, 101]
    assert (out / "draft_0000100.json").read_text(encoding="utf-8") == saved


def test_without_resume_every_pack_is_drafted_again(tmp_path):
    files, out = pack_files(tmp_path), tmp_path / "out"
    drafts.run(files, out, chat=FakeChat())
    chat = FakeChat()
    drafts.run(files, out, chat=chat)
    assert len(chat.formats) == 2


def test_v2_sends_the_schema_and_v1_plain_json(tmp_path):
    pack = json.loads(pack_files(tmp_path)[0].read_text(encoding="utf-8"))
    chat = FakeChat()
    drafts.draft_one(pack, chat, version="v1")
    drafts.draft_one(pack, chat, version="v2")
    plain, schema = chat.formats
    assert plain == "json"
    assert "pattern" in schema["properties"]
    assert schema["properties"]["claims"]["maxItems"] == 8
    assert "pattern" not in schema["properties"]["claims"]["items"]["properties"]["cites"]["items"]


def test_more_than_eight_claims_fails_in_v2_only(tmp_path):
    pack = json.loads(pack_files(tmp_path)[0].read_text(encoding="utf-8"))
    chat = FakeChat({**REPLY, "claims": REPLY["claims"] * 9})
    assert drafts.draft_one(pack, chat, version="v1")["format_failure"] is None
    assert drafts.draft_one(pack, chat, version="v2")["format_failure"]["kind"] == "schema"
