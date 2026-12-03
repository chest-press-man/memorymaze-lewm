import hashlib
import pytest
from scripts.source_snapshot import verify_snapshot


def test_gitless_source_verification_detects_changed_code_and_escape(tmp_path):
    path=tmp_path/'model.py';path.write_text('original')
    record={'commit':'a'*40,'files':{'model.py':hashlib.sha256(b'original').hexdigest()}}
    assert verify_snapshot(tmp_path,record)=='a'*40
    path.write_text('changed')
    with pytest.raises(ValueError):verify_snapshot(tmp_path,record)
    with pytest.raises(ValueError):verify_snapshot(tmp_path,{'commit':'a'*40,'files':{'../outside':'bad'}})
