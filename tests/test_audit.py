from wsp import audit


def test_clean_and_scan_case_insensitive():
    deny = ["echoprime", "secret"]
    text = "loaded EchoPrime from /x/secret/y"
    assert audit.scan(text, deny) == ["EchoPrime", "secret"]
    assert audit.clean(text, deny) == f"loaded {audit.REDACTED} from /x/{audit.REDACTED}/y"
    assert audit.scan(audit.clean(text, deny), deny) == []


def test_deny_strings_cover_registry_and_host():
    deny = audit.deny_strings()
    assert "echoprime" in deny and "panecho" in deny
    assert deny == sorted(deny, key=len, reverse=True)      # longest first, so the regex prefers full matches
    assert all(len(s) >= 4 for s in deny)
