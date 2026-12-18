from kaggle_source import choose_file, file_size_bytes


def test_choose_file_prefers_50k_sample():
    files = [
        {"name": "issues.csv", "totalBytes": 1_800_000_000},
        {"name": "issues_dttime_50k.csv", "totalBytes": 25_000_000},
    ]
    assert choose_file(files, ("issues_dttime_50k.csv", "issues.csv")) == "issues_dttime_50k.csv"


def test_choose_file_is_case_insensitive():
    files = [{"name": "Changelog.CSV"}]
    assert choose_file(files, ("changelog.csv",)) == "Changelog.CSV"


def test_file_size_bytes_handles_missing_metadata():
    files = [{"name": "issues.csv", "totalBytes": "1234"}]
    assert file_size_bytes(files, "issues.csv") == 1234
    assert file_size_bytes(files, "missing.csv") == 0
