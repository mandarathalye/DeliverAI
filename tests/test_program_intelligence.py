from io import StringIO

import pandas as pd

from program_intelligence import _prepare_issues, _read


def test_orange_metadata_rows_are_removed():
    csv_text = """key,project.key,id,created,resolutiondate,status.name
string,string,continuous,time,time,string
meta,meta,,,,meta
DEMO-1,DEMO,101,2020-01-01 10:00:00,2020-01-03 10:00:00,Closed
DEMO-2,DEMO,102,2020-01-02 10:00:00,,Open
"""
    result = _read(StringIO(csv_text))
    assert result is not None
    assert len(result) == 2
    assert result.iloc[0]["key"] == "DEMO-1"


def test_issue_preparation_maps_dates_status_and_ids():
    raw = pd.DataFrame(
        {
            "key": ["DEMO-1", "DEMO-2", "DEMO-3"],
            "project.key": ["DEMO", "DEMO", "OTHER"],
            "id": ["101", "102", "103"],
            "created": ["2020-01-01 10:00:00", "2020-01-02 10:00:00", "bad-date"],
            "resolutiondate": ["2020-01-03 10:00:00", None, None],
            "status.name": ["Closed", "Open", "Accepted"],
            "statusCategory.name": ["Done", "To Do", "In Progress"],
        }
    )
    result = _prepare_issues(raw)
    assert result["is_resolved"].tolist() == [True, False, False]
    assert result["issue_id"].tolist() == ["101", "102", "103"]
    assert result["created_dt"].isna().sum() == 1
    assert result.loc[0, "duration_days"] == 2
