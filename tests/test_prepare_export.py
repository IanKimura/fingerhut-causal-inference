import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.phase6_audit import ROW_COLUMNS
from scripts.prepare_export import prepare_export, verify_positions


def test_synthetic_conversion_preserves_strings_and_multiplicity(tmp_path):
    source, output = tmp_path / "input.csv", tmp_path / "output.parquet"
    record = '0001,AB2,03,"example, ""quoted""",2022-02-14T00:00:00.001Z,'
    source.write_text(",".join(ROW_COLUMNS) + "\n" + record + "\n" + record +
                      '\nNA,NULL,1,"",2021-01-01T00:00:00.000Z,0\n')
    prepare_export(source, output, expected_rows=3)
    records = pq.read_table(output).to_pylist()
    assert records[0] == records[1]
    assert tuple(records[0].values()) == ("0001","AB2","03",'example, "quoted"',
                                           "2022-02-14T00:00:00.001Z","")
    assert tuple(records[2].values()) == ("NA","NULL","1","","2021-01-01T00:00:00.000Z","0")
    with pytest.raises(FileExistsError):
        prepare_export(source, output, expected_rows=3)


def test_malformed_csv_and_reordered_output_are_rejected(tmp_path):
    source, output = tmp_path / "input.csv", tmp_path / "output.parquet"
    source.write_text(",".join(ROW_COLUMNS) + "\na,b,c,d,e\n")
    with pytest.raises(duckdb.InvalidInputException):
        prepare_export(source, output, expected_rows=1)
    assert not output.exists()
    first = pa.record_batch({"value": [1, 2]})
    second = pa.record_batch({"value": [2, 1]})
    with pytest.raises(ValueError, match="row order"):
        verify_positions([first], [second])
    assert verify_positions([first], [first.slice(0,1), first.slice(1)]) == 2
