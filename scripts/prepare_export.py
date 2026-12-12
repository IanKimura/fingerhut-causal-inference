"""Convert the original CSV with the verified parser and compare every field in order."""
import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow.parquet as pq

from scripts.phase6_audit import ROW_COLUMNS, SOURCE

EXPECTED_ROWS = 64_911_906
BATCH_SIZE = 65_536


def csv_rows(db, source):
    columns = dict.fromkeys(ROW_COLUMNS, "VARCHAR")
    return db.sql(f"""
        SELECT * FROM read_csv(?, auto_detect=false, header=true, delim=',',
            quote='"', escape='"', columns={columns}, nullstr='', allow_quoted_nulls=false,
            force_not_null={list(ROW_COLUMNS)}, strict_mode=true, ignore_errors=false,
            null_padding=false, parallel=false)
    """, params=[str(source)])


def verify_positions(source_batches, output_batches):
    left, right = iter(source_batches), iter(output_batches)
    source, output = next(left, None), next(right, None)
    compared = 0
    while source is not None and output is not None:
        size = min(source.num_rows, output.num_rows)
        if not source.slice(0, size).equals(output.slice(0, size)):
            raise ValueError(f"Parsed fields or row order differ in the batch at row {compared + 1}")
        compared += size
        source = source.slice(size) if source.num_rows > size else next(left, None)
        output = output.slice(size) if output.num_rows > size else next(right, None)
    if source is not None or output is not None:
        raise ValueError("CSV and Parquet record counts differ")
    return compared


def prepare_export(source, destination, expected_rows=EXPECTED_ROWS):
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    before = source.stat()
    with source.open(encoding="utf-8-sig", newline="") as handle:
        if tuple(next(csv.reader(handle))) != ROW_COLUMNS:
            raise ValueError("CSV header does not match the verified export")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-build-", dir=destination.parent) as scratch, duckdb.connect() as db:
        db.execute("SET threads=1; SET preserve_insertion_order=true; SET memory_limit='6 GB'")
        db.execute("SET temp_directory = ?", [str(Path(scratch) / "spill")])
        staged = Path(scratch) / destination.name
        csv_rows(db, source).write_parquet(str(staged), compression="snappy")
        with pq.ParquetFile(staged) as parquet:
            if tuple(parquet.schema_arrow.names) != ROW_COLUMNS or parquet.metadata.num_rows != expected_rows:
                raise ValueError("Unexpected Parquet schema or footer count")
            with csv_rows(db, source).to_arrow_reader(BATCH_SIZE) as reader:
                output = parquet.iter_batches(batch_size=BATCH_SIZE, use_threads=False)
                if verify_positions(reader, output) != expected_rows:
                    raise ValueError("Unexpected verified row count")
        after = source.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise RuntimeError("Source changed during conversion")
        os.link(staged, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/export.csv"))
    parser.add_argument("--destination", type=Path, default=SOURCE)
    args = parser.parse_args()
    prepare_export(args.source, args.destination)
    print(f"Verified {EXPECTED_ROWS:,} ordered records in {args.destination}")


if __name__ == "__main__":
    main()
