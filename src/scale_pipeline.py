"""Out-of-core data pipeline for the scaled recall model (Capstone Step 8).

Step 5 loaded everything into pandas, so it only fit a 300 MB slice of the
11 GB MaiMemo file.  Here nothing is ever loaded whole:

1. ingest   stream each raw file in chunks -> typed Parquet parts on disk
            (MaiMemo is unpacked from the .7z as a stream, never as an 11 GB TSV)
2. build    DuckDB SQL over the Parquet parts: the Step 5 cleaning rules,
            the learner split, the item features and the model features,
            written back to Parquet.  DuckDB streams and spills to disk, so
            RAM stays bounded whatever the row count.
3. batches  read the feature table back in fixed-size Arrow batches for
            streaming training and scoring.

The SQL is plain SQL on Parquet, so the same queries run on Spark SQL or a
cloud warehouse when the data outgrows one machine.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

SEED = 42
TEST_PERCENT = 20          # learners whose hash bucket < 20 (of 100) are test learners
MIN_REVIEWS_PER_USER = 10  # Duolingo only, as in Step 5
PRIOR_STRENGTH = 20        # item recall rate: shrink towards the app average by 20 pseudo-reviews

FEATURES = ["log_delta", "same_day", "log_n_reviews", "log_n_correct", "log_n_wrong", "acc_smoothed",
            "is_maimemo", "log_delta_mm", "item_difficulty", "difficulty_missing", "item_recall_rate"]

PART_SCHEMA = pa.schema([
    ("source", pa.string()), ("user_id", pa.string()), ("item_id", pa.string()), ("word", pa.string()),
    ("delta_days", pa.float64()), ("n_reviews", pa.int32()), ("n_correct", pa.int32()),
    ("recalled", pa.int8()), ("p_recall", pa.float32()), ("row_hash", pa.uint64()),
])


def _hash_rows(df: pd.DataFrame) -> np.ndarray:
    """64-bit hash of the raw row: finds exact duplicates later without keeping every raw column."""
    return pd.util.hash_pandas_object(df, index=False).to_numpy()


def _write_part(table: pa.Table, out_dir: Path, k: int) -> int:
    pq.write_table(table.cast(PART_SCHEMA), out_dir / f"part-{k:05d}.parquet", compression="zstd")
    return table.num_rows


# ---------------------------------------------------------------------------
# 1. Ingest
# ---------------------------------------------------------------------------

def ingest_duolingo(raw_gz, out_dir, chunk_rows=2_000_000, verbose=True):
    """Stream the 361 MB gzipped CSV in chunks.  Same mapping as Step 5."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["p_recall", "timestamp", "delta", "user_id", "learning_language", "lexeme_id",
            "history_seen", "history_correct", "session_seen", "session_correct"]
    total, t0 = 0, time.perf_counter()
    for k, raw in enumerate(pd.read_csv(raw_gz, usecols=cols, chunksize=chunk_rows)):
        part = pd.DataFrame({
            "source": "duolingo",
            "user_id": "duo:" + raw["user_id"].astype(str),
            "item_id": "duo:" + raw["lexeme_id"].astype(str),
            "word": None,
            "delta_days": raw["delta"] / 86_400,
            "n_reviews": raw["history_seen"],
            "n_correct": raw["history_correct"],
            "recalled": (raw["session_correct"] == raw["session_seen"]).astype("int8"),
            "p_recall": raw["p_recall"],
            "row_hash": _hash_rows(raw[cols]),
        })
        total += _write_part(pa.Table.from_pandas(part, preserve_index=False), out_dir, k)
    if verbose:
        print(f"duolingo: {total:,} rows -> {k + 1} parts in {time.perf_counter() - t0:.0f}s")
    return total


class _ChunkedTSV:
    """Receives the unpacked MaiMemo bytes from py7zr, cuts them at line ends,
    parses each ~chunk_mb block with Arrow and writes it as a Parquet part."""

    COLUMNS = ["u", "w", "i", "d", "t_history", "r_history", "delta_t", "r", "p", "total_cnt"]

    def __init__(self, out_dir, chunk_mb, max_mb=None):
        self.out_dir, self.chunk = Path(out_dir), int(chunk_mb * 1e6)
        self.max_bytes = int(max_mb * 1e6) if max_mb else None
        self.buf, self.k, self.rows, self.seen, self.header = bytearray(), 0, 0, 0, None

    def feed(self, data: bytes):
        self.buf += data
        self.seen += len(data)
        if len(self.buf) >= self.chunk:
            cut = self.buf.rfind(b"\n") + 1
            self.flush(bytes(self.buf[:cut]))
            del self.buf[:cut]
        if self.max_bytes and self.seen >= self.max_bytes:
            raise _StopUnpacking()

    def flush(self, block: bytes):
        if not block:
            return
        if self.header is None:                       # first block carries the header line
            first = block.index(b"\n")
            self.header = block[:first].decode().strip().split("\t")
            block = block[first + 1:]
        table = pacsv.read_csv(
            io.BytesIO(block),
            read_options=pacsv.ReadOptions(column_names=self.header),
            parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
            # strings are never null: the word "null" stays a word (the Step 5 trap)
            convert_options=pacsv.ConvertOptions(strings_can_be_null=False,
                                                 column_types={"u": pa.string(), "w": pa.string()}),
        )
        raw = table.to_pandas()
        part = pd.DataFrame({
            "source": "maimemo",
            "user_id": "mm:" + raw["u"],
            "item_id": "mm:" + raw["w"],
            "word": raw["w"],
            "delta_days": raw["delta_t"].astype("float64"),
            "n_reviews": raw["i"] - 1,
            "n_correct": raw["r_history"].str.count("1"),
            "recalled": raw["r"].astype("int8"),
            "p_recall": np.nan,
            "row_hash": _hash_rows(raw),
        })
        self.rows += _write_part(pa.Table.from_pandas(part, preserve_index=False), self.out_dir, self.k)
        self.k += 1

    def close(self):
        if self.max_bytes:                       # stopped early: the last line may be cut, drop it
            cut = self.buf.rfind(b"\n") + 1
            del self.buf[cut:]
        self.flush(bytes(self.buf))
        self.buf = bytearray()


class _StopUnpacking(Exception):
    pass


def ingest_maimemo(archive, out_dir, chunk_mb=256, max_mb=None, verbose=True):
    """Unpack the 1.6 GB .7z as a stream (11 GB of TSV) straight into Parquet parts.

    max_mb: stop after this many unpacked MB (for a quick test).  None = whole file.
    """
    import py7zr
    from py7zr import Py7zIO, WriterFactory

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sink = _ChunkedTSV(out_dir, chunk_mb, max_mb)

    class Writer(Py7zIO):
        def write(self, s):
            sink.feed(s)
            return len(s)
        def read(self, size=None): return b""
        def seek(self, offset, whence=0): return 0
        def flush(self): pass
        def size(self): return sink.seen

    class Factory(WriterFactory):
        def create(self, filename):
            return Writer()

    t0 = time.perf_counter()
    try:
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(factory=Factory())
    except _StopUnpacking:
        pass
    sink.close()
    if verbose:
        print(f"maimemo: {sink.seen / 1e9:,.1f} GB unpacked -> {sink.rows:,} rows, {sink.k} parts "
              f"in {time.perf_counter() - t0:.0f}s")
    return sink.rows


# ---------------------------------------------------------------------------
# 2. Clean, split and build features in DuckDB
# ---------------------------------------------------------------------------

def connect(memory_limit="6GB", threads=None, temp_dir="data/duckdb_tmp"):
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET temp_directory = '{temp_dir}'")
    con.execute("SET preserve_insertion_order = false")      # lets DuckDB stream instead of buffering
    try:
        con.execute("SET enable_progress_bar = false")
    except duckdb.Error:          # in Jupyter without ipywidgets DuckDB refuses the setting; harmless
        pass
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    return con


def build_features(con, parts_glob, difficulty_tsv, out_dir, verbose=True):
    """All of Step 5's cleaning plus Step 7's features, as SQL over the Parquet parts.

    Writes out_dir/split=train/*.parquet and out_dir/split=test/*.parquet.
    Returns a log of rows kept and dropped at each step.
    """
    t0 = time.perf_counter()
    log = []

    out_dir = Path(out_dir)
    work = out_dir.parent / "build_tmp"          # each stage is written to Parquet, then the previous one deleted
    work.mkdir(parents=True, exist_ok=True)

    def step(name, select_sql):
        """Run one stage, write it to compressed Parquet, register it as a view, log rows per app."""
        t = time.perf_counter()
        path = work / f"{name}.parquet"
        con.execute(f"COPY ({select_sql}) TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
        n = con.execute(f"SELECT source, count(*) FROM {name} GROUP BY ALL ORDER BY 1").fetchall()
        log.append({"table": name, **{s: c for s, c in n}, "seconds": round(time.perf_counter() - t, 1)})
        if verbose:
            print(f"{name:12s}", {s: f"{c:,}" for s, c in n}, f"({time.perf_counter() - t:.0f}s)")

    def drop(name):
        con.execute(f"DROP VIEW IF EXISTS {name}")
        (work / f"{name}.parquet").unlink(missing_ok=True)

    con.execute(f"CREATE OR REPLACE VIEW raw AS SELECT * FROM read_parquet('{parts_glob}')")
    n = con.execute("SELECT source, count(*) FROM raw GROUP BY ALL ORDER BY 1").fetchall()
    log.append({"table": "raw", **{s: c for s, c in n}, "seconds": 0.0})
    if verbose:
        print(f"{'raw':12s}", {s: f"{c:,}" for s, c in n})

    # 1. exact duplicates: same raw row = same hash.  Keep one.
    step("dedup", """
        SELECT * EXCLUDE (row_hash) FROM raw
        QUALIFY row_number() OVER (PARTITION BY source, row_hash) = 1
    """)
    # 2. Duolingo learners with < 10 rows (MaiMemo is now complete too, but Step 5 found its
    #    learners are kept whole by the app; same rule as Step 5: Duolingo only)
    # 3. MaiMemo isolated gaps over a year (logging errors)
    step("filtered", f"""
        SELECT * FROM dedup
        WHERE NOT (source = 'maimemo' AND delta_days > 365)
        QUALIFY source <> 'duolingo' OR count(*) OVER (PARTITION BY user_id) >= {MIN_REVIEWS_PER_USER}
    """)
    drop("dedup")

    # 4. item difficulty (MaiMemo): left join, median fill + flag
    con.execute(f"""
        CREATE OR REPLACE TABLE difficulty AS
        SELECT w AS word, d AS item_difficulty
        FROM read_csv('{difficulty_tsv}', delim='\t', header=true, all_varchar=true)
    """)
    # 5. cap extreme history counts at the 99.9th percentile per app, keep the learner's accuracy
    # 6. split by learner: a stable hash of the learner ID, so the split needs no shuffle and
    #    never changes when new data arrives
    step("reviews", f"""
        WITH caps AS (
            SELECT source, floor(quantile_cont(n_reviews, 0.999)) AS cap FROM filtered GROUP BY source
        ),
        med AS (SELECT median(CAST(item_difficulty AS DOUBLE)) AS m FROM difficulty)
        SELECT f.source, f.user_id, f.item_id, f.delta_days, f.recalled, f.p_recall,
               least(f.n_reviews, c.cap)::INTEGER AS n_reviews,
               CASE WHEN f.n_reviews > c.cap THEN floor(f.n_correct * c.cap / f.n_reviews)
                    ELSE f.n_correct END::INTEGER AS n_correct,
               CASE WHEN f.source = 'maimemo'
                    THEN coalesce(CAST(d.item_difficulty AS DOUBLE), (SELECT m FROM med)) ELSE 0 END
                    AS item_difficulty,
               (f.source = 'maimemo' AND d.item_difficulty IS NULL)::TINYINT AS difficulty_missing,
               CASE WHEN hash(f.user_id || '{SEED}') % 100 < {TEST_PERCENT} THEN 'test' ELSE 'train' END
                    AS split,
               (hash(f.user_id || f.item_id || f.n_reviews::VARCHAR || f.delta_days::VARCHAR) % 1000000)
                    / 1e6 AS rnd
        FROM filtered f
        JOIN caps c USING (source)
        LEFT JOIN difficulty d ON f.source = 'maimemo' AND f.word = d.word
    """)
    drop("filtered")

    # 7. item recall rate from TRAINING learners only, smoothed towards the app average.
    #    Training rows leave their own answer out (no peeking at the label).
    #    Test rows and unseen items use the training numbers only.
    con.execute(f"""
        CREATE OR REPLACE TABLE item_stats AS
        WITH prior AS (SELECT source, avg(recalled) AS p FROM reviews WHERE split = 'train' GROUP BY source)
        SELECT r.source, r.item_id, sum(r.recalled) AS s, count(*) AS n, any_value(p.p) AS prior
        FROM reviews r JOIN prior p USING (source)
        WHERE r.split = 'train'
        GROUP BY r.source, r.item_id
    """)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = PRIOR_STRENGTH
    t = time.perf_counter()
    con.execute(f"""
        COPY (
            SELECT r.split, r.source, r.recalled, r.p_recall, r.rnd, r.delta_days,
                   r.n_reviews, r.n_correct,
                   ln(1 + r.delta_days)                          AS log_delta,
                   (r.delta_days < 1)::TINYINT                   AS same_day,
                   ln(1 + r.n_reviews)                           AS log_n_reviews,
                   ln(1 + r.n_correct)                           AS log_n_correct,
                   ln(1 + r.n_reviews - r.n_correct)             AS log_n_wrong,
                   (r.n_correct + 1) / (r.n_reviews + 2)         AS acc_smoothed,
                   (r.source = 'maimemo')::TINYINT               AS is_maimemo,
                   ln(1 + r.delta_days) * (r.source = 'maimemo')::INTEGER AS log_delta_mm,
                   r.item_difficulty, r.difficulty_missing,
                   CASE WHEN r.split = 'train'
                        THEN (s.s - r.recalled + {m} * s.prior) / (s.n - 1 + {m} * 1.0)
                        ELSE coalesce((s.s + {m} * s.prior) / (s.n + {m} * 1.0),
                                      (SELECT avg(recalled) FROM reviews WHERE split = 'train'))
                   END                                           AS item_recall_rate
            FROM reviews r
            LEFT JOIN item_stats s USING (source, item_id)
        ) TO '{out_dir}' (FORMAT parquet, PARTITION_BY (split), COMPRESSION zstd,
                          ROW_GROUP_SIZE 1000000, OVERWRITE_OR_IGNORE true)
    """)
    drop("reviews")
    con.execute("DROP TABLE item_stats")
    work.rmdir()
    if verbose:
        print(f"features written in {time.perf_counter() - t:.0f}s; total build {time.perf_counter() - t0:.0f}s")
    return pd.DataFrame(log)


# ---------------------------------------------------------------------------
# 3. Read back: samples and batches
# ---------------------------------------------------------------------------

def feature_glob(out_dir, split):
    return f"{Path(out_dir)}/split={split}/*.parquet"


def load_sample(con, out_dir, split, rows, total_rows, columns=None):
    """A reproducible random sample of about `rows` rows, using the stored `rnd` column.
    Only the sample is ever materialised in pandas."""
    cols = ", ".join(columns or FEATURES + ["recalled", "source", "p_recall"])
    share = min(1.0, rows / total_rows)
    return con.execute(f"""
        SELECT {cols} FROM read_parquet('{feature_glob(out_dir, split)}') WHERE rnd < {share}
    """).df()


def iter_batches(out_dir, split, batch_rows=1_000_000, columns=None):
    """Stream a split in fixed-size batches.  Memory use = one batch, whatever the file size."""
    import pyarrow.dataset as ds
    dataset = ds.dataset(f"{Path(out_dir)}/split={split}", format="parquet")
    cols = columns or FEATURES + ["recalled", "source", "p_recall"]
    for batch in dataset.to_batches(columns=cols, batch_size=batch_rows):
        yield batch.to_pandas()
