# OLAP Metadata Pruner

A **Distributed OLAP Query Acceleration & Metadata Pruning Engine** inspired by Google BigQuery's Capacitor storage engine. It combines gRPC streaming ingestion, ingestion-time micro-clustering, Snappy-compressed columnar Parquet partitions, an atomic SQLite WAL metadata catalog (with MVCC snapshot isolation and time travel), multi-pass pruning (Zone Maps + pure-Python Bloom Filters), projection pushdown, an Arrow LRU cache, background small-file compaction, and a Streamlit observability console.

---

## 1. Problem Statement & Motivation

In analytical (OLAP) workloads over append-only data lakes, naive query execution performs **full table scans**—opening every Parquet partition on disk, decompressing unneeded columns, and filtering rows in memory. Even for highly selective queries (e.g., filtering a 4-hour time window for a rare region and error status code), full scans incur severe disk I/O, CPU decompression overhead, and tail-latency amplification as partition counts grow.

This engine eliminates unnecessary I/O before touching disk by maintaining lightweight per-partition statistics in an atomic metadata catalog and evaluating predicates in memory prior to Parquet deserialization.

---

## 2. System Architecture

```text
  gRPC Clients (benchmarks/stream_producer.py)
        |
        |  StreamIngest(stream EventRecord)  [Protobuf over gRPC :50051]
        v
  +-------------------------------------------------------------------+
  |  api/grpc_server.py  ->  engine/ingestion.py (MicroBatchIngestor) |
  |   1. Buffer incoming events up to batch_size (default 50,000)     |
  |   2. Micro-Cluster: sort batch by (timestamp, region)             |
  |   3. Write Snappy Parquet -> storage/data_lake/partition_*.parquet|
  |   4. Compute min/max Zone Maps + SHA-256/MD5 Bloom Filters        |
  +-------------------------------------------------------------------+
        |                                         ^
        | Atomic WAL Transaction                  | Read / Retire Small Files
        v                                         v
  +----------------------------------+   +-----------------------------------+
  | engine/catalog.py                |   | engine/compactor.py               |
  | SQLite (PRAGMA journal_mode=WAL) |   | CompactionWorker                  |
  |  - snapshots                     |   |  - Merges <100k-row partitions    |
  |  - partition_metadata            |   |  - Re-sorts by (timestamp, region)|
  |  - partition_retirements (MVCC)  |   |  - Preserves old files for        |
  +----------------------------------+   |    historical Time Travel         |
        |                                +-----------------------------------+
        | Fetch active partitions as of snapshot_id
        v
  +-------------------------------------------------------------------+
  | engine/query_optimizer.py (QueryOptimizer)                        |
  |   Pass 1: Zone-Map Pruning  (timestamp, user_id, amount min/max)  |
  |   Pass 2: Bloom Filter Pruning (region_bloom, status_bloom)       |
  |   Pass 3: Arrow OrderedDict LRU Cache + Column Projection Pushdown|
  |   Output: matching_rows_count, sample records, EXPLAIN ANALYZE    |
  +-------------------------------------------------------------------+
        ^                                         ^
        | ExecuteQuery(QueryRequest)              | Direct / Cached Calls
        |                                         |
  gRPC Clients                           dashboard/app.py (Streamlit)
```

---

## 3. Empirical Benchmark Results

Measured by running `benchmarks/run_benchmark.py` end-to-end over gRPC:
- **Dataset:** `1,000,000` synthetic rows ingested via `StreamIngest` across `20` Snappy Parquet partitions (`50,000` rows each; ingestion completed in `109,842.33 ms`).
- **Selective Query:** `min_timestamp=1700046800`, `max_timestamp=1700061199`, `region='ap-south-1'`, `status_code=500`.
- **Verified Matches:** `500` rows (100% parity between Naive and Pruned modes; `16` partitions eliminated by Zone Maps, `3` eliminated by Bloom Filters).

| Scan Mode | Partitions Scanned | Files Skipped (%) | Disk Bytes Read | Query Latency (ms) | Speedup Factor |
|---|---:|---:|---:|---:|---:|
| Naive Full Scan | 20 / 20 | 0.00% | 10.89 MB (11,415,224 B) | 229.25 ms | 1.00x |
| Metadata Pruned Scan (Cold Cache) | 1 / 20 | 95.00% | 558.67 KB (572,076 B) | 3.14 ms | 72.99x |

---

## 4. Engineering Trade-offs & Design Decisions

- **Zone Maps vs. B-Trees:** Rather than maintaining high-cardinality row-level B-Tree indexes (which inflate write amplification and storage footprint), each partition stores compact `min`/`max` statistics (`timestamp`, `user_id`, `amount`). Zone maps require negligible space in SQLite and prune entire files in $O(P)$ comparisons, trading point-lookup granularity for zero-index-maintenance batch ingestion.
- **Bloom Filter False-Positive Tuning (`p = 0.01`):** For low/medium-cardinality string and integer equality columns (`region`, `status_code`), zone maps cannot prune when values recur across partitions. A pure-Python `BloomFilter` (`hashlib` SHA-256 + MD5 double hashing over `bytearray` bitmasks) sizes `m` and `k` analytically for a `1%` false-positive rate with **zero false negatives** and no C-extension build dependencies.
- **Ingestion-Time Micro-Clustering for Skewed Streams:** Unsorted streaming arrivals cause every partition's `[min_timestamp, max_timestamp]` range to overlap the entire timeline, crippling zone-map pruning. Sorting each micro-batch by `(timestamp, region)` prior to Parquet serialization tightens partition bounds and keeps consecutive batches localized.
- **Snapshot Isolation (MVCC) & Time Travel:** `MetadataCatalog` uses SQLite in `WAL` mode (`PRAGMA journal_mode=WAL;`) so concurrent analytical readers never block ingestion writers. Deactivated partitions are marked `is_active = 0` while recording their retirement snapshot in `partition_retirements` (and leaving Parquet files on disk), enabling exact historical reads via `snapshot_id`.
- **Small-File Compaction:** High-frequency micro-batch flushing produces many small Parquet files, increasing metadata scan and file-open syscall overhead. `CompactionWorker` periodically merges active partitions below `min_row_threshold` into larger sorted files—accepting bounded background rewrite I/O in exchange for faster steady-state query pruning and lower metadata overhead.

---

## 5. Quickstart Commands

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Full Test Suite
```bash
pytest -v
```

### 3. Start the gRPC Server (Port 50051)
```bash
python api/grpc_server.py
```

### 4. Stream Synthetic Events or Run the 1M-Row Benchmark
```bash
# Optional: stream directly to a running server on localhost:50051
python benchmarks/stream_producer.py --mode clustered --count 100000

# Run the self-contained 1,000,000-row gRPC benchmark
python benchmarks/run_benchmark.py
```

### 5. Launch the Streamlit Observability Console
```bash
streamlit run dashboard/app.py
```
