# KnowledgeLens v4 - five questions (exact, k=4, chunks 100/20, 152 chunks)

## 1. direct factual
- Question: What does flushed_lsn mean?
- Retrieved: lab08/8 (0.23); lab08/9 (0.19); lab05/6 (0.17); lab08/14 (0.17)
- Expected sources retrieved: True
- Answer: flushed_lsn ; log manager ; everything up to here is on stable storage . [2]
- Citations: ['lab08/9'], valid: True
- Decision: accepted
- Supported by the evidence: **yes** (supported)

## 2. paraphrased
- Question: Which statistics list the most frequent column values?
- Retrieved: lab06/6 (0.24); lab06/5 (0.19); lab07/24 (0.17); lab06/0 (0.17)
- Expected sources retrieved: True
- Answer: MCVs (most-common values) record frequent values and their frequencies over all rows. [2]
- Citations: ['lab06/5'], valid: True
- Decision: accepted
- Supported by the evidence: **yes** (supported)

## 3. needs two passages
- Question: What are MCVs, and what does the master record store?
- Retrieved: lab08/13 (0.14); lab02/5 (0.14); lab06/17 (0.14); lab06/7 (0.14)
- Expected sources retrieved: True
- Answer: Start at the master record's checkpoint (or LSN 1 when there is none) and scan forward to the end of the stable log. [1]
- Citations: ['lab08/13'], valid: True
- Decision: accepted
- Supported by the evidence: **no** (retrieval failure)

## 4. unrelated
- Question: What is the boiling point of water at sea level?
- Retrieved: lab07/11 (0.17); lab08/12 (0.14); lab04/2 (0.13); lab04/9 (0.12)
- Expected sources retrieved: True
- Answer: INSUFFICIENT EVIDENCE - the lab guides do not answer this.
- Citations: none, valid: True
- Decision: rule D: 3 of 5 question words never occur in the guides (boil, water, sea)
- Supported by the evidence: **yes** (correct abstention)

## 5. misleading premise
- Question: Why is the Lab 4 B+ tree stored on disk pages with a write-ahead log?
- Retrieved: lab04/23 (0.22); lab03/7 (0.22); lab07/3 (0.19); lab04/22 (0.17)
- Expected sources retrieved: True
- Answer: The LSM tree has no write-ahead log, so the memtable is lost on a crash; it does not reload existing SSTables on start; one lock protects the whole tree; compaction runs in the foreground inside put. [1] With 90% inserts the R-tree is only 2.6× ahead, and with 100% inserts the list would win. [4]
- Citations: ['lab04/23', 'lab04/22'], valid: True
- Decision: accepted
- Supported by the evidence: **no** (answered although the premise is unsupported)

## Comparison on question 2

| k | chunks | n | retrieved | fact found | answer (first 100 characters) |
|---|---|---|---|---|---|
| 2 | 100/20 | 152 | lab06/6 (0.24); lab06/5 (0.19) | yes | MCVs (most-common values) record frequent values and their frequencies over all rows. [2] |
| 5 | 100/20 | 152 | lab06/6 (0.24); lab06/5 (0.19); lab07/24 (0.17); lab06/0 (0.17); lab07/16 (0.15) | yes | MCVs (most-common values) record frequent values and their frequencies over all rows. [2] |
| 2 | 200/40 | 76 | lab06/3 (0.18); lab07/12 (0.17) | yes | MCVs (most-common values) record frequent values and their frequencies over all rows. [1] |
| 5 | 200/40 | 76 | lab06/3 (0.18); lab07/12 (0.17); lab06/2 (0.15); lab06/6 (0.12); lab08/10 (0.11) | yes | MCVs (most-common values) record frequent values and their frequencies over all rows. [1] |
