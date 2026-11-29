KCIA v150.46 — source-validation summary
Original user-uploaded base: KCIA_v150_45_certified_delta_archives_full.zip
No changes to signed wire protocol, LoHA physical rank, journal durability, live quorum vote logic, or automatic old-model deletion.
Optional external archive: opt-in only, after certified Epoch activation; parent and child quorum verified, archive budgeted, original checkpoints retained.
Verified cold recovery: only reconstructs missing (not corrupt) active shards from quorum-bound archive + complete parent. Existing healthy active checkpoint uses normal v2 boot without duplicate SHA scan or requiring the external archive.
Local tests: 221 passed on wider epoch/Qwen/GUI suite prior to final fast-boot micro-optimization; focused suite 23 passed after fast-boot change. Additional tests confirm startup on disconnected external volumes and lock-protected crash-stage cleanup.
Known pre-existing failing test on v150.45: tests/test_live_disk_optimizer_v59.py::test_real_elastic_train_live_with_disk_moments (SimpleNamespace lacks target_scope).
No real macOS MPS, multi-device WAN or full model checkpoint/delta throughput benchmark was run.
Important limitation: no direct vote/peer serving from delta, no automatic GC of certified full shards, no removal of initial full-checkpoint space requirement.
