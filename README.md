# Northwind Labs – Shared GPU Job Broker (take-home)

A small service that accepts GPU jobs from teams, places them on rented nodes,
starts and stops nodes to control cost, reports cost per team, and finds similar
past failures (Retrieval / AI track). Everything runs on a **simulated clock**:
a week of traffic replays in a few seconds.

## Time and AI use

- **Started:** Tue 8 Dec 2026, 18:45 IST
- **Finished:** code complete Tue 8 Dec 2026, about 19:00 IST
- **Hours worked (incl. AI time):** about 15 minutes of build time (18:45–19:00 IST), working with Claude. Time I spent afterwards reading, running and understanding the code before submitting is not counted here.
- **AI tools:** Claude (Anthropic) via claude.ai. Claude wrote most of the code,
  tests and this README from my requirements and design discussion. I reviewed
  every file, ran the tests and the replay myself, and can explain and change all
  of it. Commits are co-authored with Claude to show this honestly.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                          # 28 tests, < 1 s
python -m broker.replay            # trace replay + policy comparison (~5 s)
python -m broker.retrieval         # precision@3 / @5 on the labelled queries
uvicorn broker.api:app --reload    # HTTP API, interactive docs at http://127.0.0.1:8000/docs
```

Python 3.10+. No external services, no model downloads, no secrets needed.

## Layout

| File | What it does |
|---|---|
| `broker/models.py` | `Job`, `Node`, node types and prices, limits |
| `broker/provider.py` | Fake cloud provider: bursty `CapacityUnavailable`, 4–8 min boot, ~3% dead launches, 10-node cap |
| `broker/broker.py` | The broker: queue, placement, launch backoff, idle reaper, lifecycle, event loop |
| `broker/cost.py` | Cost report per team for a time window (busy vs idle) |
| `broker/store.py` | Atomic JSON snapshot for restart safety |
| `broker/api.py` | FastAPI HTTP API |
| `broker/replay.py` | Trace cleaning, replay, wait percentiles, policy comparison |
| `broker/retrieval.py` | Failure-log search + evaluation |

## HTTP API

Times are simulated minutes since the service started. All responses are JSON.

| Method & path | Body / params | Returns |
|---|---|---|
| `POST /jobs` | `{team, gpus: 1\|2\|4\|8, est_minutes, priority: low\|normal\|high, idempotency_key?}` | 201 + job. Same `idempotency_key` again → the same job, no duplicate. Bad input → 422 |
| `GET /jobs/{id}` | | job (state: `queued` → `running` → `succeeded` \| `failed` \| `cancelled`) |
| `POST /jobs/{id}/cancel` | | job. Works while queued or running; on a finished job it is a no-op |
| `POST /jobs/{id}/complete` | `{ok: true\|false}` | job → `succeeded` / `failed`. 409 if not running |
| `GET /queue` | | queued jobs in the order the scheduler will consider them |
| `GET /nodes` | `?include_ended=true` | nodes with state, team, jobs, free GPUs |
| `GET /cost` | `?start=&end=` (minutes) | per team: GPU-hours, busy cost, idle cost, total; plus idle share |
| `GET /clock` · `POST /clock/advance` | `{minutes}` | simulated time; advancing runs every due event |
| `POST /failures/search` | `{query, k=5}` | similar past failures with resolutions (Retrieval track) |

```bash
curl -X POST localhost:8000/jobs -H 'content-type: application/json' \
  -d '{"team":"nlp","gpus":2,"est_minutes":60,"idempotency_key":"nlp-123"}'
curl -X POST localhost:8000/clock/advance -H 'content-type: application/json' -d '{"minutes":10}'
curl 'localhost:8000/cost?start=0&end=1440'
curl -X POST localhost:8000/failures/search -H 'content-type: application/json' \
  -d '{"query":"container killed with exit code 137"}'
```

## Design decisions

**Simulated clock and events.** `advance(t)` jumps from event to event:
provider events (node ready / node failed) and our own (job end in replay,
idle-reap check, launch retry). Handlers check current state before acting, so a
stale event (a reap for a node that got new work) is ignored instead of deleted.

**How I weighed the stakeholders.**
1. *Security* is a hard rule: **a node only ever runs one team's jobs.** Each node
   is owned by the team it was launched for. (Replay shows the price: about −1%
   cost and shorter waits without it. Not worth breaking the rule.)
2. *Finance* gets accountability: every dollar, including idle, is attributed
   to a team, and idle is reported separately.
3. *ML engineers'* "start within 10 minutes" is a goal, not a promise: a cold node
   alone takes 4–8 minutes, and the 10-node cap limits bursts. I optimise for
   good typical waits and bounded tail waits, at a reasonable cost.
4. *Platform team:* no paging. Provider failures are absorbed by backoff and
   retries, dead launches re-queue their jobs automatically, the service is one
   process with one state file, and everything is deterministic and testable.

**Placement (req 2).** Best fit: put the job on the node of its team with the
least spare room that still fits (ready nodes before booting ones). A job can
reserve space on a node that is still booting. If nothing fits, launch a node.
**Node size = smallest type that fits everything the team has waiting** (capped
at 8 GPUs). A lone job gets a cheap small node; a team with a backlog gets a bigger
node that many of its jobs can share. Reason: with only 10 nodes allowed, the
*number* of nodes is the bottleneck in a burst (see replay).

**Provider failures (req 2).** On `CapacityUnavailable` we stop launching and
retry with exponential backoff (1, 2, 4, 8, 16, 16… minutes). Failures come in
bursts, so hammering the provider is pointless; existing nodes keep serving
jobs meanwhile. A launch that never becomes ready (reported at 15 min) puts its
reserved jobs back at the front of the queue (they keep their submit time).
At the 10-node cap, if any node is idle we give up the longest-idle one to make
room, instead of waiting for the reaper.

**Idle reaper (req 3).** A node with no jobs for `idle_minutes` (default
**N = 10**) is terminated. Why 10: billing has a 10-minute minimum, and a new
node costs 4–8 minutes of paid boot time plus the job's wait. Keeping a node warm
for about as long as a fresh one costs is the classic "rent vs buy" balance:
it costs at most twice the ideal. The replay confirms N=10 is a good middle point.

**Lifecycle (req 4).** `queued → running → succeeded | failed | cancelled`.
Cancel works while queued (also when reserved on a booting node) and while
running (frees the GPUs at once). Completion comes from `POST /jobs/{id}/complete`,
or in the replay from the simulated clock at `actual_minutes`. The scheduler
only ever sees `est_minutes`.

**Priority and fairness (req 5).** Queue order is:
1. priority (high, normal, low);
2. **the team holding the fewest GPUs right now first** (fair share between teams);
3. submit time (FIFO).

High priority means "goes first", **not** pre-emption: running jobs are never
killed, because killing a job wastes the GPU-hours it already used and annoys
another team. Jobs that cannot be placed are skipped, so smaller jobs behind them
can still use free space (backfill). In the replay, the 163-job vision burst
on 5 Mar mostly delays vision itself; other teams keep p50 waits of 0–6 minutes.
Known gap: a large job can wait longer than smaller ones behind it (no reservation).

**Cost (req 6).** GPU-hours = requested GPUs × hours run. Each job pays its share
of the node while it runs (job GPUs / node GPUs × price). **All other node time
is idle cost, charged to the node's owning team**: boot time, waiting for the
reaper, empty GPUs, the 10-minute minimum and dead launches. That team's demand
created the node, so they are accountable (Finance's question), and showing idle
separately lets the platform team tune N. Windowed reports clip intervals to
`[start, end)`; the 10-minute top-up is counted when the node ends.

**Restart safety (req 7).** The whole state (jobs, nodes, event heap, idempotency
keys, simulated clock, and the fake provider including its random state) is saved
to `state.json` after every request that changes state. The write is atomic
(temp file + fsync + `os.replace`), so a crash leaves the last good snapshot. On
start the service loads it, time resumes where it stopped, and nodes are still alive
and billing. A test checks that a reloaded broker continues identically to one
that never stopped.

## Trace replay (req 8)

`python -m broker.replay --seeds 5`. Provider randomness is seeded; numbers below
are the mean of 5 seeds (per-team table: seed 1).

**Data problems and what I did:** 15 non-UTC timestamps converted to UTC; 15
out-of-order rows sorted; 14 exact duplicate rows treated as client retries and
dropped (the trace has no key); one 3-GPU job rounded up to 4; one 16-GPU job
rejected (no node type can hold it). Failed and cancelled rows run until their
`actual_minutes`, as the brief says. 479 jobs are replayed.

| Policy | Total cost | Idle share | Wait p50 | p90 | p99 | Started ≤10 min |
|---|---|---|---|---|---|---|
| **Ours:** team-isolated, node sized to team backlog, N=10 | **$3,030** | 25% | 7.0 | 104 | 135 | 59% |
| Smallest node that fits the job | $2,928 | 22% | 7.6 | 225 | 284 | 55% |
| Reaper N=2 | $2,900 | 22% | 7.1 | 118 | 153 | 59% |
| Reaper N=30 | $3,263 | 30% | 6.7 | 113 | 145 | 59% |
| Always gpu-l, pack jobs | $4,023 | 45% | 5.0 | 55 | 68 | 70% |
| No team isolation (breaks security) | $2,996 | 25% | 5.6 | 79 | 103 | 63% |

Per team (ours, seed 1), wait in minutes:

| Team | Jobs | p50 | p90 | p99 | Cost | of which idle |
|---|---|---|---|---|---|---|
| forecast | 63 | 0.0 | 16.9 | 40.5 | $310 | $128 |
| nlp | 81 | 5.9 | 9.8 | 54.8 | $524 | $121 |
| platform | 24 | 0.0 | 12.0 | 19.6 | $363 | $147 |
| speech | 56 | 6.2 | 26.5 | 101.0 | $1,161 | $111 |
| vision | 255 | 52.3 | 123.6 | 139.3 | $669 | $251 |

**Analysis.**
- **Main comparison (the alternative):** "smallest node that fits the job" is
  3% cheaper but the p90 wait more than doubles (225 vs 104 min). With 10 nodes
  of 1 GPU each, only 10 jobs can run during the vision burst. Sizing new nodes
  to the team's backlog uses the 10-node cap far better, for little extra cost.
- **Always gpu-l** gives the shortest waits but costs 33% more, nearly half of it
  idle. That is a choice for the business: if "start within 10 minutes" really is
  worth +$1,000 a week, it is the lever. I would not choose it by default.
- **Reaper N:** N=2 saves ~4% but has longer tail waits (more cold starts);
  N=30 costs 8% more for no real wait gain. N=10 is the middle point.
- **Security isolation** costs about 1% and some tail wait. Clearly worth it.
- Tail waits come almost all from the **vision burst** (163 jobs in 5 minutes)
  against the 10-node cap. Fairness keeps it from spilling onto other teams. A
  real fix is a per-team cap or asking for a higher provider quota, not scheduling tricks.
- Idle is ~25% of cost, below the "about a third" Finance saw. Each team now
  sees its own idle figure.

## Retrieval / AI track

`POST /failures/search` takes a pasted log or a free-text question and returns
the most similar past failures with their resolutions.

**Method** (offline, no model download, ~1 ms per query):
1. **Redact secrets** at load time (Bearer tokens, `*_PASSWORD=` / `*TOKEN*=`
   values; found in F017, F038, F051, F054). They are never indexed or returned.
2. **Drop noise lines** (INFO / DEBUG / WARN, heartbeats); they appear in every log.
3. **Normalise:** split identifiers, drop id-like numbers (step 7278) but keep codes
   (137, 401, 403), join phrases ("all-reduce" → allreduce, "times out" → timeout).
4. **Map everyday words to the logs' vocabulary** with a small domain map
   (e.g. "memory exhausted" / "exit code 137" → OOM, "blew up" / "infinite" →
   divergence, "vanished" / "spot" → pre-emption). Applied to logs and queries alike.
5. **BM25** over log signal + resolution text.
6. **Group by root cause** (same resolution = same cause). Logs with no resolution
   join the cause of their most similar log. Results come cause by cause.
7. **Abstain:** below a score threshold return nothing ("No similar past failure
   found") rather than a wrong match.

**Data problems:** secrets (redacted, above); F910–F912 have empty resolutions
(kept, since they are real OOM failures, shown as "no resolution recorded" plus
the fix used for that cause); F900 and F901 have identical logs but different
resolutions (both returned, flagged `conflicting_resolutions: true`).

**Results** on `01c_retrieval_queries.jsonl` (18 answerable questions):
**precision@3 = 1.00, precision@5 = 1.00**, and all 6 off-topic questions return
nothing.

**Honest caveat:** the domain map and the threshold were tuned while looking at
this labelled set, so 1.00 is optimistic. I also tried ~20 paraphrases of my own;
most work, misses were "distributed training stuck" and "spot instance preempted"
before I added those words. On new phrasings expect lower scores. Next step: add a
small embedding model (e.g. bge-small) and combine it with BM25 using reciprocal
rank fusion. That handles unseen wording without a hand-written map, at the cost
of a model download.

## What I cut, and what I'd do next

- **Interruptible nodes (35% price)** are not used. Next: run *low*-priority jobs
  on interruptible nodes. On the 2-minute notice, mark the node lost and re-queue
  its jobs at the front, keeping their submit time; count the lost run time
  as cost of the owning team.
- **Pre-emption** for high priority, and **per-team GPU caps / quotas**.
- Jobs that never finish: a timeout like 3× `est_minutes` and alerting.
- A real database (SQLite / Postgres) with an event log instead of one JSON
  snapshot (fine for this size, but O(state) per write).
- Auth on the API (team identity from a token, not the request body).
- Metrics for the platform team: queue length, oldest wait, provider failure rate, idle cost.

## Assumptions

- Times in the API are simulated minutes; the replay maps trace time to minutes since its first row.
- A job always runs on exactly one node; GPUs on a node are shared between jobs of one team.
- Dead launches are billed from launch until the failure report (15 min), charged to the owning team.
- Exact duplicate rows in the trace are retries of one submission.
- Cost numbers are in the same currency units as the price table.
