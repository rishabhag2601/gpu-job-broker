"""Retrieval track: given a failed job's log or a free-text question, return the
most similar past failures and their resolutions.

    python -m broker.retrieval              # precision@3 / @5 on the labelled queries

How it works (no external model, runs offline in milliseconds):
1. Clean each log: redact secrets, drop noise lines (INFO / DEBUG / WARN and
   heartbeats appear in every log and say nothing about the cause).
2. Normalise text: lower-case, split on non-alphanumerics, drop numbers that
   are ids (step 7278, shard 4107) but keep meaningful codes (137, 401, 403).
3. Expand everyday words to the technical vocabulary the logs use, with a small
   hand-written domain map (e.g. "memory exhausted" -> oom, "blew up" -> diverged).
   This is applied to both queries and logs.
4. Score with BM25 over (log signal + recorded resolution). Including the
   resolution helps plain-English questions ("disk is full") match.
5. Group by root cause: logs with the same resolution text form one cause.
   Logs with no recorded resolution join the cause of their most similar log
   (by log text only). Causes are ranked by their best log score and results are
   returned cause by cause, so the top-k are dominated by the right cause.
6. Abstain: if the best score is below a threshold, return nothing rather than
   an unrelated failure (the labelled set has 6 off-topic questions).

Data problems and what we do:
- Secrets in logs (Bearer tokens, SERVICE_PASSWORD=...): redacted at load
  time, never indexed or returned.
- Empty resolution (F910-F912): kept (they are real OOM failures) and shown
  with "no resolution recorded", plus the fix used for the same cause.
- Same log, conflicting resolutions (F900 vs F901): both kept, each flagged
  with conflicting_resolutions so a human knows the fix is uncertain.
"""
import json
import math
import os
import re
from collections import Counter, defaultdict

DATA = os.path.join(os.path.dirname(__file__), "..", "data")

SECRET_PATTERNS = [
    (re.compile(r"(Bearer)\s+\S+", re.I), r"\1 [REDACTED]"),
    (re.compile(r"\b(\w*(?:PASSWORD|SECRET|TOKEN|API_KEY|APIKEY)\w*)\s*[=:]\s*\S+", re.I),
     r"\1=[REDACTED]"),
]
NOISE_PREFIXES = ("INFO", "DEBUG", "WARN")
KEEP_NUMBERS = {"137", "401", "403", "404", "500"}
STOPWORDS = set("""a an the to of in on for and or is are was were be been it its this that
with my our your i we you at by from as after before when while can cannot how do does did
what where which who why job jobs run running keeps says""".split())

# everyday words -> technical terms found in the logs (applied as extra tokens)
CONCEPTS = {
    "oom": ["memory", "oom", "oomkilled", "outofmemoryerror", "137", "exhausted",
            "allocate", "allocating"],
    "diverged": ["nan", "inf", "infinite", "infinity", "diverged", "divergence",
                 "blew", "exploded", "exploding"],
    "nccl": ["nccl", "allreduce", "collective", "communicator", "hang", "hangs",
             "stuck", "deadlock", "distributed", "interconnect"],
    "diskfull": ["space", "disk", "full", "scratch"],
    "preempted": ["interruptible", "interruption", "preempted", "preemption", "spot", "evicted", "reclaim", "reclaimed",
                  "termination", "terminated", "vanished", "lost", "taken", "notice"],
    "authtoken": ["token", "jwt", "expired", "bearer", "unauthorized", "forbidden", "403"],
    "imagepull": ["image", "pull", "registry", "docker", "download"],
    "dataaccess": ["permission", "permissionerror", "filenotfounderror", "missing",
                   "mount", "parquet"],
    "cudadriver": ["driver", "libcudnn", "cudnn", "cublaslt", "cublasltmatmulalgogetheuristic",
                   "nvidia", "mismatch", "old"],
}
# multi-word phrases -> one token, before splitting
PHRASES = [(re.compile(r"all[\s-]+reduce", re.I), "allreduce"),
           (re.compile(r"\b(?:times|timed)\s+out\b", re.I), "timeout"),
           (re.compile(r"\bout\s+of\s+memory\b", re.I), "oom")]
WORD_TO_CONCEPTS = defaultdict(set)
for concept, words in CONCEPTS.items():
    for w in words:
        WORD_TO_CONCEPTS[w].add(concept)


def redact(text):
    for pattern, repl in SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def signal(log):
    """Keep only the lines that describe the failure."""
    lines = [l for l in log.splitlines() if l.strip() and not l.startswith(NOISE_PREFIXES)]
    return "\n".join(lines) or log


def tokenize(text):
    for pattern, repl in PHRASES:
        text = pattern.sub(repl, text)
    out = []
    for tok in re.findall(r"[a-z0-9_.]+", text.lower()):
        for t in re.split(r"[._]", tok):
            if not t or t in STOPWORDS:
                continue
            if t.isdigit() and t not in KEEP_NUMBERS:
                continue
            out.append(t)
    concepts = [f"@{c}" for t in out for c in WORD_TO_CONCEPTS.get(t, ())]
    return out + concepts


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = sum(self.lens) / len(docs)
        self.k1, self.b = k1, b
        df = Counter(t for d in self.docs for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query, i):
        d, s = self.docs[i], 0.0
        for t in set(query):
            if t in d:
                tf = d[t]
                s += self.idf[t] * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return s


class FailureIndex:
    def __init__(self, path=os.path.join(DATA, "01b_failure_logs.jsonl"), min_score=4.0):
        self.min_score = min_score
        self.items = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    log = redact(r["log"])
                    self.items.append({"id": r["id"], "team": r.get("team"),
                                       "log": log, "signal": signal(log),
                                       "resolution": (r.get("resolution") or "").strip()})
        self.bm25 = BM25([tokenize(it["signal"] + " " + it["resolution"]) for it in self.items])
        self.log_only = BM25([tokenize(it["signal"]) for it in self.items])
        self._assign_causes()

    def _assign_causes(self):
        # same log text, different resolutions -> flag the conflict
        by_signal = defaultdict(set)
        for it in self.items:
            if it["resolution"]:
                by_signal[it["signal"]].add(it["resolution"])
        for it in self.items:
            it["conflicting_resolutions"] = len(by_signal[it["signal"]]) > 1
            it["cause"] = it["resolution"] or None
        # no resolution: join the cause of the most similar log that has one
        for i, it in enumerate(self.items):
            if it["cause"] is None:
                q = tokenize(it["signal"])
                best = max((j for j, o in enumerate(self.items) if o["resolution"]),
                           key=lambda j: self.log_only.score(q, j))
                it["cause"] = self.items[best]["resolution"]

    def search(self, query, k=5):
        q = tokenize(redact(query))
        scored = [(self.bm25.score(q, i), i) for i in range(len(self.items))]
        if not scored or max(scored)[0] < self.min_score:
            return []                       # nothing relevant: say so
        cause_best = defaultdict(float)
        for s, i in scored:
            c = self.items[i]["cause"]
            cause_best[c] = max(cause_best[c], s)
        # rank causes by their best hit; inside a cause, by the log's own score
        ranked = sorted(scored, key=lambda x: (-cause_best[self.items[x[1]]["cause"]],
                                               self.items[x[1]]["cause"], -x[0]))
        out = []
        for s, i in ranked[:k]:
            it = self.items[i]
            out.append({
                "id": it["id"], "score": round(s, 2), "team": it["team"],
                "log": it["signal"],
                "resolution": it["resolution"] or
                f"(no resolution recorded; same cause was fixed by: {it['cause']})",
                "conflicting_resolutions": it["conflicting_resolutions"],
            })
        return out


def evaluate(index, path=os.path.join(DATA, "01c_retrieval_queries.jsonl")):
    with open(path) as f:
        queries = [json.loads(l) for l in f if l.strip()]
    p = {3: [], 5: []}
    abstain_ok, unanswerable, misses = 0, 0, []
    for q in queries:
        hits = [h["id"] for h in index.search(q["query"], k=5)]
        expected = set(q["expected_ids"])
        if not expected:
            unanswerable += 1
            abstain_ok += not hits
            continue
        for k in (3, 5):
            p[k].append(sum(h in expected for h in hits[:k]) / k)
        if sum(h in expected for h in hits[:5]) < 5:
            misses.append((q["qid"], q["query"], hits))
    return {"precision@3": round(sum(p[3]) / len(p[3]), 3),
            "precision@5": round(sum(p[5]) / len(p[5]), 3),
            "answerable_queries": len(p[3]),
            "unanswerable_correctly_empty": f"{abstain_ok}/{unanswerable}",
            "imperfect": misses}


if __name__ == "__main__":
    result = evaluate(FailureIndex())
    for k, v in result.items():
        print(f"{k}: {v}")
