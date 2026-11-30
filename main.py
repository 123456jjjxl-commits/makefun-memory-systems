#!/usr/bin/env python3
"""Memory retrieval system for make.fun's Memory Systems Challenge (memeval).

Reads one case from /input/<id>.in (or from argv[1]) and writes the ranked
evidence ids as a JSON array to /output/<id>.out (or argv[2]).

Method (stdlib only, deterministic, no network, no model):
  1. Eligibility filter, exactly memeval/PMB's `relevantBeliefs` tier:
     the event must belong to the asking user, must not be superseded,
     archived, resolved, an open question or pinned, must not be a
     user:universal preference, and its scope must share a domain with the
     query's scope (an event with no scope is in every scope).
  2. BM25 over weighted fields: content x1, canonical_name x3, aliases x2.
     Names and aliases matter because queries usually name the thing they
     ask about, and PMB beliefs are filed under those names.
  3. Fuzzy matching for query tokens that match nothing exactly anywhere
     in the case (typos such as "typsecript", prefixes such as "mongod",
     near-miss aliases such as "mongoose" ~ "moongoose"). A token counts
     as a fuzzy hit only at SequenceMatcher ratio >= 0.85, which keeps
     real near-words such as "mango" (0.80 vs "mongo") out.
  4. Phrase bonus for query bigrams appearing in the event text.
  5. Relation expansion: participants of a high-scoring relation event
     inherit half its score (e.g. "auth service dependencies" matches the
     auth->redis relation, and the redis entity it points at is evidence).
  6. Location questions ("which city does the user live in?") get a boost
     for events naming a place from a small built-in gazetteer of world
     cities and countries ("I moved to Lisbon in March").
  7. Empty-result gate: when the best score is below a fixed threshold
     the answer is [], because a query that only pinned facts, open
     questions, superseded beliefs or other users' beliefs speak to has
     an empty gold set, and any non-empty answer fails such a case.

Everything is deterministic: fixed weights, fixed thresholds, ties broken
by the event's sequence number. The same input always yields the same
output bytes.
"""

import json
import math
import os
import re
import sys
from collections import Counter
from difflib import SequenceMatcher

# ---------------------------------------------------------------------------
# Tunables (fixed; tuned once on the 77 public dev cases, not per case).
# ---------------------------------------------------------------------------
TOP_K = 10
ACCEPT_THRESHOLD = 2.0
FUZZY_MIN_RATIO = 0.85
FUZZY_WEIGHT = 0.8
PHRASE_WEIGHT = 0.6
RELATION_SHARE = 0.5
LOCATION_BOOST = 3.0
NAME_WEIGHT = 3
ALIAS_WEIGHT = 2
IDF_MIN_DOCS = 12  # floor on the corpus size used for idf, so a case with
# only two eligible events does not collapse every idf to ~log 2.

STOPWORDS = set(
    """the a an is are was were be been being have has had do does did
    will would shall should can could may might must
    how what which who whom whose when where why whether if then than so
    such only just also very really actually even still
    i me my mine we us our ours you your yours he him his she her hers
    it its they them their theirs this that these those there here
    himself herself itself themselves yourself yourselves
    and or of to in on for with by as at from about into over after
    before between through during under per via not no yes
    any go going gone tell tells say says give gives show shows list
    find finds get gets set sets use uses using used make makes made
    want wants need needs like please help helps know knows think thinks
    mean means way ways thing things stuff one two three first next new
    old best good better right wrong sure much many more most some all
    each every other another same different own let lets keep keeps
    am""".split()
)

# Small gazetteer of world cities and countries, for "which city / country /
# where do I live" questions. General world knowledge, not case data.
CITIES = set(
    """lisbon porto london paris berlin madrid rome milan venice naples
    barcelona valencia seville tokyo osaka kyoto seoul busan beijing
    shanghai shenzhen guangzhou chengdu hangzhou nanjing wuhan xian
    chongqing tianjin suzhou york angeles francisco diego chicago houston
    phoenix seattle boston austin denver miami atlanta portland
    toronto vancouver montreal calgary ottawa sydney melbourne brisbane
    perth auckland wellington singapore hong kong taipei mumbai delhi
    bangalore hyderabad chennai kolkata pune jaipur bangkok hanoi minh
    jakarta kuala lumpur manila amsterdam rotterdam dublin edinburgh
    glasgow manchester birmingham leeds vienna prague warsaw krakow
    budapest athens stockholm oslo copenhagen helsinki reykjavik zurich
    geneva brussels luxembourg monaco malta cyprus cairo lagos nairobi
    accra johannesburg durban casablanca algiers tunis marrakech dubai
    doha riyadh jeddah tel aviv jerusalem beirut amman baghdad tehran
    istanbul ankara izmir moscow petersburg kiev minsk tbilisi yerevan
    baku tashkent almaty astana bishkek dushanbe kabul islamabad karachi
    lahore dhaka kathmandu colombo mexico guadalajara monterrey paulo
    janeiro brasilia salvador santiago lima bogota quito aires montevideo
    caracas havana kingston nassau juan panama jose guatemala tegucigalpa
    managua""".split()
)
COUNTRIES = set(
    """portugal spain france germany italy england britain scotland wales
    ireland netherlands belgium switzerland austria poland greece turkey
    russia ukraine japan korea china india pakistan bangladesh nepal
    thailand vietnam indonesia malaysia philippines australia zealand
    canada mexico brazil argentina chile peru colombia venezuela ecuador
    bolivia uruguay paraguay egypt nigeria kenya ghana ethiopia morocco
    algeria tunisia africa israel jordan lebanon syria iraq iran arabia
    emirates qatar kuwait oman yemen america states kingdom""".split()
)
LOCATION_WORDS = {
    "city", "cities", "country", "countries", "live", "lives", "living",
    "reside", "resides", "residing", "based", "located", "hometown",
    "where",
}


def tokens(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def name_tokens(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower().replace("_", " "))


def is_eligible(event, request):
    """PMB relevantBeliefs eligibility; see module docstring step 1."""
    attrs = event.get("attributes") or {}
    if event.get("owner") != request.get("user"):
        return False
    if attrs.get("epistemic_status") in ("superseded", "archived"):
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") == "open_question":
        return False
    if attrs.get("pinned"):
        return False
    scope = attrs.get("scope")
    if scope and "user:universal" in scope:
        return False
    query_scope = request.get("scope") or []
    if scope and query_scope and not set(scope) & set(query_scope):
        return False
    return True


class Doc:
    __slots__ = ("event", "content_tokens", "tf", "length")

    def __init__(self, event):
        attrs = event.get("attributes") or {}
        self.event = event
        self.content_tokens = tokens(event.get("content") or "")
        name_toks = name_tokens(attrs.get("canonical_name") or "")
        alias_toks = []
        for alias in attrs.get("aliases") or []:
            alias_toks.extend(name_tokens(alias))
        weighted = (
            self.content_tokens
            + name_toks * NAME_WEIGHT
            + alias_toks * ALIAS_WEIGHT
        )
        self.tf = Counter(weighted)
        self.length = len(weighted)


def fuzzy_ratio(a, b):
    if a == b:
        return 1.0
    if len(a) < 4 or len(b) < 4:
        return 0.0
    if a.startswith(b) or b.startswith(a):
        return 0.92
    return SequenceMatcher(None, a, b).ratio()


def retrieve(case):
    request = case.get("request") or {}
    query = request.get("query") or ""
    if not query.strip():
        return []
    query_tokens = [t for t in tokens(query) if t not in STOPWORDS and len(t) > 1]
    if not query_tokens:
        return []
    top_k = (request.get("budget") or {}).get("top_k") or TOP_K

    docs = [Doc(e) for e in case.get("events") or [] if is_eligible(e, request)]
    if not docs:
        return []
    n = len(docs)
    n_eff = max(n, IDF_MIN_DOCS)
    df = Counter()
    for doc in docs:
        for term in set(doc.tf):
            df[term] += 1
    avg_len = sum(doc.length for doc in docs) / n

    # Fuzzy partners, computed once per unmatched query token over the
    # corpus vocabulary (cheap: only tokens with no exact match anywhere).
    vocab = sorted({term for doc in docs for term in doc.tf})
    fuzzy_partner = {}
    for qt in query_tokens:
        if qt in df:
            continue
        best_tok, best_ratio = None, 0.0
        for dt in vocab:
            if abs(len(dt) - len(qt)) > 3:
                continue
            if dt[0] != qt[0] and not (
                dt.startswith(qt[:3]) or qt.startswith(dt[:3])
            ):
                continue
            ratio = fuzzy_ratio(qt, dt)
            if ratio > best_ratio:
                best_ratio, best_tok = ratio, dt
        if best_ratio >= FUZZY_MIN_RATIO:
            fuzzy_partner[qt] = (best_tok, best_ratio)

    location_intent = bool(set(query_tokens) & LOCATION_WORDS)
    query_bigrams = set(zip(tokens(query), tokens(query)[1:]))
    idf_unmatched = math.log(1 + (n_eff + 0.5) / 0.5)

    scores = [0.0] * n
    for i, doc in enumerate(docs):
        score = 0.0
        doc_terms = set(doc.tf)
        for qt in query_tokens:
            if qt in doc.tf:
                idf = math.log(1 + (n_eff - df[qt] + 0.5) / (df[qt] + 0.5))
                tf = doc.tf[qt]
                score += (
                    idf
                    * tf
                    * 2.2
                    / (tf + 1.2 * (1 - 0.75 + 0.75 * doc.length / avg_len))
                )
            elif qt in fuzzy_partner:
                partner, ratio = fuzzy_partner[qt]
                if partner in doc_terms:
                    score += FUZZY_WEIGHT * ratio * idf_unmatched
        content_bigrams = set(
            zip(doc.content_tokens, doc.content_tokens[1:])
        )
        score += PHRASE_WEIGHT * len(query_bigrams & content_bigrams)
        if location_intent and (
            set(doc.content_tokens) & CITIES or set(doc.content_tokens) & COUNTRIES
        ):
            score += LOCATION_BOOST
        scores[i] = score

    # Relation expansion: a relation's participants inherit half its score.
    # Computed from the pre-expansion scores, taking the max when several
    # relations point at the same participant.
    by_id = {doc.event["id"]: i for i, doc in enumerate(docs)}
    extra = [0.0] * n
    for i, doc in enumerate(docs):
        attrs = doc.event.get("attributes") or {}
        if attrs.get("type") == "relation" and scores[i] > 0:
            for pid in attrs.get("participants") or []:
                j = by_id.get(pid)
                if j is not None:
                    extra[j] = max(extra[j], RELATION_SHARE * scores[i])
    for i in range(n):
        scores[i] += extra[i]

    order = sorted(
        range(n),
        key=lambda i: (-scores[i], docs[i].event.get("sequence", i)),
    )
    if not order or scores[order[0]] < ACCEPT_THRESHOLD:
        return []
    return [
        docs[i].event["id"] for i in order[:top_k] if scores[i] > 0
    ]


def find_case_files():
    """Return (input_path, output_path) for this run."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2 and sys.argv[1].endswith(".in"):
        stem = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        return sys.argv[1], os.path.join("/output", stem + ".out")
    input_dir = "/input"
    if not os.path.isdir(input_dir):
        input_dir = os.path.join(os.getcwd(), "input")
    names = sorted(
        f for f in os.listdir(input_dir) if f.endswith(".in")
    ) if os.path.isdir(input_dir) else []
    if not names:
        return None, None
    stem = os.path.splitext(names[0])[0]
    return os.path.join(input_dir, names[0]), os.path.join(
        "/output", stem + ".out"
    )


def main():
    input_path, output_path = find_case_files()
    answer = []
    try:
        if input_path:
            with open(input_path, "r", encoding="utf-8") as fh:
                case = json.load(fh)
            answer = retrieve(case)
    except Exception:
        answer = []
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")
        try:
            os.chmod(output_path, 0o644)
        except OSError:
            pass


if __name__ == "__main__":
    main()
