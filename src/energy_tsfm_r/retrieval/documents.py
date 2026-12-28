"""Versioned publication-time document retrieval and auditable event features."""

import re
from collections import Counter

import numpy as np
import pandas as pd

TOKENS = re.compile(r"[^\W_]+", re.UNICODE)
DISMISSED = {"dismissed", "cancelled", "canceled", "withdrawn", "gelöscht", "storniert"}


def tokenize(text):
    return TOKENS.findall(text.casefold())


def documents_available_at(documents, issue):
    """Return one visible revision per document for the requested UTC issue."""
    issue = pd.Timestamp(issue)
    if issue.tzinfo is None:
        raise ValueError("document issue must be timezone aware")
    available = pd.to_datetime(documents.available_at_utc, utc=True)
    published = pd.to_datetime(documents.source_publication_time_utc, utc=True)
    visible = documents[(available <= issue) & (published <= issue)].copy()
    visible = visible.sort_values(
        ["source_publication_time_utc", "revision_id", "available_at_utc"], kind="stable"
    )
    return visible.drop_duplicates("document_id", keep="last")


class DocumentIndex:
    def __init__(self, documents, embeddings=None):
        self.data = documents.copy().reset_index(drop=True)
        for field in ("available_at_utc", "source_publication_time_utc"):
            self.data[field] = pd.to_datetime(self.data[field], utc=True)
        if self.data[["available_at_utc", "source_publication_time_utc"]].isna().any().any():
            raise ValueError("publication and availability clocks are required")
        if (self.data.available_at_utc < self.data.source_publication_time_utc).any():
            raise ValueError("availability cannot precede publication")
        if self.data.duplicated(["document_id", "revision_id"]).any():
            raise ValueError("document revisions must be unique")
        texts = self.data.title.fillna("") + " " + self.data.text_or_excerpt.fillna("")
        self.terms = [Counter(tokenize(str(value))) for value in texts]
        self.embeddings = None if embeddings is None else np.asarray(embeddings)
        if self.embeddings is not None and len(self.embeddings) != len(self.data):
            raise ValueError("one document embedding is required for each version")

    def eligible(self, issue, region, days=14):
        issue = pd.Timestamp(issue)
        latest = documents_available_at(self.data, issue)
        visible = latest[
            latest.region.isin([region, "EU"])
            & ~latest.status.fillna("").str.casefold().isin(DISMISSED)
        ]
        if days is not None:
            visible = visible[visible.available_at_utc >= issue - pd.Timedelta(days=days)]
        return visible

    def active_events(self, issue, region, delivery):
        """Find issue-known intervals covering delivery, including long-lead notices."""
        visible = self.eligible(issue, region, days=None)
        active = visible[
            (visible.event_start <= delivery)
            & (visible.event_end.isna() | (visible.event_end > delivery))
        ]
        return active.assign(
            age_hours=(pd.Timestamp(issue) - active.available_at_utc).dt.total_seconds() / 3600,
            relevance=1.0,
        ).sort_values(["available_at_utc", "document_id"], ascending=[False, True])

    def search(
        self,
        issue,
        region,
        query,
        *,
        limit=5,
        days=14,
        control="relevant",
        seed=0,
        mode="lexical",
        query_embedding=None,
    ):
        visible = self.eligible(issue, region, days)
        if visible.empty:
            return visible.assign(
                relevance=pd.Series(dtype=float), age_hours=pd.Series(dtype=float)
            )
        qs = set(tokenize(query))
        docs = [self.terms[i] for i in visible.index]
        lengths = np.asarray([sum(doc.values()) for doc in docs])
        average = max(1.0, lengths.mean())
        score = np.zeros(len(docs))
        for term in sorted(qs):
            freq = np.array([doc[term] for doc in docs])
            df = np.count_nonzero(freq)
            idf = np.log1p((len(docs) - df + 0.5) / (df + 0.5))
            score += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * lengths / average))
        result = visible.assign(
            relevance=score,
            age_hours=(pd.Timestamp(issue) - visible.available_at_utc).dt.total_seconds() / 3600,
        )
        if mode in {"dense", "hybrid"}:
            if self.embeddings is None or query_embedding is None or control != "relevant":
                raise ValueError("dense ranking requires embeddings and the relevance search mode")
            cosine = self.embeddings[visible.index] @ np.asarray(query_embedding)
            result = result.assign(dense_similarity=cosine)
            dense = result.sort_values(["dense_similarity", "document_id"], ascending=[False, True])
            if mode == "dense":
                return dense.assign(relevance=dense.dense_similarity).head(limit)
            lexical = result[result.relevance > 0].sort_values(
                ["relevance", "document_id"], ascending=[False, True]
            )
            terms_rank = pd.Series(1 / (60 + np.arange(1, len(lexical) + 1)), index=lexical.index)
            dense_rank = pd.Series(1 / (60 + np.arange(1, len(dense) + 1)), index=dense.index)
            result["lexical_relevance"] = result.relevance
            result["relevance"] = dense_rank.add(terms_rank, fill_value=0)
            return result.sort_values(["relevance", "document_id"], ascending=[False, True]).head(
                limit
            )
        if mode != "lexical":
            raise ValueError(f"unknown document ranking mode {mode}")
        if control == "relevant":
            result = result[result.relevance > 0].sort_values(
                ["relevance", "available_at_utc", "document_id"], ascending=[False, False, True]
            )
        elif control == "irrelevant":
            result = result[result.relevance == 0].sort_values(
                ["available_at_utc", "document_id"], ascending=[False, True]
            )
        elif control == "shuffled":
            rng = np.random.default_rng(seed)
            result = result.iloc[rng.permutation(len(result))]
        else:
            raise ValueError(f"unknown document control {control}")
        return result.head(limit)


def event_features(evidence, delivery):
    """Use only the selected versions. Unknown MW remains distinct from zero MW."""
    if evidence.empty:
        return np.zeros(7)
    starts = evidence.event_start
    ends = evidence.event_end
    active = evidence[(starts <= delivery) & (ends.isna() | (ends > delivery))]
    facility = active.get("facility", active.document_id).replace("", np.nan)
    facility = facility.fillna(active.document_id)
    known = pd.to_numeric(active.unavailable_mw).groupby(facility).max().dropna()
    return np.array(
        [
            len(evidence),
            evidence.age_hours.min() / 24,
            evidence.relevance.max(),
            len(active),
            known.sum() / 1000,
            len(known),
            evidence.category.nunique(),
        ]
    )
