"""Shared data structures passed between the three agents (keeps source traceability)."""
from dataclasses import asdict, dataclass, field


@dataclass
class SentenceUnit:
    doc_id: int            # 0-based index of the source document inside the cluster
    sent_id: int           # 0-based index of the sentence inside that document (after filtering)
    text: str
    score: float = 0.0     # Agent-1 salience in [0, 1]
    components: dict = field(default_factory=dict)
    n_tokens: int = 0

    @property
    def key(self):
        return (self.doc_id, self.sent_id)

    def to_dict(self):
        return {"doc": self.doc_id, "sent": self.sent_id, "text": self.text, "score": round(float(self.score), 4),
                "components": {k: round(float(v), 4) for k, v in self.components.items()}}


@dataclass
class Conflict:
    a: int                 # index into the unit list given to Agent 2
    b: int
    a_doc: int
    b_doc: int
    a_text: str
    b_text: str
    kind: str              # 'nli' | 'numeric' | 'nli+numeric'
    score: float
    status: str = "unresolved"   # 'unresolved' | 'majority_a' | 'majority_b'
    support_a: int = 1
    support_b: int = 1


@dataclass
class ClaimGroup:
    gid: int
    kept: list             # SentenceUnits that are written into the generator input
    members: list          # ALL SentenceUnits aligned to this group (provenance, incl. merged duplicates)
    entities: list
    doc_ids: list
    priority: float
    conflicts: list = field(default_factory=list)


@dataclass
class AggregatedRepresentation:
    groups: list
    conflicts: list
    text: str
    stats: dict

    def to_dict(self):
        return {
            "stats": self.stats,
            "groups": [{"gid": g.gid, "docs": [d + 1 for d in g.doc_ids], "entities": g.entities,
                        "kept": [u.to_dict() for u in g.kept],
                        "merged_duplicates": [list(u.key) for u in g.members if u not in g.kept]}
                       for g in self.groups],
            "conflicts": [asdict(c) for c in self.conflicts],
        }
