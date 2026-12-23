"""End-to-end CoheraText pipeline with switches for every ablation."""
from agents.cross_document_aggregation import CrossDocumentAggregationAgent
from agents.hamilton_packing import HamiltonPackingAgent, render_flat
from utils.embeddings import Embedder
from utils.nli import NLIScorer

DEFAULT_FLAGS = {"use_packing": True, "use_aggregation": True, "use_contradiction": True,
                 "use_redundancy_filter": True}


def make_embedder(cfg):
    e = cfg["embedding"]
    return Embedder(e["backend"], e["model"], e.get("batch_size", 64))


def make_nli(cfg):
    n = cfg["nli"]
    return NLIScorer(n["backend"], n["model"], n.get("batch_size", 32), n.get("max_length", 320))


def make_token_counter(cfg):
    g = cfg["generator"]
    if g.get("count_backend", "tokenizer") == "approx":
        return None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g["model"])
    return lambda t: len(tok.encode(t, add_special_tokens=False))


class CoheraTextPipeline:
    def __init__(self, cfg, generator_checkpoint=None, flags=None, embedder=None, nli=None,
                 load_generator=True, count_tokens=None):
        self.cfg = cfg
        self.flags = {**DEFAULT_FLAGS, **(flags or {})}
        self.embedder = embedder or make_embedder(cfg)
        self.nli = nli or make_nli(cfg)
        pk = dict(cfg["packing"])
        pk["use_redundancy_filter"] = self.flags["use_redundancy_filter"]
        ag = dict(cfg["aggregation"])
        ag["detect_contradictions"] = self.flags["use_contradiction"]
        ag["dedupe"] = self.flags["use_redundancy_filter"]
        counter = count_tokens if count_tokens is not None else make_token_counter(cfg)
        self.packer = HamiltonPackingAgent(self.embedder, pk, counter)
        self.aggregator = CrossDocumentAggregationAgent(self.embedder, self.nli, ag)
        self.generator = None
        if load_generator:
            from agents.faithful_generator import FaithfulGeneratorAgent
            self.generator = FaithfulGeneratorAgent(generator_checkpoint or cfg["generator"]["model"], cfg["generator"])

    def build_input(self, documents):
        """Agents 1 + 2 -> text for the generator (plus traceable intermediate objects)."""
        if self.flags["use_packing"]:
            pk = self.packer.pack(documents)
            sel, E, pstats = pk["selected"], pk["embeddings"], pk["stats"]
        else:
            sel, E, pstats = self.packer.naive_select(documents), None, {"packing": "naive round-robin lead"}
        if self.flags["use_aggregation"]:
            rep = self.aggregator.aggregate(sel, embeddings=E)
            text = rep.text
        else:
            rep, text = None, render_flat(sel)
        return {"input": text, "units": sel, "rep": rep, "packing_stats": pstats}

    def summarize(self, documents, verify=True):
        built = self.build_input(documents)
        summary = self.generator.generate([built["input"]])[0]
        extra = {"input_text": built["input"], "packing_stats": built["packing_stats"],
                 "aggregation_stats": built["rep"].stats if built["rep"] else None,
                 "conflicts": [{"docs": [c.a_doc + 1, c.b_doc + 1], "kind": c.kind, "status": c.status}
                               for c in (built["rep"].conflicts if built["rep"] else [])]}
        if verify:
            trace = self.generator.verify(summary, built["units"], self.embedder, self.nli)
            extra["trace"] = trace
            if self.cfg["generator"].get("verify", {}).get("drop_unsupported", False) and trace:
                kept = [t["sentence"] for t in trace if t["supported"]]
                summary = " ".join(kept) if kept else summary
        return {"prediction": summary, "extra": extra}
