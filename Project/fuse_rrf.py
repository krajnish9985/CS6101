import gzip
import json
import math
import tarfile
from pathlib import Path

WORK_DIR = Path(".")
ARCHIVE_PATH = WORK_DIR / "dense_outputs.tar.gz"
EXTRACT_DIR = WORK_DIR

RRF_K = 60
TOP_K = 100

DATASETS = [
    {"dense_name": "nfcorpus",   "local_prefix": "nfcorpus"},
    {"dense_name": "scifact",    "local_prefix": "scifact"},
    {"dense_name": "trec-covid", "local_prefix": "covid"},
    {"dense_name": "dbpedia",    "local_prefix": "dbpedia"},
]


def extract_archive():
    if ARCHIVE_PATH.exists():
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(ARCHIVE_PATH, "r:gz") as tar:
            tar.extractall(path=EXTRACT_DIR)
        print(f"Extracted {ARCHIVE_PATH.name} -> {EXTRACT_DIR}/")


def load_jsonl(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    records = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def rrf_fuse(bm25_hits, dense_hits, k=60, top_k=100):

    bm25_map = {str(h["doc_id"]): h for h in bm25_hits}
    dense_map = {str(h["doc_id"]): h for h in dense_hits}

    all_doc_ids = set(bm25_map.keys()) | set(dense_map.keys())
    fused = []

    for did in all_doc_ids:
        b_hit = bm25_map.get(did)
        d_hit = dense_map.get(did)

        b_rank = int(b_hit["rank"]) if b_hit is not None else None
        d_rank = int(d_hit["rank"]) if d_hit is not None else None

        rrf_score = 0.0
        if b_rank is not None:
            rrf_score += 1.0 / (k + b_rank)
        if d_rank is not None:
            rrf_score += 1.0 / (k + d_rank)

        fused.append({
            "doc_id": did,
            "rrf_score": rrf_score,
            "bm25_rank": b_rank,
            "dense_rank": d_rank,
            "bm25_score": float(b_hit["bm25_score"]) if b_hit is not None else None,
            "dense_score": float(d_hit["dense_score"]) if d_hit is not None else None,
        })

    # THis is for Deterministic tie-breaking
    fused.sort(
        key=lambda x: (
            -x["rrf_score"],
            min(x["bm25_rank"] or 10**9, x["dense_rank"] or 10**9),
            x["doc_id"],
        )
    )

    for idx, item in enumerate(fused[:top_k], start=1):
        item["rank"] = idx

    return fused[:top_k]


# Evaluation Metrics.
def evaluate_run(qrels_by_qid, run_by_qid):
    ndcg1_list, ndcg10_list, recall100_list, map_list, mrr10_list = [], [], [], [], []

    for qid, rel_map in qrels_by_qid.items():
        pos_docs = {did: rel for did, rel in rel_map.items() if rel > 0}
        if not pos_docs:
            continue

        ranked_docs = run_by_qid.get(qid, [])

        # Ideal DCG (TREC linear gain: rel / log2(rank + 1))
        ideal_rels = sorted(pos_docs.values(), reverse=True)

        def dcg(rels, cutoff):
            return sum(r / math.log2(i + 2) for i, r in enumerate(rels[:cutoff]))

        idcg1 = dcg(ideal_rels, 1)
        idcg10 = dcg(ideal_rels, 10)

        retrieved_rels = [pos_docs.get(did, 0) for did in ranked_docs]
        ndcg1_list.append(dcg(retrieved_rels, 1) / idcg1 if idcg1 > 0 else 0.0)
        ndcg10_list.append(dcg(retrieved_rels, 10) / idcg10 if idcg10 > 0 else 0.0)

        # Recall@100
        hits_100 = set(ranked_docs[:100]) & set(pos_docs.keys())
        recall100_list.append(len(hits_100) / len(pos_docs))

        # MAP
        num_rel_seen = 0
        prec_sum = 0.0
        for rank_idx, did in enumerate(ranked_docs, start=1):
            if did in pos_docs:
                num_rel_seen += 1
                prec_sum += num_rel_seen / rank_idx
        map_list.append(prec_sum / len(pos_docs))

        # MRR@10
        rr = 0.0
        for rank_idx, did in enumerate(ranked_docs[:10], start=1):
            if did in pos_docs:
                rr = 1.0 / rank_idx
                break
        mrr10_list.append(rr)

    n = len(ndcg10_list)
    return {
        "Queries": n,
        "nDCG@1": sum(ndcg1_list) / n,
        "nDCG@10": sum(ndcg10_list) / n,
        "Recall@100": sum(recall100_list) / n,
        "MAP": sum(map_list) / n,
        "MRR@10": sum(mrr10_list) / n,
    }


def process_dataset(dense_name, local_prefix):
    bm25_path = WORK_DIR / f"{local_prefix}_reranking_data.jsonl"
    if not bm25_path.exists():
        bm25_path = WORK_DIR / f"{dense_name}_reranking_data.jsonl"

    rel_path = WORK_DIR / f"{local_prefix}_relevant_docs.jsonl"
    if not rel_path.exists():
        rel_path = WORK_DIR / f"{dense_name}_relevant_docs.jsonl"

    dense_top100_path = EXTRACT_DIR / f"{dense_name}_dense_top100.jsonl.gz"
    dense_docs_path = EXTRACT_DIR / f"{dense_name}_dense_docs.jsonl.gz"
    out_path = WORK_DIR / f"{local_prefix}_hybrid_reranking_data.jsonl"

    bm25_records = {r["query_id"]: r for r in load_jsonl(bm25_path)}
    rel_records = {r["query_id"]: r["relevant_docs"] for r in load_jsonl(rel_path)}
    dense_records = {r["query_id"]: r for r in load_jsonl(dense_top100_path)}

    doc_text_store = {}
    for d in load_jsonl(dense_docs_path):
        doc_text_store[str(d["doc_id"])] = {"title": d.get("title", ""), "text": d.get("text", "")}
    for r in bm25_records.values():
        for doc in r.get("retrieved_docs", []):
            did = str(doc["doc_id"])
            if did not in doc_text_store:
                doc_text_store[did] = {"title": doc.get("title", ""), "text": doc.get("text", "")}

    qrels_by_qid = {}
    bm25_run, dense_run, hybrid_run = {}, {}, {}
    missing_texts = 0

    with open(out_path, "w", encoding="utf-8") as fout:
        for qid, bm25_rec in bm25_records.items():
            query_text = bm25_rec["query_text"]
            bm25_hits = bm25_rec.get("retrieved_docs", [])
            dense_hits = dense_records.get(qid, {}).get("results", [])
            gold_list = rel_records.get(qid, bm25_rec.get("relevant_docs", []))

            gold_rel_map = {str(g["doc_id"]): int(g["relevance"]) for g in gold_list if int(g["relevance"]) > 0}
            qrels_by_qid[qid] = gold_rel_map

            fused_hits = rrf_fuse(bm25_hits, dense_hits, k=RRF_K, top_k=TOP_K)

            retrieved_docs = []
            for item in fused_hits:
                did = item["doc_id"]
                info = doc_text_store.get(did)
                if info is None:
                    missing_texts += 1
                    info = {"title": "", "text": ""}

                retrieved_docs.append({
                    "rank": item["rank"],
                    "doc_id": did,
                    "rrf_score": item["rrf_score"],
                    "bm25_rank": item["bm25_rank"],
                    "dense_rank": item["dense_rank"],
                    "bm25_score": item["bm25_score"],
                    "dense_score": item["dense_score"],
                    "title": info["title"],
                    "text": info["text"],
                    "relevance": gold_rel_map.get(did, 0),
                })

            gold_ids = set(gold_rel_map.keys())
            retrieved_ids = {d["doc_id"] for d in retrieved_docs}
            retrieved_gold = gold_ids & retrieved_ids
            num_gold = len(gold_ids)

            gold_hybrid_ranks = {
                d["doc_id"]: d["rank"] for d in retrieved_docs if d["doc_id"] in gold_ids
            }

            hybrid_record = {
                "query_id": qid,
                "query_text": query_text,
                "retrieved_docs": retrieved_docs,
                "relevant_docs": gold_list,
                "stage1_stats": {
                    "num_retrieved": len(retrieved_docs),
                    "num_gold_docs": num_gold,
                    "num_gold_retrieved": len(retrieved_gold),
                    "recall_at_100": (len(retrieved_gold) / num_gold) if num_gold > 0 else None,
                    "gold_hybrid_ranks": gold_hybrid_ranks,
                },
            }
            fout.write(json.dumps(hybrid_record, ensure_ascii=False) + "\n")

            bm25_run[qid] = [str(d["doc_id"]) for d in bm25_hits]
            dense_run[qid] = [str(d["doc_id"]) for d in dense_hits]
            hybrid_run[qid] = [str(d["doc_id"]) for d in retrieved_docs]

    print(f"\n{'=' * 78}")
    print(f"DATASET: {local_prefix.upper()} -> Saved {out_path.name} (missing texts: {missing_texts})")
    print(f"{'=' * 78}")
    print(f"{'Retriever':<18} {'Queries':>7} {'nDCG@1':>9} {'nDCG@10':>9} {'Recall@100':>11} {'MAP':>9} {'MRR@10':>9}")
    print("-" * 78)
    for label, run in [("BM25", bm25_run), ("Dense (BGE-base)", dense_run), ("Hybrid (RRF k=60)", hybrid_run)]:
        m = evaluate_run(qrels_by_qid, run)
        print(
            f"{label:<18} {m['Queries']:>7} "
            f"{m['nDCG@1']:>9.4f} {m['nDCG@10']:>9.4f} {m['Recall@100']:>11.4f} "
            f"{m['MAP']:>9.4f} {m['MRR@10']:>9.4f}"
        )


if __name__ == "__main__":
    extract_archive()
    for cfg in DATASETS:
        process_dataset(cfg["dense_name"], cfg["local_prefix"])
