import argparse
import os
import numpy as np
from store import VectorStore
from ivf import IVFIndex


def ensure_npz(path):
    return path if path.endswith(".npz") else path + ".npz"


def parse_vector(text):
    return np.array([float(x) for x in text.split(",")])


def load_store(path):
    path = ensure_npz(path)
    if not os.path.exists(path):
        raise ValueError(f"store file not found: {path}")
    return VectorStore.load(path)


def cmd_add(args):
    path = ensure_npz(args.store)
    vec = parse_vector(args.vector)
    if os.path.exists(path):
        store = VectorStore.load(path)
    else:
        store = VectorStore(dim=len(vec))      # dim pehle vector se pata chalta hai
    store.add(args.id, vec)                    # apne add ke arguments ka order check karo
    store.save(path)
    print(f"Added {args.id}. Store now has {len(store)} vectors.")


def cmd_search(args):
    if not args.index and not args.store:
        raise ValueError("give --store (brute force) or --index (IVF)")
    q = parse_vector(args.vector)
    if args.index:
        index_path = ensure_npz(args.index)
        if not os.path.exists(index_path):
            raise ValueError(f"index file not found: {index_path}")
        index = IVFIndex.load(index_path)
        results = index.search(q, k=args.k, clusters_to_search=args.nprobe)
    else:
        store = load_store(args.store)
        results = store.search(q, k=args.k, metric=args.metric)
    for id_, score in results:
        print(f"{id_}\t{score:.4f}")


def cmd_build_index(args):
    store = load_store(args.store)
    if len(store) == 0:
        raise ValueError("store is empty")
    ids = list(store.vector.keys())
    vectors = np.array(list(store.vector.values()))
    index = IVFIndex(n_clusters=args.n_clusters, metric=args.metric)
    index.build(ids, vectors)
    index.save(args.out)
    print(f"Built IVF index with {args.n_clusters} clusters over {len(ids)} vectors "
          f"-> {ensure_npz(args.out)}")


def cmd_info(args):
    store = load_store(args.store)
    print(f"vectors: {len(store)}")
    print(f"dimension: {store.dim}")


def main():
    parser = argparse.ArgumentParser(description="VectorForge: vector search engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("add", help="add one vector")
    p.add_argument("--store", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--vector", required=True, help='comma separated, e.g. "1,2,3"')
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("search", help="find nearest vectors")
    p.add_argument("--store", help="store file (brute force search)")
    p.add_argument("--vector", required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--metric", default="cosine", choices=["cosine", "dot", "euclidean"])
    p.add_argument("--index", help="IVF index file (approximate search)")
    p.add_argument("--nprobe", type=int, default=4, help="clusters_to_search for IVF")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("build-index", help="build an IVF index from a store")
    p.add_argument("--store", required=True)
    p.add_argument("--out", required=True, help="index file to write")
    p.add_argument("--n-clusters", type=int, required=True)
    p.add_argument("--metric", default="cosine", choices=["cosine", "dot", "euclidean"])
    p.set_defaults(func=cmd_build_index)

    p = sub.add_parser("info", help="show store details")
    p.add_argument("--store", required=True)
    p.set_defaults(func=cmd_info)

    args = parser.parse_args()
    try:
        args.func(args)
    except ValueError as e:
        print("Error:", e)


if __name__ == "__main__":
    main()