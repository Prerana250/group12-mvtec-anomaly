"""Step 3: cut train/good into the three disjoint pools and draw the nested budget subsets.

Pools (sizes in src/config.py):  fit   -> build the memory bank / train the autoencoder
                                 dev   -> choose checkpoints and hyperparameters
                                 calib -> set the alarm threshold, nothing else
Duplicate groups from step 2 are never split across pools.

Budget subsets: 5%, 20%, 50%, 100% of the fit pool (src/config.py), rounded to whole images.
For each seed, shuffle the fit pool once and take the first k images for every budget k. So
within a seed, the 5% set is inside the 20% set, which is inside the 50% set, and so on -- a budget effect cannot be confused with a different draw.

Outputs (commit them; these ARE the frozen splits):
  data/manifests/splits_<category>.json
  data/manifests/test_<category>.csv     test images with label, defect type and mask path

Usage:
    python scripts/03_make_splits.py --data-root /path/to/mvtec_ad
Refuses to overwrite existing split files unless --force is given.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (BUDGET_PERCENTS, CATEGORIES, MANIFEST_DIR, SEEDS, SPLIT_SEED,  # noqa: E402
                        SPLIT_SIZES, budget_count, budgets)
from src.io_utils import (mask_for, read_csv, rel, scan_category, sha256_file,  # noqa: E402
                          write_csv, write_json)


def split_groups(groups: dict[int, list[str]], sizes: dict[str, int], seed: int) -> dict[str, list[str]]:
    """Assign whole duplicate groups to pools so each pool gets exactly its target size.
    Largest groups first (random order among equal sizes); each goes to the pool with the most
    room left that can still hold it."""
    rng = random.Random(seed)
    order = list(groups)
    rng.shuffle(order)
    order.sort(key=lambda g: -len(groups[g]))  # stable sort keeps the shuffle for ties
    room = dict(sizes)
    pools = {name: [] for name in sizes}
    for g in order:
        members = groups[g]
        fits = [n for n in pools if room[n] >= len(members)]
        if not fits:
            raise SystemExit(f"Cannot place a duplicate group of size {len(members)} without breaking "
                             f"pool sizes {sizes}. Raise NEAR_DUP_MIN_CORR or revisit the sizes.")
        target = max(fits, key=lambda n: (room[n], n))
        pools[target].extend(members)
        room[target] -= len(members)
    assert all(v == 0 for v in room.values()), room
    return {n: sorted(v) for n, v in pools.items()}


def draw_subsets(fit_pool: list[str], category: str) -> dict:
    """Nested budget subsets: per seed, shuffle the (sorted) fit pool once, take the first k."""
    subsets = {}
    for seed in SEEDS:
        order = sorted(fit_pool)
        random.Random(1000 + seed).shuffle(order)
        subsets[str(seed)] = {str(k): sorted(order[:k]) for k in budgets(category)}
    return subsets


def make_category(data_root: Path, cat: str, out_dir: Path) -> None:
    group_file = out_dir / f"duplicate_groups_{cat}.csv"
    if not group_file.is_file():
        raise SystemExit(f"Run scripts/02_duplicate_audit.py first ({group_file} is missing).")
    rows = read_csv(group_file)
    groups: dict[int, list[str]] = {}
    for r in rows:
        groups.setdefault(int(r["group"]), []).append(r["path"])

    sizes = SPLIT_SIZES[cat]
    if sum(sizes.values()) != len(rows):
        raise SystemExit(f"{cat}: pool sizes add to {sum(sizes.values())} but there are {len(rows)} train normals")
    pools = split_groups(groups, sizes, SPLIT_SEED)

    # nested budgets per seed, drawn only from the fit pool
    subsets = draw_subsets(pools["fit"], cat)

    # sanity checks -- these are the leakage guarantees the proposal promises
    all_sets = [set(v) for v in pools.values()]
    assert sum(map(len, all_sets)) == len(set().union(*all_sets)), "pools overlap"
    path_group = {r["path"]: int(r["group"]) for r in rows}
    for name, members in pools.items():
        for other, om in pools.items():
            if name < other:
                assert not ({path_group[p] for p in members} & {path_group[p] for p in om}), \
                    f"duplicate group split across {name}/{other}"
    for seed, by_k in subsets.items():
        ks = sorted(by_k, key=int)
        for a, b in zip(ks, ks[1:]):
            assert set(by_k[a]) <= set(by_k[b]), f"seed {seed}: budget {a} not inside {b}"
        assert set(by_k[ks[-1]]) == set(pools["fit"])

    # test manifest (labels come from folder names; contents are not opened here)
    s = scan_category(data_root, cat)
    test_rows = []
    for defect, imgs in s["test"].items():
        for p in imgs:
            m = mask_for(p, data_root, cat)
            test_rows.append({"path": rel(p, data_root), "label": 0 if defect == "good" else 1,
                              "defect_type": defect,
                              "mask": rel(m, data_root) if defect != "good" else ""})
    write_csv(out_dir / f"test_{cat}.csv", test_rows)

    hashes = MANIFEST_DIR / "file_hashes.csv"
    write_json(out_dir / f"splits_{cat}.json", {
        "category": cat,
        "split_seed": SPLIT_SEED,
        "sizes": {k: len(v) for k, v in pools.items()},
        "budgets": budgets(cat),
        "budget_percents": {str(p): budget_count(cat, p) for p in BUDGET_PERCENTS},
        "seeds": SEEDS,
        "file_hashes_sha256": sha256_file(hashes) if hashes.is_file() else None,
        "pools": pools,
        "subsets": subsets,
    })
    multi = sum(1 for g in groups.values() if len(g) > 1)
    print(f"[{cat}] fit={len(pools['fit'])} dev={len(pools['dev'])} calib={len(pools['calib'])} "
          f"| {multi} duplicate groups kept intact | budgets {budgets(cat)} x seeds {SEEDS} "
          f"| test={len(test_rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES, choices=CATEGORIES,
                    help="run on a subset, e.g. --categories metal_nut")
    ap.add_argument("--out-dir", type=Path, default=MANIFEST_DIR)
    ap.add_argument("--force", action="store_true", help="overwrite existing frozen splits")
    args = ap.parse_args()
    for cat in args.categories:
        if (args.out_dir / f"splits_{cat}.json").exists() and not args.force:
            raise SystemExit(f"splits_{cat}.json already exists and is frozen. Use --force only "
                             "if the team agreed to re-split.")
    for cat in args.categories:
        make_category(args.data_root, cat, args.out_dir)


if __name__ == "__main__":
    main()
