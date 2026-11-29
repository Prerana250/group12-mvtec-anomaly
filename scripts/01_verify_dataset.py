"""Step 1: check the downloaded MVTec AD copy before anyone uses it.

- counts train/test images, defect types and masks, and compares them with the published numbers
- confirms every defective test image has a mask and every image opens
- writes a SHA-256 of every file to data/manifests/file_hashes.csv (commit this file)
- optionally compares against a second copy (e.g. the official archive vs the Hugging Face copy)

Does NOT look at test-image content beyond "does it decode" -- nothing is scored here.

Usage:
    python scripts/01_verify_dataset.py --data-root /path/to/mvtec_ad
    python scripts/01_verify_dataset.py --data-root /path/hf_copy --compare-to /path/official
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CATEGORIES, EXPECTED, MANIFEST_DIR  # noqa: E402
from src.io_utils import (load_rgb, mask_for, read_csv, rel, scan_category,  # noqa: E402
                          sha256_file, write_csv)


def check_category(data_root: Path, cat: str, rows: list[dict]) -> list[str]:
    problems = []
    s = scan_category(data_root, cat)
    exp = EXPECTED[cat]

    n_train = len(s["train_good"])
    n_test_good = len(s["test"].get("good", []))
    defect_types = [d for d in s["test"] if d != "good"]
    n_defect = sum(len(s["test"][d]) for d in defect_types)

    print(f"\n[{cat}]")
    print(f"  train/good     {n_train:4d}   (expected {exp['train_good']})")
    print(f"  test/good      {n_test_good:4d}   (expected {exp['test_good']})")
    print(f"  test/defective {n_defect:4d}   (expected {exp['test_defect']})")
    print(f"  defect types   {len(defect_types):4d}   (expected {exp['defect_types']}): "
          + ", ".join(f"{d}={len(s['test'][d])}" for d in defect_types))

    for name, got, want in [("train/good", n_train, exp["train_good"]),
                            ("test/good", n_test_good, exp["test_good"]),
                            ("test/defective", n_defect, exp["test_defect"]),
                            ("defect types", len(defect_types), exp["defect_types"])]:
        if got != want:
            problems.append(f"{cat}: {name} count is {got}, expected {want}")

    # every defective test image needs its mask
    for d in defect_types:
        for img in s["test"][d]:
            if not mask_for(img, data_root, cat).is_file():
                problems.append(f"{cat}: missing mask for {rel(img, data_root)}")

    # every file must decode; record its hash and size
    groups = [("train", "good", s["train_good"])]
    groups += [("test", d, imgs) for d, imgs in s["test"].items()]
    groups += [("mask", d, imgs) for d, imgs in s["masks"].items()]
    for split, label, imgs in groups:
        for p in imgs:
            try:
                im = load_rgb(p)
                w, h = im.size
            except Exception as e:  # noqa: BLE001
                problems.append(f"{cat}: cannot open {rel(p, data_root)}: {e}")
                w = h = -1
            rows.append({"category": cat, "split": split, "label": label,
                         "path": rel(p, data_root), "width": w, "height": h,
                         "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    sizes = {(r["width"], r["height"]) for r in rows if r["category"] == cat and r["split"] != "mask"}
    print(f"  image sizes    {sorted(sizes)}")
    return problems


def compare(rows: list[dict], other_root: Path) -> list[str]:
    problems = []
    for r in rows:
        other = other_root / r["path"]
        if not other.is_file():
            problems.append(f"only in first copy: {r['path']}")
        elif sha256_file(other) != r["sha256"]:
            problems.append(f"content differs: {r['path']}")
    print(f"\nCompared {len(rows)} files against {other_root}: {len(problems)} differences")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES, choices=CATEGORIES,
                    help="run on a subset, e.g. --categories metal_nut")
    ap.add_argument("--compare-to", type=Path, help="second copy of the dataset to diff against")
    ap.add_argument("--out", type=Path, default=MANIFEST_DIR / "file_hashes.csv")
    args = ap.parse_args()

    rows, problems = [], []
    for cat in args.categories:
        problems += check_category(args.data_root, cat, rows)

    if args.compare_to:
        problems += compare(rows, args.compare_to)

    # if a committed hash file already exists, make sure this copy matches it for the categories
    # checked now; rows for other categories are kept as they are
    kept = []
    if args.out.is_file():
        prev = read_csv(args.out)
        kept = [r for r in prev if r["category"] not in args.categories]
        old = {r["path"]: r["sha256"] for r in prev if r["category"] in args.categories}
        seen = {r["category"] for r in prev}  # only compare categories hashed before
        new = {r["path"]: r["sha256"] for r in rows if r["category"] in seen}
        if old and old != new:
            changed = sorted(set(old.items()) ^ set(new.items()))
            problems.append(f"{len(changed)} entries differ from the committed {args.out.name} "
                            "(different dataset copy?)")
        elif old:
            print(f"\nMatches committed {args.out.name}.")
    rows = sorted(kept + rows, key=lambda r: (r["category"], r["path"]))
    write_csv(args.out, rows)
    print(f"Wrote {len(rows)} file hashes to {args.out}")

    if problems:
        print(f"\nFAILED with {len(problems)} problem(s):")
        for p in problems[:50]:
            print("  -", p)
        sys.exit(1)
    print("\nOK: dataset matches the published counts.")


if __name__ == "__main__":
    main()
