#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import sys
from collections import Counter


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python3 scripts/error_mine.py DIFF.csv")
        return 2

    diff_path = sys.argv[1]

    type_counts = Counter()
    tag_conf = Counter()        # (ref_tag, pred_tag)
    seg_conf = Counter()        # (ref_seg, pred_seg)
    type_conf = Counter()       # (ref_type, pred_type)
    missing = Counter()         # (ref_word, ref_seg, ref_tag, ref_type, seg_no)
    extra = Counter()           # (pred_word, pred_seg, pred_tag, pred_type, seg_no)

    with open(diff_path, "r", encoding="utf-8-sig", errors="ignore", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            t = (row.get("Type") or "").strip()
            type_counts[t] += 1

            if t == "DIFF":
                rt = (row.get("Ref_Morph_Tag") or "").strip()
                pt = (row.get("Pred_Morph_Tag") or "").strip()
                rs = (row.get("Ref_Segmented_Word") or "").strip()
                ps = (row.get("Pred_Segmented_Word") or "").strip()
                rty = (row.get("Ref_Morph_Type") or "").strip()
                pty = (row.get("Pred_Morph_Type") or "").strip()
                if rt or pt:
                    tag_conf[(rt, pt)] += 1
                if rs or ps:
                    seg_conf[(rs, ps)] += 1
                if rty or pty:
                    type_conf[(rty, pty)] += 1

            elif t == "MISSING_IN_PRED":
                key = (
                    (row.get("Ref_Word") or "").strip(),
                    (row.get("Ref_Segmented_Word") or "").strip(),
                    (row.get("Ref_Morph_Tag") or "").strip(),
                    (row.get("Ref_Morph_Type") or "").strip(),
                    (row.get("Segment_No") or "").strip(),
                )
                missing[key] += 1

            elif t == "EXTRA_IN_PRED":
                key = (
                    (row.get("Pred_Word") or "").strip(),
                    (row.get("Pred_Segmented_Word") or "").strip(),
                    (row.get("Pred_Morph_Tag") or "").strip(),
                    (row.get("Pred_Morph_Type") or "").strip(),
                    (row.get("Segment_No") or "").strip(),
                )
                extra[key] += 1

    print("\n=== DIFF TYPE COUNTS ===")
    for k, v in type_counts.most_common():
        print(k, v)

    print("\n=== TOP 30 TAG CONFUSIONS (ref -> pred) ===")
    for (rt, pt), c in tag_conf.most_common(30):
        print(f"{rt:20s} -> {pt:20s} : {c}")

    print("\n=== TOP 30 TYPE CONFUSIONS (ref -> pred) ===")
    for (rt, pt), c in type_conf.most_common(30):
        print(f"{rt:20s} -> {pt:20s} : {c}")

    print("\n=== TOP 30 SEGMENT CONFUSIONS (ref -> pred) ===")
    for (rs, ps), c in seg_conf.most_common(30):
        print(f"{rs:15s} -> {ps:15s} : {c}")

    print("\n=== TOP 30 MISSING (ref) ===")
    for k, c in missing.most_common(30):
        print(c, k)

    print("\n=== TOP 30 EXTRA (pred) ===")
    for k, c in extra.most_common(30):
        print(c, k)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

