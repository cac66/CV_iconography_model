"""2026-12 모델 개선 전/후 성능을 기록하기 위한 비교 도구.

evaluate.py --tag baseline 로 개선 전, --tag v2 로 개선 후를 각각 돌리면
runs/eval/eval_<tag>_<run_id>.json이 생긴다. 이 둘을 넘기면 지표별 delta를
터미널에 출력하고 markdown 표로 저장한다.

실행: python3 src/eval/compare_runs.py --before runs/eval/eval_baseline_*.json --after runs/eval/eval_v2_*.json
"""

import argparse
import json
from pathlib import Path


def _get(d, *keys):
    for k in keys:
        if d is None:
            return None
        d = d.get(k)
    return d


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _delta(before, after):
    if before is None or after is None:
        return "-"
    return f"{after - before:+.4f}"


def compare(before_path: Path, after_path: Path):
    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))

    rows = []
    rows.append(("tag", _fmt(before.get("tag")), _fmt(after.get("tag")), ""))

    rows.append(("detector mAP@0.5", _fmt(_get(before, "detector", "map50")),
                 _fmt(_get(after, "detector", "map50")),
                 _delta(_get(before, "detector", "map50"), _get(after, "detector", "map50"))))
    rows.append(("detector mAP@0.5:0.95", _fmt(_get(before, "detector", "map50_95")),
                 _fmt(_get(after, "detector", "map50_95")),
                 _delta(_get(before, "detector", "map50_95"), _get(after, "detector", "map50_95"))))

    for name in sorted(set(list(_get(before, "subject_classifier") or {}) + list(_get(after, "subject_classifier") or {}))):
        for metric in ["mAP", "top1_acc", "top3_acc"]:
            b = _get(before, "subject_classifier", name, metric)
            a = _get(after, "subject_classifier", name, metric)
            rows.append((f"{name}.{metric}", _fmt(b), _fmt(a), _delta(b, a)))

    for metric in ["precision", "recall", "tp", "fp", "fn", "tn"]:
        b = _get(before, "abstention", metric)
        a = _get(after, "abstention", metric)
        d = _delta(b, a) if isinstance(b, float) or isinstance(a, float) else "-"
        rows.append((f"abstention.{metric}", _fmt(b), _fmt(a), d))

    # F1 derived (precision/recall로부터) — abstention 단일 수치로 개선 여부를 빠르게 보기 위함
    def f1(p, r):
        if p is None or r is None or (p + r) == 0:
            return None
        return 2 * p * r / (p + r)

    b_f1 = f1(_get(before, "abstention", "precision"), _get(before, "abstention", "recall"))
    a_f1 = f1(_get(after, "abstention", "precision"), _get(after, "abstention", "recall"))
    rows.append(("abstention.F1 (derived)", _fmt(b_f1), _fmt(a_f1), _delta(b_f1, a_f1)))

    return rows


def main():
    ap = argparse.ArgumentParser(description="evaluate.py 결과 두 개(개선 전/후) 비교")
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None,
                     help="markdown 저장 경로 (기본: --after와 같은 폴더에 compare_<before>_vs_<after>.md)")
    args = ap.parse_args()

    rows = compare(args.before, args.after)

    header = f"{'metric':28s} {'before':>12s} {'after':>12s} {'delta':>10s}"
    print(header)
    print("-" * len(header))
    for name, b, a, d in rows:
        print(f"{name:28s} {b:>12s} {a:>12s} {d:>10s}")

    out_path = args.out or (args.after.parent / f"compare_{args.before.stem}_vs_{args.after.stem}.md")
    lines = ["| metric | before | after | delta |", "|---|---|---|---|"]
    for name, b, a, d in rows:
        lines.append(f"| {name} | {b} | {a} | {d} |")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n저장: {out_path}")


if __name__ == "__main__":
    main()
