"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints (not bool)")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families must be dicts")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, families must be non-empty dicts with identical keys")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int (not bool)")
    if not _is_int(seed):
        raise ValueError("seed must be an int (not bool)")

    fam_buckets: dict[str, list[tuple[str, float]]] = {}
    all_deltas: list[float] = []
    for item_id in sorted(a.keys()):
        if not _is_nonempty_str(item_id):
            raise ValueError("IDs must be non-empty strings")
        va, vb, fam = a[item_id], b[item_id], families[item_id]
        if not (_is_finite_number(va) and _is_finite_number(vb)):
            raise ValueError("a and b values must be finite numbers (not bool)")
        if not _is_nonempty_str(fam):
            raise ValueError("family names must be non-empty strings")
        delta = float(va) - float(vb)
        all_deltas.append(delta)
        fam_buckets.setdefault(fam, []).append((item_id, delta))

    ordered_groups = [
        [delta for _id, delta in sorted(fam_buckets[fam], key=lambda pair: pair[0])]
        for fam in sorted(fam_buckets.keys())
    ]

    total_n = len(all_deltas)
    point_est = float(sum(all_deltas) / total_n)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in ordered_groups:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = max(0, math.ceil(0.975 * iters) - 1)
    return point_est, float(boot_means[lo_idx]), float(boot_means[hi_idx])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(k_list, (tuple, list)):
        raise ValueError("k_list must be a sequence of unique positive ints")
    ks: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_int(k) or k < 1 or k in seen_k:
            raise ValueError("k_list must contain unique positive ints (not bool)")
        seen_k.add(k)
        ks.append(k)

    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")
    if not rows:
        return {}

    required = ("checkpoint", "family", "id", "sample_idx", "greedy", "formatted", "truncated", "correct", "length")
    by_ckpt: dict[str, list[dict]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        for key in required:
            if key not in row:
                raise ValueError(f"Missing required key: {key}")
        ckpt, fam, item_id = row["checkpoint"], row["family"], row["id"]
        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(item_id)):
            raise ValueError("checkpoint, family, id must be non-empty strings")
        if not _is_int(row["sample_idx"]) or row["sample_idx"] < 0:
            raise ValueError("sample_idx must be a non-negative int (not bool)")
        if not (isinstance(row["greedy"], bool) and isinstance(row["formatted"], bool) and isinstance(row["truncated"], bool)):
            raise ValueError("greedy, formatted, truncated must be bool")
        if not _is_int(row["correct"]) or row["correct"] not in (0, 1):
            raise ValueError("correct must be int 0 or 1 (not bool)")
        if not _is_int(row["length"]) or row["length"] < 0:
            raise ValueError("length must be a non-negative int (not bool)")
        by_ckpt.setdefault(ckpt, []).append(row)

    def _compute_stats(subset_rows: list[dict], per_id: dict[str, dict]) -> dict:
        stats: dict[str, float] = {}
        num_ids = len(per_id)
        for k in ks:
            stats[f"pass_at_{k}"] = float(
                sum(pass_at_k(len(info["sampled"]), sum(r["correct"] for r in info["sampled"]), k)
                    for info in per_id.values()) / num_ids
            )
        greedy_rows = [info["greedy"][0] for info in per_id.values()]
        stats["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
        total_rows = len(subset_rows)
        stats["format_rate"] = float(sum(1 for r in subset_rows if r["formatted"]) / total_rows)
        stats["truncation_rate"] = float(sum(1 for r in subset_rows if r["truncated"]) / total_rows)
        stats["mean_length"] = float(sum(r["length"] for r in subset_rows) / total_rows)
        return stats

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        per_id: dict[str, dict] = {}
        for row in ckpt_rows:
            item_id = row["id"]
            info = per_id.get(item_id)
            if info is None:
                info = {"family": row["family"], "seen_idx": set(), "sampled": [], "greedy": []}
                per_id[item_id] = info
            elif info["family"] != row["family"]:
                raise ValueError(f"Inconsistent family for ({ckpt}, {item_id})")
            if row["sample_idx"] in info["seen_idx"]:
                raise ValueError(f"Duplicate sample_idx for ({ckpt}, {item_id})")
            info["seen_idx"].add(row["sample_idx"])
            if row["greedy"]:
                info["greedy"].append(row)
            else:
                info["sampled"].append(row)

        for item_id, info in per_id.items():
            if len(info["greedy"]) != 1:
                raise ValueError(f"Expected exactly 1 greedy row for ({ckpt}, {item_id})")
            if len(info["sampled"]) < 1:
                raise ValueError(f"Expected at least 1 sampled row for ({ckpt}, {item_id})")
            for k in ks:
                if k > len(info["sampled"]):
                    raise ValueError(f"k={k} exceeds sampled count for ({ckpt}, {item_id})")

        ckpt_summary = _compute_stats(ckpt_rows, per_id)
        fam_rows: dict[str, list[dict]] = {}
        fam_per_id: dict[str, dict[str, dict]] = {}
        for row in ckpt_rows:
            fam_rows.setdefault(row["family"], []).append(row)
        for item_id, info in per_id.items():
            fam_per_id.setdefault(info["family"], {})[item_id] = info

        ckpt_summary["by_family"] = {
            fam: _compute_stats(fam_rows[fam], fam_per_id[fam])
            for fam in sorted(fam_per_id.keys())
        }
        result[ckpt] = ckpt_summary

    return result
