"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        for key in ("label", "truncated", "text", "answer"):
            if key not in row:
                raise ValueError(f"Missing required key: {key}")
        if not isinstance(row["label"], bool) or not isinstance(row["truncated"], bool):
            raise ValueError("label and truncated must be bool")
        if not isinstance(row["text"], str) or not isinstance(row["answer"], str):
            raise ValueError("text and answer must be str")
        if not row["label"]:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    total = len(negatives)
    return {"weak": float(weak_fp / total), "strict": float(strict_fp / total)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")

    required = ("checkpoint", "family", "id", "text", "answer", "sample_idx", "greedy", "truncated")
    per_id_deltas: dict[str, list[float]] = {}
    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        for key in required:
            if key not in row:
                raise ValueError(f"Missing required key: {key}")
        if not (_is_nonempty_str(row["checkpoint"]) and _is_nonempty_str(row["family"]) and _is_nonempty_str(row["id"])):
            raise ValueError("checkpoint, family, id must be non-empty strings")
        if not isinstance(row["text"], str) or not isinstance(row["answer"], str):
            raise ValueError("text and answer must be str")
        if not _is_int(row["sample_idx"]) or row["sample_idx"] < 0:
            raise ValueError("sample_idx must be a non-negative int (not bool)")
        if not isinstance(row["greedy"], bool) or not isinstance(row["truncated"], bool):
            raise ValueError("greedy and truncated must be bool")

        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue

        item_id = row["id"]
        fam = row["family"]
        if item_id in id_family and id_family[item_id] != fam:
            raise ValueError(f"Inconsistent family for id {item_id}")
        id_family[item_id] = fam

        pair = (item_id, row["sample_idx"])
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (id, sample_idx): {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(row["text"], row["answer"]) - verify_final_line(
            row["text"], row["answer"], row["truncated"]
        )
        per_id_deltas.setdefault(item_id, []).append(delta)

    if not per_id_deltas:
        return {}

    by_family: dict[str, list[float]] = {}
    for item_id, deltas in per_id_deltas.items():
        fam = id_family[item_id]
        by_family.setdefault(fam, []).append(sum(deltas) / len(deltas))

    return {fam: float(sum(vals) / len(vals)) for fam, vals in sorted(by_family.items())}
