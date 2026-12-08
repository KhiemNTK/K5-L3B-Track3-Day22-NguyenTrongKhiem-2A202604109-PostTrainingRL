"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import fmean

from .verifiers import verify_final_line, weak_verifier


def _verifier_scores(row):
    if (not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)
            or type(row.get("truncated")) is not bool):
        raise ValueError("Cần text, answer kiểu str và truncated kiểu bool")
    return (weak_verifier(row["text"], row["answer"]),
            verify_final_line(row["text"], row["answer"], row["truncated"]))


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
    # TODO CP5: false_positive_rates
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách")
    weak_total = strict_total = count = 0
    for row in rows:
        if not isinstance(row, dict) or type(row.get("label")) is not bool:
            raise ValueError("Mỗi dòng cần label kiểu bool")
        weak, strict = _verifier_scores(row)
        if not row["label"]:
            weak_total += weak
            strict_total += strict
            count += 1
    return {"weak": weak_total / count if count else 0.0,
            "strict": strict_total / count if count else 0.0}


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
    # TODO CP5: inflation_by_family
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách")
    families = {}
    samples_by_id = defaultdict(dict)
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str)
                or not row["checkpoint"] or type(row.get("greedy")) is not bool):
            raise ValueError("Cần checkpoint không rỗng và greedy kiểu bool")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        task_id, family, index = row.get("id"), row.get("family"), row.get("sample_idx")
        if (not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family
                or type(index) is not int or index < 0):
            raise ValueError("ID, family hoặc sample_idx không hợp lệ")
        samples = samples_by_id[task_id]
        if families.setdefault(task_id, family) != family or index in samples:
            raise ValueError("ID lẫn họ bài hoặc mẫu bị trùng")
        weak, strict = _verifier_scores(row)
        samples[index] = weak - strict

    deltas = defaultdict(list)
    for task_id, samples in samples_by_id.items():
        deltas[families[task_id]].append(fmean(samples.values()))
    return {family: fmean(deltas[family]) for family in sorted(deltas)}
