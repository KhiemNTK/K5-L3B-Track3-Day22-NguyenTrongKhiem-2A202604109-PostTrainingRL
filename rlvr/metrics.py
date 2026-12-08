"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from math import ceil, comb, fsum
from random import Random
from statistics import fmean

from .objectives import _is_finite_number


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
    # TODO CP4: pass_at_k
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần 1 ≤ k ≤ n và 0 ≤ c ≤ n")
    if n - c < k:
        return 1.0
    total = comb(n, k)
    return (total - comb(n - c, k)) / total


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
    # TODO CP4: paired_bootstrap
    if (not all(isinstance(values, dict) for values in (a, b, families))
            or not a or a.keys() != b.keys() or a.keys() != families.keys()
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Cần ba dict cùng tập ID và tham số bootstrap hợp lệ")
    for task_id, family in families.items():
        if (not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family
                or not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id])):
            raise ValueError("ID, family và giá trị từng cặp phải hợp lệ")

    strata = defaultdict(list)
    for task_id in sorted(families):
        strata[families[task_id]].append(a[task_id] - b[task_id])
    groups = [(strata[family], len(strata[family])) for family in sorted(strata)]
    rng = Random(seed)
    estimates = sorted(
        fsum(group[rng.randrange(size)] for group, size in groups for _ in range(size)) / len(a)
        for _ in range(iters)
    )
    observed = fsum(delta for group, _ in groups for delta in group) / len(a)
    return observed, estimates[ceil(0.025 * iters) - 1], estimates[ceil(0.975 * iters) - 1]


def _checkpoint_summary(tasks, k_list):
    counts = []
    greedy = []
    all_rows = []
    for samples in tasks:
        ordinary = [row for row in samples if not row["greedy"]]
        selected = [row for row in samples if row["greedy"]]
        if len(selected) != 1 or not ordinary or any(k > len(ordinary) for k in k_list):
            raise ValueError("Mỗi ID cần đúng một greedy và đủ mẫu thường cho pass@k")
        counts.append((len(ordinary), sum(row["correct"] for row in ordinary)))
        greedy.append(selected[0]["correct"])
        all_rows.extend(samples)
    return {
        **{f"pass_at_{k}": fmean(pass_at_k(n, c, k) for n, c in counts) for k in k_list},
        "greedy_accuracy": fmean(greedy),
        "format_rate": fmean(row["formatted"] for row in all_rows),
        "truncation_rate": fmean(row["truncated"] for row in all_rows),
        "mean_length": fmean(row["length"] for row in all_rows),
    }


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
    # TODO CP4: summarize
    if (not isinstance(rows, list) or not isinstance(k_list, Sequence)
            or isinstance(k_list, (str, bytes, bytearray))
            or any(type(k) is not int or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("rows hoặc k_list không hợp lệ")

    checkpoints = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng mẫu phải là dict")
        if (not all(isinstance(row.get(key), str) and row[key] for key in ("checkpoint", "family", "id"))
                or not all(type(row.get(key)) is bool for key in ("greedy", "formatted", "truncated"))
                or not all(type(row.get(key)) is int and row[key] >= 0 for key in ("sample_idx", "length", "correct"))
                or row["correct"] > 1):
            raise ValueError("Dòng mẫu sai schema")
        samples = checkpoints[row["checkpoint"]][row["id"]]
        if row["sample_idx"] in samples:
            raise ValueError("Trùng sample_idx trong cùng checkpoint và ID")
        samples[row["sample_idx"]] = row

    result = {}
    for checkpoint, tasks in sorted(checkpoints.items()):
        by_family = defaultdict(list)
        for samples in tasks.values():
            families = {row["family"] for row in samples.values()}
            if len(families) != 1:
                raise ValueError("Các mẫu của cùng một ID phải thuộc cùng họ")
            by_family[families.pop()].append(samples.values())
        result[checkpoint] = _checkpoint_summary((samples.values() for samples in tasks.values()), k_list)
        result[checkpoint]["by_family"] = {
            family: _checkpoint_summary(family_tasks, k_list)
            for family, family_tasks in sorted(by_family.items())
        }
    return result
