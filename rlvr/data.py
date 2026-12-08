"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")

    position = 0

    def skip_space():
        nonlocal position
        while position < len(expr) and expr[position].isspace():
            position += 1

    def combine(op, left, right):
        if op in {"+", "*"} and right < left:
            left, right = right, left
        return f"({left}{op}{right})"

    def parse_atom():
        nonlocal position
        skip_space()
        if position >= len(expr):
            raise ValueError("Biểu thức thiếu toán hạng")
        if expr[position] == "(":
            position += 1
            value = parse_sum()
            skip_space()
            if position >= len(expr) or expr[position] != ")":
                raise ValueError("Thiếu ngoặc đóng")
            position += 1
            return value

        negative = expr[position] == "-"
        if negative:
            position += 1
            if position >= len(expr) or not ("0" <= expr[position] <= "9"):
                raise ValueError("Dấu âm phải đứng liền trước literal số nguyên")
        start = position
        while position < len(expr) and "0" <= expr[position] <= "9":
            position += 1
        if start == position:
            raise ValueError("Literal phải là số nguyên thập phân ASCII")
        digits = expr[start:position].lstrip("0") or "0"
        return f"-{digits}" if negative and digits != "0" else digits

    def parse_product():
        nonlocal position
        node = parse_atom()
        while True:
            skip_space()
            if position >= len(expr) or expr[position] != "*":
                return node
            position += 1
            node = combine("*", node, parse_atom())

    def parse_sum():
        nonlocal position
        node = parse_product()
        while True:
            skip_space()
            if position >= len(expr) or expr[position] not in "+-":
                return node
            op = expr[position]
            position += 1
            node = combine(op, node, parse_product())

    try:
        root = parse_sum()
    except RecursionError as error:
        raise ValueError("Biểu thức lồng quá sâu") from error
    skip_space()
    if position != len(expr):
        raise ValueError("Biểu thức có ký tự hoặc toán tử ngoài miền")
    return root


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("rows phải là list và heldout_families phải là tuple")
    if any(not isinstance(family, str) or not family for family in heldout_families):
        raise ValueError("heldout_families phải chứa tên họ bài không rỗng")

    split_rank = {"heldout": 0, "dev": 1, "train_pool": 2}
    heldout = set(heldout_families)
    ordered = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng dữ liệu phải là dict")
        task_id, family = row.get("id"), row.get("family")
        expr, prompt, split = row.get("expr"), row.get("prompt"), row.get("split")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str không rỗng")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str không rỗng")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str")
        if (not isinstance(prompt, list) or not prompt
                or any(not isinstance(message, dict) for message in prompt)):
            raise ValueError("prompt phải là danh sách message dạng dict không rỗng")
        if not isinstance(split, str) or split not in split_rank:
            raise ValueError("split không hợp lệ")
        if family not in heldout and split == "heldout":
            raise ValueError("Chỉ họ trong heldout_families mới được gán split heldout")

        effective_split = "heldout" if family in heldout else split
        try:
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
            digest = prompt_hash(prompt)
            fingerprint = expr_fingerprint(expr)
        except (TypeError, ValueError, UnicodeError, RecursionError) as error:
            raise ValueError("Dòng dữ liệu không thể chuẩn hóa") from error
        ordered.append((task_id, split_rank[effective_split], canonical_row, row,
                        effective_split, digest, fingerprint))

    ordered.sort(key=lambda item: item[:3])
    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, row, split, digest, fingerprint in ordered:
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        result[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if (isinstance(p, bool) or not isinstance(p, (int, float))
            or isinstance(G, bool) or not isinstance(G, int) or G < 1):
        raise ValueError("p hoặc G ngoài miền")
    try:
        if p < 0 or p > 1 or not math.isfinite(p):
            raise ValueError("p phải hữu hạn trong [0, 1]")
    except (TypeError, OverflowError) as error:
        raise ValueError("p phải hữu hạn trong [0, 1]") from error
    return float(p ** G + (1 - p) ** G)


def _passrates_by_id(passrates):
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict")
        task_id, family, correct = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str không rỗng")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str không rỗng")
        if isinstance(correct, bool) or not isinstance(correct, int) or not 0 <= correct <= 8:
            raise ValueError("c phải là int trong [0, 8]")
        samples = row.get("n", 8)
        if isinstance(samples, bool) or not isinstance(samples, int) or samples != 8:
            raise ValueError("n nếu có phải bằng 8")
        if task_id in by_id:
            raise ValueError(f"id passrate bị lặp: {task_id}")
        by_id[task_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if (isinstance(n, bool) or not isinstance(n, int) or n < 0
            or isinstance(lo, bool) or not isinstance(lo, int)
            or isinstance(hi, bool) or not isinstance(hi, int)
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Tham số chọn ID ngoài miền")

    rows_by_id = _passrates_by_id(passrates)
    eligible = [row for row in rows_by_id.values() if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError("Không đủ ID thỏa điều kiện chọn")
    if n == 0:
        return []

    key = lambda row: (abs(row["c"] - 4), row["id"])
    if not per_family:
        return [row["id"] for row in sorted(eligible, key=key)[:n]]

    groups = {}
    for row in eligible:
        groups.setdefault(row["family"], []).append(row)
    for group in groups.values():
        group.sort(key=key)
    families = sorted(groups)
    offsets = {family: 0 for family in families}
    selected = []
    while len(selected) < n:
        for family in families:
            offset = offsets[family]
            if offset < len(groups[family]):
                selected.append(groups[family][offset]["id"])
                offsets[family] = offset + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int ít nhất 1")
    rows_by_id = _passrates_by_id(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list")
    if any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise ValueError("Mỗi ID phải là str không rỗng")
    if len(set(ids)) != len(ids):
        raise ValueError("Danh sách ID có phần tử lặp")
    if not ids:
        return 0.0

    probabilities = []
    for task_id in ids:
        if task_id not in rows_by_id:
            raise ValueError(f"Không tìm thấy ID passrate: {task_id}")
        probabilities.append(zero_std_prob(rows_by_id[task_id]["c"] / 8, G))
    return math.fsum(probabilities) / len(probabilities)
