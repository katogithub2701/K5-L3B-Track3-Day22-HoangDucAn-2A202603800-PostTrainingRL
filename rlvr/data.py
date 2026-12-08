"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_passrates(passrates: list[dict]) -> dict[str, tuple[str, int]]:
    if isinstance(passrates, (str, bytes, dict)):
        raise ValueError("passrates phải là danh sách dict.")
    try:
        iterator = iter(passrates)
    except TypeError as exc:
        raise ValueError("passrates phải là iterable.") from exc

    by_id: dict[str, tuple[str, int]] = {}
    for row in iterator:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong passrates phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Trường id phải là chuỗi khác rỗng.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Trường family phải là chuỗi khác rỗng.")
        if task_id in by_id:
            raise ValueError(f"Trùng ID trong passrates: {task_id}")
        if "c" not in row:
            raise ValueError(f"Thiếu trường c cho ID: {task_id}")
        c = row["c"]
        if not _is_strict_int(c) or not (0 <= c <= 8):
            raise ValueError(f"Giá trị c không hợp lệ cho ID {task_id}: {c!r}")
        if "n" in row:
            row_n = row["n"]
            if not _is_strict_int(row_n) or row_n != 8:
                raise ValueError(f"Trường n phải bằng 8 cho ID {task_id}: {row_n!r}")
        by_id[task_id] = (family, c)
    return by_id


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
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")

    length = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < length and expr[pos].isspace():
            pos += 1

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            skip_ws()
            if pos < length and expr[pos] in "+-":
                op = expr[pos]
                pos += 1
                right = parse_term()
                if op == "+":
                    a, b = (left, right) if left <= right else (right, left)
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < length and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                a, b = (left, right) if left <= right else (right, left)
                left = f"({a}*{b})"
            else:
                break
        return left

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= length:
            raise ValueError("Biểu thức kết thúc sớm.")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            node = parse_expr()
            skip_ws()
            if pos >= length or expr[pos] != ")":
                raise ValueError("Thiếu ngoặc đóng ')'.")
            pos += 1
            return node

        start = pos
        if ch == "-":
            pos += 1
            if pos >= length or not ("0" <= expr[pos] <= "9"):
                raise ValueError("Dấu âm phải đứng liền trước chữ số thập phân ASCII.")
        digit_start = pos
        while pos < length and "0" <= expr[pos] <= "9":
            pos += 1
        if pos == digit_start:
            raise ValueError(f"Ký tự không hợp lệ tại vị trí {start}: {expr[start]!r}")
        return str(int(expr[start:pos]))

    result = parse_expr()
    skip_ws()
    if pos != length:
        raise ValueError(f"Ký tự dư thừa tại vị trí {pos}: {expr[pos]!r}")
    return result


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
    if isinstance(heldout_families, (str, bytes, dict)):
        raise ValueError("heldout_families phải là tập hợp tên họ bài.")
    try:
        heldout_list = list(heldout_families)
    except TypeError as exc:
        raise ValueError("heldout_families phải là iterable.") from exc
    for fam in heldout_list:
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Tên họ trong heldout_families phải là chuỗi khác rỗng.")
    heldout_set = set(heldout_list)

    if isinstance(rows, (str, bytes, dict)):
        raise ValueError("rows phải là danh sách dict.")
    try:
        row_list = list(rows)
    except TypeError as exc:
        raise ValueError("rows phải là iterable.") from exc

    prepared: list[tuple[str, int, str, str, str, str, dict]] = []
    for row in row_list:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        raw_split = row.get("split")

        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Trường id phải là chuỗi khác rỗng.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Trường family phải là chuỗi khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("Trường expr phải là chuỗi.")
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("Trường prompt phải là danh sách message hợp lệ.")
        if raw_split not in _VALID_SPLITS:
            raise ValueError(f"Split không hợp lệ: {raw_split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if raw_split not in ("train_pool", "dev"):
                raise ValueError(
                    f"Họ ngoài heldout_families không thể có split {raw_split!r}."
                )
            target_split = raw_split

        fp = expr_fingerprint(expr)
        try:
            p_hash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except TypeError as exc:
            raise ValueError("Dòng dữ liệu không thể tuần tự hóa JSON.") from exc

        prepared.append(
            (task_id, _SPLIT_PRIORITY[target_split], canonical_json, target_split, p_hash, fp, row)
        )

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for task_id, _, _, target_split, p_hash, fp, row in prepared:
        if task_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p phải là số thực hữu hạn trong [0, 1].")
    p_val = float(p)
    if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
        raise ValueError("p phải là số thực hữu hạn trong [0, 1].")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là số nguyên lớn hơn hoặc bằng 1.")
    if G == 1 or p_val == 0.0 or p_val == 1.0:
        return 1.0
    return float((p_val ** G) + ((1.0 - p_val) ** G))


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
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n phải là số nguyên không âm.")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là số nguyên thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    by_id = _validate_passrates(passrates)

    eligible = [
        (abs(c - 4), task_id, family)
        for task_id, (family, c) in by_id.items()
        if lo <= c <= hi
    ]
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, nhỏ hơn n={n}.")
    if n == 0:
        return []

    eligible.sort(key=lambda item: (item[0], item[1]))

    if not per_family:
        return [item[1] for item in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for _, task_id, family in eligible:
        by_family.setdefault(family, deque()).append(task_id)

    family_names = sorted(by_family)
    selected: list[str] = []
    while len(selected) < n:
        for family in family_names:
            queue = by_family[family]
            if queue:
                selected.append(queue.popleft())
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
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là số nguyên lớn hơn hoặc bằng 1.")

    by_id = _validate_passrates(passrates)

    if isinstance(ids, (str, bytes, dict)):
        raise ValueError("ids phải là danh sách ID.")
    try:
        id_list = list(ids)
    except TypeError as exc:
        raise ValueError("ids phải là iterable.") from exc

    seen: set[str] = set()
    for task_id in id_list:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"ID không hợp lệ: {task_id!r}")
        if task_id in seen:
            raise ValueError(f"ID bị lặp trong ids: {task_id}")
        if task_id not in by_id:
            raise ValueError(f"Không tìm thấy ID trong passrates: {task_id}")
        seen.add(task_id)

    if not id_list:
        return 0.0

    total = sum(zero_std_prob(by_id[task_id][1] / 8.0, G) for task_id in id_list)
    return total / len(id_list)
