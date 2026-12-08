"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là số nguyên (không phải bool).")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError(f"Tham số ngoài miền: n={n}, c={c}, k={k}.")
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
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters phải là số nguyên dương.")
    if not _is_strict_int(seed):
        raise ValueError("seed phải là số nguyên.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("Ba dict phải không rỗng và có cùng tập ID.")

    grouped: dict[str, list[float]] = {}
    for task_id in sorted(a):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"ID không hợp lệ: {task_id!r}")
        va, vb, fam = a[task_id], b[task_id], families[task_id]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError(f"Giá trị số không hợp lệ tại ID {task_id}.")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError(f"Tên họ không hợp lệ tại ID {task_id}: {fam!r}")
        grouped.setdefault(fam, []).append(float(va) - float(vb))

    family_deltas = [grouped[fam] for fam in sorted(grouped)]
    total_ids = len(a)
    point = sum(delta for deltas in family_deltas for delta in deltas) / total_ids

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        means.append(acc / total_ids)

    means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = min(iters - 1, math.ceil(0.975 * iters) - 1)
    return float(point), float(means[lo_idx]), float(means[hi_idx])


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
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list phải là dãy số nguyên dương.")
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list phải là iterable.") from exc
    if any(not _is_strict_int(k) or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải gồm các số nguyên dương duy nhất.")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    # Structure: by_ckpt[checkpoint][task_id] = {"family": str, "seen_idx": set[int], "sampled": list, "greedy": list}
    by_ckpt: dict[str, dict[str, dict]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt.strip():
            raise ValueError("checkpoint phải là chuỗi khác rỗng.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là chuỗi khác rỗng.")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("id phải là chuỗi khác rỗng.")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError(f"sample_idx không hợp lệ: {sample_idx!r}")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError(f"correct phải là 0 hoặc 1: {correct!r}")
        if not _is_strict_int(length) or length < 0:
            raise ValueError(f"length phải là số nguyên không âm: {length!r}")

        ckpt_map = by_ckpt.setdefault(ckpt, {})
        pair = ckpt_map.get(task_id)
        if pair is None:
            pair = {"family": family, "seen_idx": set(), "sampled": [], "greedy": []}
            ckpt_map[task_id] = pair
        elif pair["family"] != family:
            raise ValueError(f"Cặp ({ckpt}, {task_id}) có nhiều hơn một họ bài.")

        if sample_idx in pair["seen_idx"]:
            raise ValueError(f"Trùng sample_idx={sample_idx} trong cặp ({ckpt}, {task_id}).")
        pair["seen_idx"].add(sample_idx)

        entry = (correct, formatted, truncated, length)
        if greedy:
            pair["greedy"].append(entry)
        else:
            pair["sampled"].append(entry)

    for ckpt, ckpt_map in by_ckpt.items():
        for task_id, pair in ckpt_map.items():
            if len(pair["greedy"]) != 1:
                raise ValueError(f"Cặp ({ckpt}, {task_id}) phải có đúng 1 mẫu greedy.")
            n_sampled = len(pair["sampled"])
            if n_sampled < 1:
                raise ValueError(f"Cặp ({ckpt}, {task_id}) phải có ít nhất 1 mẫu thường.")
            for k in ks:
                if k > n_sampled:
                    raise ValueError(f"k={k} vượt quá số mẫu thường ({n_sampled}) của ({ckpt}, {task_id}).")

    def compute_block(pairs: list[dict]) -> dict:
        n_tasks = len(pairs)
        block: dict[str, float] = {}
        for k in ks:
            block[f"pass_at_{k}"] = float(
                sum(
                    pass_at_k(len(p["sampled"]), sum(e[0] for e in p["sampled"]), k)
                    for p in pairs
                ) / n_tasks
            )
        block["greedy_accuracy"] = float(sum(p["greedy"][0][0] for p in pairs) / n_tasks)

        all_entries = [e for p in pairs for e in (*p["sampled"], *p["greedy"])]
        total_rows = len(all_entries)
        block["format_rate"] = float(sum(1 for e in all_entries if e[1]) / total_rows)
        block["truncation_rate"] = float(sum(1 for e in all_entries if e[2]) / total_rows)
        block["mean_length"] = float(sum(e[3] for e in all_entries) / total_rows)
        return block

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_pairs = list(by_ckpt[ckpt].values())
        summary = compute_block(ckpt_pairs)
        by_fam: dict[str, list[dict]] = {}
        for pair in ckpt_pairs:
            by_fam.setdefault(pair["family"], []).append(pair)
        summary["by_family"] = {fam: compute_block(by_fam[fam]) for fam in sorted(by_fam)}
        result[ckpt] = summary
    return result
