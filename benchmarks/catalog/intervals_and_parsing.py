"""Problems 01-10: Intervals, Scheduling, and String Parsing edge cases."""

PROBLEMS = [
    {
        "problem_id": "prob_01",
        "title": "Merge Half-Open Intervals with Degenerate Spans",
        "category": "intervals",
        "difficulty": "hard",
        "function_name": "merge_half_open_intervals",
        "prompt": (
            "Implement `merge_half_open_intervals(intervals: list[list[int]]) -> list[list[int]]`.\n"
            "Each interval `[start, end)` is half-open. Ignore degenerate/empty intervals where `start >= end`.\n"
            "Merge overlapping OR directly touching intervals (e.g. `[1, 3)` and `[3, 5)` merge into `[1, 5)`),\n"
            "and return the sorted list of merged `[start, end]` pairs."
        ),
        "starter_code": "def merge_half_open_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert merge_half_open_intervals([]) == []\n"
            "    assert merge_half_open_intervals([[5, 5], [7, 4]]) == []\n"
            "    assert merge_half_open_intervals([[1, 3], [3, 5], [6, 8]]) == [[1, 5], [6, 8]]\n"
            "    assert merge_half_open_intervals([[10, 12], [2, 2], [-5, 0], [0, 3]]) == [[-5, 3], [10, 12]]\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert merge_half_open_intervals([[1, 10], [2, 3], [4, 8]]) == [[1, 10]]\n"
            "    assert merge_half_open_intervals([[5, 7], [1, 4], [4, 5]]) == [[1, 7]]\n"
            "    assert merge_half_open_intervals([[-10, -10], [-10, -5], [-5, -1], [-1, 0]]) == [[-10, 0]]\n"
            "    assert merge_half_open_intervals([[100, 99], [0, 1], [2, 2]]) == [[0, 1]]\n"
        ),
        "known_test_inputs": ["[[10, 12], [2, 2], [-5, 0], [0, 3]]", "[[5, 5], [7, 4]]"],
        "reference_solution": (
            "def merge_half_open_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    valid = sorted((s, e) for s, e in intervals if s < e)\n"
            "    merged: list[list[int]] = []\n"
            "    for s, e in valid:\n"
            "        if not merged or s > merged[-1][1]:\n"
            "            merged.append([s, e])\n"
            "        elif e > merged[-1][1]:\n"
            "            merged[-1][1] = e\n"
            "    return merged\n"
        ),
    },
    {
        "problem_id": "prob_02",
        "title": "Minimum Meeting Rooms with Cooldown",
        "category": "intervals",
        "difficulty": "hard",
        "function_name": "min_meeting_rooms_with_cooldown",
        "prompt": (
            "Implement `min_meeting_rooms_with_cooldown(meetings: list[tuple[int, int]], cooldown: int) -> int`.\n"
            "Each meeting `(start, end)` with `start < end` occupies one room during `[start, end)`.\n"
            "After a meeting ends at `end`, that room cannot host another meeting until `end + cooldown`.\n"
            "Ignore meetings where `start >= end`. Return the minimum number of rooms required."
        ),
        "starter_code": "def min_meeting_rooms_with_cooldown(meetings: list[tuple[int, int]], cooldown: int) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert min_meeting_rooms_with_cooldown([], 5) == 0\n"
            "    assert min_meeting_rooms_with_cooldown([(2, 2), (4, 1)], 2) == 0\n"
            "    assert min_meeting_rooms_with_cooldown([(0, 5), (5, 10)], 0) == 1\n"
            "    assert min_meeting_rooms_with_cooldown([(0, 5), (5, 10), (7, 12)], 2) == 2\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert min_meeting_rooms_with_cooldown([(0, 4), (5, 9), (10, 14)], 1) == 1\n"
            "    assert min_meeting_rooms_with_cooldown([(0, 5), (4, 8), (5, 9)], 1) == 3\n"
            "    assert min_meeting_rooms_with_cooldown([(10, 20), (1, 5), (6, 9)], 2) == 2\n"
            "    assert min_meeting_rooms_with_cooldown([(-5, 0), (0, 3), (3, 6)], 3) == 2\n"
        ),
        "known_test_inputs": ["[(0, 5), (5, 10), (7, 12)]", "[(2, 2), (4, 1)]"],
        "reference_solution": (
            "import heapq\n\n"
            "def min_meeting_rooms_with_cooldown(meetings: list[tuple[int, int]], cooldown: int) -> int:\n"
            "    valid = sorted((s, e) for s, e in meetings if s < e)\n"
            "    if not valid:\n"
            "        return 0\n"
            "    heap: list[int] = []\n"
            "    for s, e in valid:\n"
            "        if heap and heap[0] <= s:\n"
            "            heapq.heapreplace(heap, e + cooldown)\n"
            "        else:\n"
            "            heapq.heappush(heap, e + cooldown)\n"
            "    return len(heap)\n"
        ),
    },
    {
        "problem_id": "prob_03",
        "title": "Maximum Weight Non-Overlapping Intervals",
        "category": "intervals",
        "difficulty": "hard",
        "function_name": "max_non_overlapping_weight",
        "prompt": (
            "Implement `max_non_overlapping_weight(jobs: list[tuple[int, int, int]]) -> int`.\n"
            "Each job is `(start, end, weight)` on half-open `[start, end)`.\n"
            "Jobs with `start >= end` or `weight <= 0` are unusable. Touching jobs `[a, b)` and `[b, c)` do NOT overlap.\n"
            "Return the maximum total weight of mutually non-overlapping jobs."
        ),
        "starter_code": "def max_non_overlapping_weight(jobs: list[tuple[int, int, int]]) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert max_non_overlapping_weight([]) == 0\n"
            "    assert max_non_overlapping_weight([(1, 1, 50), (2, 5, -3)]) == 0\n"
            "    assert max_non_overlapping_weight([(1, 3, 20), (3, 6, 30), (2, 5, 45)]) == 50\n"
            "    assert max_non_overlapping_weight([(0, 10, 100), (1, 3, 40), (4, 8, 70)]) == 110\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert max_non_overlapping_weight([(-10, -5, 12), (-5, 0, 8), (-10, 0, 19)]) == 20\n"
            "    assert max_non_overlapping_weight([(1, 4, 5), (2, 6, 6), (5, 7, 5), (6, 8, 4)]) == 10\n"
            "    assert max_non_overlapping_weight([(1, 5, 10), (1, 5, 25), (1, 5, 15)]) == 25\n"
            "    assert max_non_overlapping_weight([(1, 2, 1), (2, 3, 2), (3, 4, 3), (1, 4, 5)]) == 6\n"
        ),
        "known_test_inputs": ["[(0, 10, 100), (1, 3, 40), (4, 8, 70)]", "[(1, 1, 50), (2, 5, -3)]"],
        "reference_solution": (
            "import bisect\n\n"
            "def max_non_overlapping_weight(jobs: list[tuple[int, int, int]]) -> int:\n"
            "    valid = sorted(((e, s, w) for s, e, w in jobs if s < e and w > 0))\n"
            "    if not valid:\n"
            "        return 0\n"
            "    ends = [e for e, _, _ in valid]\n"
            "    dp = [0] * (len(valid) + 1)\n"
            "    for i, (e, s, w) in enumerate(valid, start=1):\n"
            "        prev = bisect.bisect_right(ends, s, 0, i - 1)\n"
            "        dp[i] = max(dp[i - 1], dp[prev] + w)\n"
            "    return dp[-1]\n"
        ),
    },
    {
        "problem_id": "prob_04",
        "title": "Find Uncovered Gaps in Target Window",
        "category": "intervals",
        "difficulty": "medium",
        "function_name": "find_uncovered_gaps",
        "prompt": (
            "Implement `find_uncovered_gaps(covered: list[tuple[int, int]], window: tuple[int, int]) -> list[tuple[int, int]]`.\n"
            "Given covered half-open intervals `[s, e)` (ignoring `s >= e`) and target half-open `window = (w_start, w_end)`,\n"
            "return sorted uncovered sub-intervals inside `[w_start, w_end)`. If `w_start >= w_end`, return `[]`."
        ),
        "starter_code": "def find_uncovered_gaps(covered: list[tuple[int, int]], window: tuple[int, int]) -> list[tuple[int, int]]:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert find_uncovered_gaps([], (5, 5)) == []\n"
            "    assert find_uncovered_gaps([], (0, 10)) == [(0, 10)]\n"
            "    assert find_uncovered_gaps([(-5, 2), (4, 6), (8, 15)], (0, 10)) == [(2, 4), (6, 8)]\n"
            "    assert find_uncovered_gaps([(3, 3), (12, 20)], (0, 10)) == [(0, 10)]\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert find_uncovered_gaps([(0, 3), (3, 7), (7, 10)], (0, 10)) == []\n"
            "    assert find_uncovered_gaps([(-10, 100)], (-5, 5)) == []\n"
            "    assert find_uncovered_gaps([(2, 5), (1, 3)], (0, 6)) == [(0, 1), (5, 6)]\n"
            "    assert find_uncovered_gaps([(9, 4)], (-3, 3)) == [(-3, 3)]\n"
        ),
        "known_test_inputs": ["[(-5, 2), (4, 6), (8, 15)]", "[(3, 3), (12, 20)]"],
        "reference_solution": (
            "def find_uncovered_gaps(covered: list[tuple[int, int]], window: tuple[int, int]) -> list[tuple[int, int]]:\n"
            "    ws, we = window\n"
            "    if ws >= we:\n"
            "        return []\n"
            "    clipped = sorted((max(ws, s), min(we, e)) for s, e in covered if s < e and e > ws and s < we)\n"
            "    gaps: list[tuple[int, int]] = []\n"
            "    cursor = ws\n"
            "    for s, e in clipped:\n"
            "        if s > cursor:\n"
            "            gaps.append((cursor, s))\n"
            "        if e > cursor:\n"
            "            cursor = e\n"
            "    if cursor < we:\n"
            "        gaps.append((cursor, we))\n"
            "    return gaps\n"
        ),
    },
    {
        "problem_id": "prob_05",
        "title": "Single-Threaded CPU Task Scheduler Order",
        "category": "intervals",
        "difficulty": "hard",
        "function_name": "cpu_task_scheduler_order",
        "prompt": (
            "Implement `cpu_task_scheduler_order(tasks: list[tuple[int, int]]) -> list[int]`.\n"
            "Each task `i` (0-indexed) is `(enqueue_time, processing_time)`.\n"
            "At any time `t`, the single-threaded CPU picks the available task (`enqueue_time <= t`) with the smallest\n"
            "`processing_time`, breaking ties by smaller index `i`. If idle, advance `t` to the next task's `enqueue_time`.\n"
            "Return the order of task indices executed."
        ),
        "starter_code": "def cpu_task_scheduler_order(tasks: list[tuple[int, int]]) -> list[int]:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert cpu_task_scheduler_order([]) == []\n"
            "    assert cpu_task_scheduler_order([(1, 2), (2, 4), (3, 2), (4, 1)]) == [0, 2, 3, 1]\n"
            "    assert cpu_task_scheduler_order([(7, 10), (7, 12), (7, 5), (7, 4), (7, 2)]) == [4, 3, 2, 0, 1]\n"
            "    assert cpu_task_scheduler_order([(100, 3), (5, 2), (6, 2)]) == [1, 2, 0]\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert cpu_task_scheduler_order([(5, 2), (5, 2), (1, 1)]) == [2, 0, 1]\n"
            "    assert cpu_task_scheduler_order([(0, 10), (1, 1), (2, 1)]) == [0, 1, 2]\n"
            "    assert cpu_task_scheduler_order([(10, 5), (10, 5), (12, 1)]) == [0, 2, 1]\n"
            "    assert cpu_task_scheduler_order([(19, 13), (16, 9), (21, 10), (32, 25), (37, 4)]) == [1, 2, 0, 4, 3]\n"
        ),
        "known_test_inputs": ["[(7, 10), (7, 12), (7, 5), (7, 4), (7, 2)]", "[(100, 3), (5, 2), (6, 2)]"],
        "reference_solution": (
            "import heapq\n\n"
            "def cpu_task_scheduler_order(tasks: list[tuple[int, int]]) -> list[int]:\n"
            "    indexed = sorted((enq, proc, idx) for idx, (enq, proc) in enumerate(tasks))\n"
            "    order: list[int] = []\n"
            "    heap: list[tuple[int, int]] = []\n"
            "    n = len(indexed)\n"
            "    pos = 0\n"
            "    time = 0\n"
            "    while pos < n or heap:\n"
            "        if not heap and time < indexed[pos][0]:\n"
            "            time = indexed[pos][0]\n"
            "        while pos < n and indexed[pos][0] <= time:\n"
            "            _, proc, idx = indexed[pos]\n"
            "            heapq.heappush(heap, (proc, idx))\n"
            "            pos += 1\n"
            "        proc, idx = heapq.heappop(heap)\n"
            "        time += proc\n"
            "        order.append(idx)\n"
            "    return order\n"
        ),
    },
    {
        "problem_id": "prob_06",
        "title": "SemVer 2.0.0 Comparator with Pre-Release & Build Metadata",
        "category": "parsing",
        "difficulty": "hard",
        "function_name": "compare_semver",
        "prompt": (
            "Implement `compare_semver(v1: str, v2: str) -> int` returning `-1`, `0`, or `1` per SemVer 2.0.0:\n"
            "- Ignore `+build` metadata when comparing precedence.\n"
            "- Compare `MAJOR.MINOR.PATCH` numerically.\n"
            "- A normal version has higher precedence than a pre-release (`1.0.0-alpha < 1.0.0`).\n"
            "- Pre-release dot-separated identifiers compare numerically if purely ASCII digits, otherwise ASCII lexicographically;\n"
            "  numeric identifiers always have lower precedence than non-numeric ones, and a shorter list is smaller if prefix matches."
        ),
        "starter_code": "def compare_semver(v1: str, v2: str) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert compare_semver('1.0.0+build1', '1.0.0+build2') == 0\n"
            "    assert compare_semver('1.0.0-alpha', '1.0.0') == -1\n"
            "    assert compare_semver('1.0.0-alpha.1', '1.0.0-alpha.beta') == -1\n"
            "    assert compare_semver('1.0.0-10', '1.0.0-2') == 1\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert compare_semver('1.0.0-alpha', '1.0.0-alpha.1') == -1\n"
            "    assert compare_semver('1.0.0-beta.2', '1.0.0-beta.11') == -1\n"
            "    assert compare_semver('2.1.0-rc.1+exp.sha', '2.1.0-rc.1') == 0\n"
            "    assert compare_semver('1.10.0', '1.2.9') == 1\n"
            "    assert compare_semver('1.0.0-01a', '1.0.0-2') == 1\n"
        ),
        "known_test_inputs": ["'1.0.0+build1'", "'1.0.0-alpha.beta'"],
        "reference_solution": (
            "def _parse_semver(v: str) -> tuple[tuple[int, int, int], list[tuple[int, int | str]]]:\n"
            "    core_and_pre = v.split('+', 1)[0]\n"
            "    if '-' in core_and_pre:\n"
            "        core_str, pre_str = core_and_pre.split('-', 1)\n"
            "        pre_parts = pre_str.split('.')\n"
            "    else:\n"
            "        core_str = core_and_pre\n"
            "        pre_parts = []\n"
            "    nums = tuple(int(p) for p in core_str.split('.'))\n"
            "    pre_key: list[tuple[int, int | str]] = []\n"
            "    for p in pre_parts:\n"
            "        if p.isdigit():\n"
            "            pre_key.append((0, int(p)))\n"
            "        else:\n"
            "            pre_key.append((1, p))\n"
            "    return (nums[0], nums[1], nums[2]), pre_key\n\n"
            "def compare_semver(v1: str, v2: str) -> int:\n"
            "    c1, p1 = _parse_semver(v1)\n"
            "    c2, p2 = _parse_semver(v2)\n"
            "    if c1 != c2:\n"
            "        return -1 if c1 < c2 else 1\n"
            "    if not p1 and not p2:\n"
            "        return 0\n"
            "    if not p1:\n"
            "        return 1\n"
            "    if not p2:\n"
            "        return -1\n"
            "    if p1 != p2:\n"
            "        return -1 if p1 < p2 else 1\n"
            "    return 0\n"
        ),
    },
    {
        "problem_id": "prob_07",
        "title": "Arithmetic Expression Evaluator with Unary Signs",
        "category": "parsing",
        "difficulty": "hard",
        "function_name": "eval_expr_with_unary",
        "prompt": (
            "Implement `eval_expr_with_unary(expr: str) -> int` without using `eval()` or `exec()`.\n"
            "Support integers, whitespace, parentheses `(...)`, binary `+`, `-`, `*`, `/` (integer division truncating toward zero),\n"
            "and chained unary `+` / `-` operators (e.g., `--5 == 5`, `-(3 - 7) == 4`, `2 * -3 == -6`)."
        ),
        "starter_code": "def eval_expr_with_unary(expr: str) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert eval_expr_with_unary('--5 + +3') == 8\n"
            "    assert eval_expr_with_unary('-(3 - 7) * 2') == 8\n"
            "    assert eval_expr_with_unary('-7 / 2') == -3\n"
            "    assert eval_expr_with_unary('14 - 3 * -2 + (-8 / 3)') == 18\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert eval_expr_with_unary('---4') == -4\n"
            "    assert eval_expr_with_unary('2 * (3 + 4 * -(1 - 3))') == 22\n"
            "    assert eval_expr_with_unary('(-100 / 3) * -3') == 99\n"
            "    assert eval_expr_with_unary('1 - (-(-2))') == -1\n"
        ),
        "known_test_inputs": ["'14 - 3 * -2 + (-8 / 3)'", "'-(3 - 7) * 2'"],
        "reference_solution": (
            "def eval_expr_with_unary(expr: str) -> int:\n"
            "    s = expr\n"
            "    n = len(s)\n"
            "    pos = 0\n\n"
            "    def skip_ws() -> None:\n"
            "        nonlocal pos\n"
            "        while pos < n and s[pos].isspace():\n"
            "            pos += 1\n\n"
            "    def parse_expr() -> int:\n"
            "        nonlocal pos\n"
            "        val = parse_term()\n"
            "        while True:\n"
            "            skip_ws()\n"
            "            if pos < n and s[pos] in '+-':\n"
            "                op = s[pos]\n"
            "                pos += 1\n"
            "                rhs = parse_term()\n"
            "                val = val + rhs if op == '+' else val - rhs\n"
            "            else:\n"
            "                break\n"
            "        return val\n\n"
            "    def parse_term() -> int:\n"
            "        nonlocal pos\n"
            "        val = parse_factor()\n"
            "        while True:\n"
            "            skip_ws()\n"
            "            if pos < n and s[pos] in '*/':\n"
            "                op = s[pos]\n"
            "                pos += 1\n"
            "                rhs = parse_factor()\n"
            "                if op == '*':\n"
            "                    val *= rhs\n"
            "                else:\n"
            "                    q = abs(val) // abs(rhs)\n"
            "                    val = -q if (val < 0) ^ (rhs < 0) else q\n"
            "            else:\n"
            "                break\n"
            "        return val\n\n"
            "    def parse_factor() -> int:\n"
            "        nonlocal pos\n"
            "        skip_ws()\n"
            "        if pos < n and s[pos] in '+-':\n"
            "            op = s[pos]\n"
            "            pos += 1\n"
            "            sub = parse_factor()\n"
            "            return sub if op == '+' else -sub\n"
            "        if pos < n and s[pos] == '(':\n"
            "            pos += 1\n"
            "            val = parse_expr()\n"
            "            skip_ws()\n"
            "            pos += 1\n"
            "            return val\n"
            "        start = pos\n"
            "        while pos < n and s[pos].isdigit():\n"
            "            pos += 1\n"
            "        return int(s[start:pos])\n\n"
            "    return parse_expr()\n"
        ),
    },
    {
        "problem_id": "prob_08",
        "title": "Nested Run-Length Decoder with Escaped Digits",
        "category": "parsing",
        "difficulty": "hard",
        "function_name": "decode_nested_rle",
        "prompt": (
            "Implement `decode_nested_rle(encoded: str) -> str`.\n"
            "Format rules:\n"
            "- `k[pattern]` repeats `pattern` `k` times (`k >= 0`, possibly multi-digit or `0`).\n"
            "- Backslash escapes the next literal character (`\\3` -> `'3'`, `\\[` -> `'['`, `\\\\` -> `'\\\\'`),\n"
            "  even inside brackets."
        ),
        "starter_code": "def decode_nested_rle(encoded: str) -> str:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert decode_nested_rle('3[a2[c]]') == 'accaccacc'\n"
            "    assert decode_nested_rle('0[abc]2[xy]') == 'xyxy'\n"
            "    assert decode_nested_rle('2[a\\\\3\\\\[b]') == 'a3[ba3[b'\n"
            "    assert decode_nested_rle('10[x]') == 'xxxxxxxxxx'\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert decode_nested_rle('') == ''\n"
            "    assert decode_nested_rle('2[\\\\3]3[\\\\[]') == '33[[['\n"
            "    assert decode_nested_rle('2[a1[b0[c]]]') == 'abab'\n"
            "    assert decode_nested_rle('3[\\\\2x]') == '2x2x2x'\n"
        ),
        "known_test_inputs": ["'3[a2[c]]'", "'2[a\\\\3\\\\[b]'"],
        "reference_solution": (
            "def decode_nested_rle(encoded: str) -> str:\n"
            "    stack: list[tuple[list[str], int]] = []\n"
            "    cur: list[str] = []\n"
            "    num = 0\n"
            "    has_num = False\n"
            "    i = 0\n"
            "    n = len(encoded)\n"
            "    while i < n:\n"
            "        ch = encoded[i]\n"
            "        if ch == '\\\\' and i + 1 < n:\n"
            "            cur.append(encoded[i + 1])\n"
            "            i += 2\n"
            "            continue\n"
            "        if ch.isdigit():\n"
            "            num = num * 10 + int(ch)\n"
            "            has_num = True\n"
            "        elif ch == '[':\n"
            "            repeat = num if has_num else 1\n"
            "            stack.append((cur, repeat))\n"
            "            cur = []\n"
            "            num = 0\n"
            "            has_num = False\n"
            "        elif ch == ']':\n"
            "            prev, repeat = stack.pop()\n"
            "            prev.append(''.join(cur) * repeat)\n"
            "            cur = prev\n"
            "        else:\n"
            "            cur.append(ch)\n"
            "        i += 1\n"
            "    return ''.join(cur)\n"
        ),
    },
    {
        "problem_id": "prob_09",
        "title": "Canonical Unix Path with Hidden Dot-Files",
        "category": "parsing",
        "difficulty": "medium",
        "function_name": "canonical_unix_path",
        "prompt": (
            "Implement `canonical_unix_path(path: str) -> str`.\n"
            "Normalize a Unix path: collapse multiple `/`, resolve `.` and `..` (without going above `/`),\n"
            "and preserve hidden filenames like `...`, `..foo`, `.hidden` (only exact `.` and `..` are special).\n"
            "Never include a trailing `/` unless the canonical path is root `'/'`."
        ),
        "starter_code": "def canonical_unix_path(path: str) -> str:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert canonical_unix_path('/../') == '/'\n"
            "    assert canonical_unix_path('/home//foo/') == '/home/foo'\n"
            "    assert canonical_unix_path('/a/./b/../../c/.../.hidden/') == '/c/.../.hidden'\n"
            "    assert canonical_unix_path('/..foo/../bar') == '/bar'\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert canonical_unix_path('/') == '/'\n"
            "    assert canonical_unix_path('/a/b/c/../../../..') == '/'\n"
            "    assert canonical_unix_path('/.../.config/..data/') == '/.../.config/..data'\n"
            "    assert canonical_unix_path('///') == '/'\n"
        ),
        "known_test_inputs": ["'/a/./b/../../c/.../.hidden/'", "'/..foo/../bar'"],
        "reference_solution": (
            "def canonical_unix_path(path: str) -> str:\n"
            "    stack: list[str] = []\n"
            "    for part in path.split('/'):\n"
            "        if part == '' or part == '.':\n"
            "            continue\n"
            "        if part == '..':\n"
            "            if stack:\n"
            "                stack.pop()\n"
            "        else:\n"
            "            stack.append(part)\n"
            "    return '/' + '/'.join(stack)\n"
        ),
    },
    {
        "problem_id": "prob_10",
        "title": "Wildcard Matching with Backslash Escapes",
        "category": "parsing",
        "difficulty": "hard",
        "function_name": "wildcard_match_escaped",
        "prompt": (
            "Implement `wildcard_match_escaped(text: str, pattern: str) -> bool`.\n"
            "Match the full `text` against `pattern` where unescaped `*` matches any 0+ characters,\n"
            "unescaped `?` matches any single character, and `\\*`, `\\?`, `\\\\` match literal `*`, `?`, `\\`.\n"
            "Consecutive unescaped `*` must run in polynomial time without exponential backtracking."
        ),
        "starter_code": "def wildcard_match_escaped(text: str, pattern: str) -> bool:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert wildcard_match_escaped('abc*d', 'a*\\\\*d') is True\n"
            "    assert wildcard_match_escaped('abcd', 'a*\\\\*d') is False\n"
            "    assert wildcard_match_escaped('?', '\\\\?') is True\n"
            "    assert wildcard_match_escaped('ab', '\\\\?') is False\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert wildcard_match_escaped('', '***') is True\n"
            "    assert wildcard_match_escaped('a' * 30 + 'b', '*a*a*a*a*a*c') is False\n"
            "    assert wildcard_match_escaped('a\\\\b', 'a\\\\\\\\?') is True\n"
            "    assert wildcard_match_escaped('hello', 'h?*o') is True\n"
        ),
        "known_test_inputs": ["'a*\\\\*d'", "'abc*d'"],
        "reference_solution": (
            "def wildcard_match_escaped(text: str, pattern: str) -> bool:\n"
            "    tokens: list[tuple[str, str]] = []\n"
            "    i = 0\n"
            "    while i < len(pattern):\n"
            "        if pattern[i] == '\\\\' and i + 1 < len(pattern):\n"
            "            tokens.append(('lit', pattern[i + 1]))\n"
            "            i += 2\n"
            "        elif pattern[i] == '*':\n"
            "            if not tokens or tokens[-1][0] != '*':\n"
            "                tokens.append(('*', '*'))\n"
            "            i += 1\n"
            "        elif pattern[i] == '?':\n"
            "            tokens.append(('?', '?'))\n"
            "            i += 1\n"
            "        else:\n"
            "            tokens.append(('lit', pattern[i]))\n"
            "            i += 1\n"
            "    ti = 0\n"
            "    pi = 0\n"
            "    star_pi = -1\n"
            "    star_ti = 0\n"
            "    while ti < len(text):\n"
            "        if pi < len(tokens) and (tokens[pi][0] == '?' or (tokens[pi][0] == 'lit' and tokens[pi][1] == text[ti])):\n"
            "            ti += 1\n"
            "            pi += 1\n"
            "        elif pi < len(tokens) and tokens[pi][0] == '*':\n"
            "            star_pi = pi\n"
            "            star_ti = ti\n"
            "            pi += 1\n"
            "        elif star_pi != -1:\n"
            "            pi = star_pi + 1\n"
            "            star_ti += 1\n"
            "            ti = star_ti\n"
            "        else:\n"
            "            return False\n"
            "    while pi < len(tokens) and tokens[pi][0] == '*':\n"
            "        pi += 1\n"
            "    return pi == len(tokens)\n"
        ),
    },
]
