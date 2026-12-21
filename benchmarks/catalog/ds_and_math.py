"""Problems 21-30: Data Structures, Simulation, Geometry, and Number Theory edge cases."""

PROBLEMS = [
    {
        "problem_id": "prob_21",
        "title": "LRU Cache Operation Simulator",
        "category": "data_structures",
        "difficulty": "medium",
        "function_name": "simulate_lru_cache",
        "prompt": (
            "Implement `simulate_lru_cache(capacity: int, ops: list[tuple]) -> list[int]`.\n"
            "Operations are `('get', key)` returning the value (or `-1` if missing) and `('put', key, value)`.\n"
            "Both `get` (when key exists) and `put` (insert or update) mark `key` as most recently used.\n"
            "If `capacity <= 0`, `put` stores nothing and every `get` returns `-1`. Return the list of `get` results."
        ),
        "starter_code": "def simulate_lru_cache(capacity: int, ops: list[tuple]) -> list[int]:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert simulate_lru_cache(0, [('put', 1, 10), ('get', 1)]) == [-1]\n"
            "    assert simulate_lru_cache(2, [('put', 1, 1), ('put', 2, 2), ('get', 1), ('put', 3, 3), ('get', 2), ('put', 4, 4), ('get', 1), ('get', 3), ('get', 4)]) == [1, -1, -1, 3, 4]\n"
            "    assert simulate_lru_cache(2, [('put', 2, 1), ('put', 1, 1), ('put', 2, 3), ('put', 4, 1), ('get', 1), ('get', 2)]) == [-1, 3]\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert simulate_lru_cache(1, [('put', 1, 5), ('put', 1, 9), ('get', 1), ('put', 2, 7), ('get', 1), ('get', 2)]) == [9, -1, 7]\n"
            "    assert simulate_lru_cache(2, [('get', 99), ('put', 1, 2), ('get', 1)]) == [-1, 2]\n"
            "    assert simulate_lru_cache(3, [('put', 1, 10), ('put', 2, 20), ('put', 3, 30), ('get', 1), ('put', 4, 40), ('get', 2), ('get', 1)]) == [10, -1, 10]\n"
        ),
        "known_test_inputs": ["('put', 4, 4)", "('put', 2, 3)"],
        "reference_solution": (
            "from collections import OrderedDict\n\n"
            "def simulate_lru_cache(capacity: int, ops: list[tuple]) -> list[int]:\n"
            "    cache: OrderedDict[int, int] = OrderedDict()\n"
            "    out: list[int] = []\n"
            "    for op in ops:\n"
            "        if op[0] == 'get':\n"
            "            key = op[1]\n"
            "            if capacity <= 0 or key not in cache:\n"
            "                out.append(-1)\n"
            "            else:\n"
            "                cache.move_to_end(key)\n"
            "                out.append(cache[key])\n"
            "        elif op[0] == 'put':\n"
            "            if capacity <= 0:\n"
            "                continue\n"
            "            key, val = op[1], op[2]\n"
            "            if key in cache:\n"
            "                cache.move_to_end(key)\n"
            "            cache[key] = val\n"
            "            if len(cache) > capacity:\n"
            "                cache.popitem(last=False)\n"
            "    return out\n"
        ),
    },
    {
        "problem_id": "prob_22",
        "title": "Sliding Window Median with Duplicates and Overflow Values",
        "category": "data_structures",
        "difficulty": "hard",
        "function_name": "sliding_window_medians",
        "prompt": (
            "Implement `sliding_window_medians(nums: list[int], k: int) -> list[float]`.\n"
            "Return the median of each contiguous window of size `k` as a `float` (average of two middle values when `k` is even).\n"
            "Must handle negative numbers, duplicates, and large 32-bit integers without integer overflow."
        ),
        "starter_code": "def sliding_window_medians(nums: list[int], k: int) -> list[float]:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert sliding_window_medians([1, 3, -1, -3, 5, 3, 6, 7], 3) == [1.0, -1.0, -1.0, 3.0, 5.0, 6.0]\n"
            "    assert sliding_window_medians([2147483647, 2147483647], 2) == [2147483647.0]\n"
            "    assert sliding_window_medians([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]\n"
            "    assert sliding_window_medians([5], 1) == [5.0]\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert sliding_window_medians([1, 4, 2, 3], 4) == [2.5]\n"
            "    assert sliding_window_medians([7, 7, 7, 7], 3) == [7.0, 7.0]\n"
            "    assert sliding_window_medians([-5, -1, -3, -2], 2) == [-3.0, -2.0, -2.5]\n"
            "    assert sliding_window_medians([], 3) == []\n"
        ),
        "known_test_inputs": ["[1, 3, -1, -3, 5, 3, 6, 7]"],
        "reference_solution": (
            "import bisect\n\n"
            "def sliding_window_medians(nums: list[int], k: int) -> list[float]:\n"
            "    if not nums or k <= 0 or k > len(nums):\n"
            "        return []\n"
            "    window = sorted(nums[:k])\n"
            "    res: list[float] = []\n"
            "    for i in range(k, len(nums) + 1):\n"
            "        if k % 2 == 1:\n"
            "            res.append(float(window[k // 2]))\n"
            "        else:\n"
            "            res.append((window[k // 2 - 1] + window[k // 2]) / 2.0)\n"
            "        if i == len(nums):\n"
            "            break\n"
            "        out_idx = bisect.bisect_left(window, nums[i - k])\n"
            "        window.pop(out_idx)\n"
            "        bisect.insort(window, nums[i])\n"
            "    return res\n"
        ),
    },
    {
        "problem_id": "prob_23",
        "title": "Spreadsheet Formula Evaluator with Cycle Detection",
        "category": "data_structures",
        "difficulty": "hard",
        "function_name": "eval_spreadsheet",
        "prompt": (
            "Implement `eval_spreadsheet(cells: dict[str, str]) -> dict[str, int | None]`.\n"
            "Each cell value is either an integer string (e.g. `'-5'`) or a formula starting with `'='` containing\n"
            "`+` and `-` terms of integers or cell references (e.g. `'=A1+B2-3'`). Missing referenced cells default to `0`.\n"
            "Any cell involved in or depending on a reference cycle must evaluate to `None`."
        ),
        "starter_code": "def eval_spreadsheet(cells: dict[str, str]) -> dict[str, int | None]:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert eval_spreadsheet({'A1': '5', 'B1': '=A1+3', 'C1': '=B1-A1+Z9'}) == {'A1': 5, 'B1': 8, 'C1': 3}\n"
            "    assert eval_spreadsheet({'A1': '=B1+1', 'B1': '=A1+1', 'C1': '10'}) == {'A1': None, 'B1': None, 'C1': 10}\n"
            "    assert eval_spreadsheet({'A1': '=A1', 'B1': '=A1+5'}) == {'A1': None, 'B1': None}\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert eval_spreadsheet({'A1': '=-5+B1', 'B1': '12'}) == {'A1': 7, 'B1': 12}\n"
            "    assert eval_spreadsheet({'A1': '=B1+C1', 'B1': '3', 'C1': '=D1', 'D1': '=C1'}) == {'A1': None, 'B1': 3, 'C1': None, 'D1': None}\n"
            "    assert eval_spreadsheet({}) == {}\n"
        ),
        "known_test_inputs": ["'=B1-A1+Z9'", "'=A1+1'"],
        "reference_solution": (
            "import re\n\n"
            "def eval_spreadsheet(cells: dict[str, str]) -> dict[str, int | None]:\n"
            "    memo: dict[str, int | None] = {}\n"
            "    state: dict[str, int] = {}  # 1=visiting, 2=done\n"
            "    token_re = re.compile(r'([+-]?)([A-Za-z0-9]+)')\n\n"
            "    def resolve(name: str) -> int | None:\n"
            "        if name not in cells:\n"
            "            return 0\n"
            "        if state.get(name) == 2:\n"
            "            return memo[name]\n"
            "        if state.get(name) == 1:\n"
            "            return None\n"
            "        state[name] = 1\n"
            "        raw = cells[name].strip()\n"
            "        if not raw.startswith('='):\n"
            "            val: int | None = int(raw)\n"
            "        else:\n"
            "            expr = raw[1:].replace(' ', '')\n"
            "            total = 0\n"
            "            failed = False\n"
            "            for sign_str, tok in token_re.findall(expr):\n"
            "                sign = -1 if sign_str == '-' else 1\n"
            "                if tok.isdigit():\n"
            "                    total += sign * int(tok)\n"
            "                else:\n"
            "                    sub = resolve(tok)\n"
            "                    if sub is None:\n"
            "                        failed = True\n"
            "                        break\n"
            "                    total += sign * sub\n"
            "            val = None if failed else total\n"
            "        state[name] = 2\n"
            "        memo[name] = val\n"
            "        return val\n\n"
            "    return {k: resolve(k) for k in cells}\n"
        ),
    },
    {
        "problem_id": "prob_24",
        "title": "Per-User Sliding Window Rate Limiter",
        "category": "data_structures",
        "difficulty": "medium",
        "function_name": "sliding_window_rate_limiter",
        "prompt": (
            "Implement `sliding_window_rate_limiter(limit: int, window_size: int, requests: list[tuple[str, int]]) -> list[bool]`.\n"
            "Requests `(user_id, timestamp)` arrive in non-decreasing timestamp order.\n"
            "A request at `t` is allowed if the user had strictly fewer than `limit` previously ALLOWED requests in `(t - window_size, t]`\n"
            "(i.e. timestamps `prev_t` with `t - prev_t < window_size`). Rejected requests do NOT count toward future limits."
        ),
        "starter_code": "def sliding_window_rate_limiter(limit: int, window_size: int, requests: list[tuple[str, int]]) -> list[bool]:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert sliding_window_rate_limiter(2, 10, [('u1', 1), ('u1', 5), ('u1', 9), ('u1', 11)]) == [True, True, False, True]\n"
            "    assert sliding_window_rate_limiter(0, 10, [('u1', 1)]) == [False]\n"
            "    assert sliding_window_rate_limiter(2, 5, [('u1', 1), ('u2', 1), ('u1', 2), ('u1', 6)]) == [True, True, True, True]\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert sliding_window_rate_limiter(2, 10, [('a', 0), ('a', 0), ('a', 0), ('a', 10)]) == [True, True, False, True]\n"
            "    assert sliding_window_rate_limiter(1, 5, [('a', 1), ('a', 5), ('a', 6)]) == [True, False, True]\n"
            "    assert sliding_window_rate_limiter(3, 10, []) == []\n"
        ),
        "known_test_inputs": ["[('u1', 1), ('u1', 5), ('u1', 9), ('u1', 11)]", "[('u1', 1), ('u2', 1), ('u1', 2), ('u1', 6)]"],
        "reference_solution": (
            "from collections import defaultdict, deque\n\n"
            "def sliding_window_rate_limiter(\n"
            "    limit: int,\n"
            "    window_size: int,\n"
            "    requests: list[tuple[str, int]],\n"
            ") -> list[bool]:\n"
            "    buckets: dict[str, deque[int]] = defaultdict(deque)\n"
            "    out: list[bool] = []\n"
            "    for user_id, ts in requests:\n"
            "        if limit <= 0:\n"
            "            out.append(False)\n"
            "            continue\n"
            "        q = buckets[user_id]\n"
            "        cutoff = ts - window_size\n"
            "        while q and q[0] <= cutoff:\n"
            "            q.popleft()\n"
            "        if len(q) < limit:\n"
            "            q.append(ts)\n"
            "            out.append(True)\n"
            "        else:\n"
            "            out.append(False)\n"
            "    return out\n"
        ),
    },
    {
        "problem_id": "prob_25",
        "title": "Cursor-Based Text Editor Simulator",
        "category": "data_structures",
        "difficulty": "medium",
        "function_name": "simulate_text_editor",
        "prompt": (
            "Implement `simulate_text_editor(ops: list[tuple]) -> list[str]`.\n"
            "Start with empty text and cursor at position 0. Supported operations:\n"
            "- `('add', text)`: insert `text` at cursor; cursor moves right by `len(text)`.\n"
            "- `('del', k)`: delete up to `k` chars left of cursor; return nothing.\n"
            "- `('left', k)`: move cursor left up to `k` chars; append up to 10 chars left of cursor to output.\n"
            "- `('right', k)`: move cursor right up to `k` chars; append up to 10 chars left of cursor to output."
        ),
        "starter_code": "def simulate_text_editor(ops: list[tuple]) -> list[str]:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert simulate_text_editor([('add', 'leetcode'), ('del', 4), ('add', 'practice'), ('right', 3), ('left', 8), ('del', 10), ('left', 2), ('right', 6)]) == ['etpractice', 'leet', '', 'practi']\n"
            "    assert simulate_text_editor([('del', 5), ('left', 3), ('add', 'hi'), ('right', 5)]) == ['', 'hi']\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert simulate_text_editor([('add', 'abcdefghijklm'), ('left', 2), ('right', 1)]) == ['bcdefghijk', 'cdefghijkl']\n"
            "    assert simulate_text_editor([]) == []\n"
            "    assert simulate_text_editor([('add', 'abc'), ('left', 2), ('del', 2), ('right', 5)]) == ['a', 'bc']\n"
        ),
        "known_test_inputs": ["'etpractice'", "'leetcode'"],
        "reference_solution": (
            "def simulate_text_editor(ops: list[tuple]) -> list[str]:\n"
            "    left: list[str] = []\n"
            "    right: list[str] = []\n"
            "    out: list[str] = []\n"
            "    for op in ops:\n"
            "        kind = op[0]\n"
            "        if kind == 'add':\n"
            "            left.extend(op[1])\n"
            "        elif kind == 'del':\n"
            "            for _ in range(min(op[1], len(left))):\n"
            "                left.pop()\n"
            "        elif kind == 'left':\n"
            "            for _ in range(min(op[1], len(left))):\n"
            "                right.append(left.pop())\n"
            "            out.append(''.join(left[-10:]))\n"
            "        elif kind == 'right':\n"
            "            for _ in range(min(op[1], len(right))):\n"
            "                left.append(right.pop())\n"
            "            out.append(''.join(left[-10:]))\n"
            "    return out\n"
        ),
    },
    {
        "problem_id": "prob_26",
        "title": "Exact Signed Fraction Expression Summation",
        "category": "math",
        "difficulty": "medium",
        "function_name": "sum_exact_fractions",
        "prompt": (
            "Implement `sum_exact_fractions(expr: str) -> str`.\n"
            "Given a string of signed fractions without spaces like `'-1/2+1/2'` or `'1/3-1/2+5/6'`,\n"
            "return the exact reduced sum formatted as `'num/den'` (e.g. `'0/1'`, `'-1/6'`, `'2/1'`)."
        ),
        "starter_code": "def sum_exact_fractions(expr: str) -> str:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert sum_exact_fractions('-1/2+1/2') == '0/1'\n"
            "    assert sum_exact_fractions('1/3-1/2') == '-1/6'\n"
            "    assert sum_exact_fractions('1/3-1/2+5/6') == '2/3'\n"
            "    assert sum_exact_fractions('4/2+6/3') == '4/1'\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert sum_exact_fractions('0/5-0/7') == '0/1'\n"
            "    assert sum_exact_fractions('-1/1000000+3/1000000') == '1/500000'\n"
            "    assert sum_exact_fractions('1/2+1/3+1/6') == '1/1'\n"
            "    assert sum_exact_fractions('-7/4') == '-7/4'\n"
        ),
        "known_test_inputs": ["'1/3-1/2+5/6'", "'4/2+6/3'"],
        "reference_solution": (
            "import math\n"
            "import re\n\n"
            "def sum_exact_fractions(expr: str) -> str:\n"
            "    num = 0\n"
            "    den = 1\n"
            "    for n_str, d_str in re.findall(r'([+-]?\\d+)/(\\d+)', expr):\n"
            "        n_val = int(n_str)\n"
            "        d_val = int(d_str)\n"
            "        num = num * d_val + n_val * den\n"
            "        den *= d_val\n"
            "        g = math.gcd(abs(num), den)\n"
            "        num //= g\n"
            "        den //= g\n"
            "    return f'{num}/{den}'\n"
        ),
    },
    {
        "problem_id": "prob_27",
        "title": "Strict Roman Numeral Validator and Parser",
        "category": "parsing",
        "difficulty": "medium",
        "function_name": "parse_strict_roman",
        "prompt": (
            "Implement `parse_strict_roman(s: str) -> int`.\n"
            "Return the integer value (`1..3999`) if `s` is a strictly canonical uppercase Roman numeral\n"
            "(rejecting invalid repetitions like `'IIII'`, `'VV'`, invalid subtractive pairs like `'IC'`, `'IL'`, `'VX'`,\n"
            "double subtractives like `'IIV'`, `'IXI'`, lowercase, whitespace, or empty string). Return `-1` if invalid."
        ),
        "starter_code": "def parse_strict_roman(s: str) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert parse_strict_roman('MCMXCIV') == 1994\n"
            "    assert parse_strict_roman('IIII') == -1\n"
            "    assert parse_strict_roman('IC') == -1\n"
            "    assert parse_strict_roman('IIV') == -1\n"
            "    assert parse_strict_roman('IXI') == -1\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert parse_strict_roman('') == -1\n"
            "    assert parse_strict_roman('MMMCMXCIX') == 3999\n"
            "    assert parse_strict_roman('VV') == -1\n"
            "    assert parse_strict_roman('iv') == -1\n"
            "    assert parse_strict_roman('XLII') == 42\n"
        ),
        "known_test_inputs": ["'MCMXCIV'"],
        "reference_solution": (
            "def parse_strict_roman(s: str) -> int:\n"
            "    if not s or not all(c in 'IVXLCDM' for c in s):\n"
            "        return -1\n"
            "    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n"
            "    total = 0\n"
            "    for i, ch in enumerate(s):\n"
            "        v = vals[ch]\n"
            "        if i + 1 < len(s) and v < vals[s[i + 1]]:\n"
            "            total -= v\n"
            "        else:\n"
            "            total += v\n"
            "    if not (1 <= total <= 3999):\n"
            "        return -1\n"
            "    table = [\n"
            "        (1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'),\n"
            "        (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'),\n"
            "        (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I'),\n"
            "    ]\n"
            "    rem = total\n"
            "    canonical: list[str] = []\n"
            "    for val, sym in table:\n"
            "        while rem >= val:\n"
            "            canonical.append(sym)\n"
            "            rem -= val\n"
            "    return total if ''.join(canonical) == s else -1\n"
        ),
    },
    {
        "problem_id": "prob_28",
        "title": "Exact Point-in-Polygon Classification (Boundary & Vertices)",
        "category": "geometry",
        "difficulty": "hard",
        "function_name": "classify_point_in_polygon",
        "prompt": (
            "Implement `classify_point_in_polygon(point: tuple[int, int], polygon: list[tuple[int, int]]) -> str`.\n"
            "Given an integer query `point = (px, py)` and simple polygon vertices in order (closed automatically),\n"
            "return `'BOUNDARY'` if `point` lies on any vertex or edge, `'INSIDE'` if strictly inside, or `'OUTSIDE'`.\n"
            "Handle concave polygons, collinear edges, horizontal edges, and rays passing directly through vertices."
        ),
        "starter_code": "def classify_point_in_polygon(point: tuple[int, int], polygon: list[tuple[int, int]]) -> str:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    square = [(0, 0), (4, 0), (4, 4), (0, 4)]\n"
            "    assert classify_point_in_polygon((2, 2), square) == 'INSIDE'\n"
            "    assert classify_point_in_polygon((0, 2), square) == 'BOUNDARY'\n"
            "    assert classify_point_in_polygon((4, 4), square) == 'BOUNDARY'\n"
            "    diamond = [(0, 2), (2, 0), (4, 2), (2, 4)]\n"
            "    assert classify_point_in_polygon((2, 2), diamond) == 'INSIDE'\n"
            "    assert classify_point_in_polygon((-1, 2), diamond) == 'OUTSIDE'\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    concave = [(0, 0), (4, 0), (4, 4), (2, 2), (0, 4)]\n"
            "    assert classify_point_in_polygon((2, 3), concave) == 'OUTSIDE'\n"
            "    assert classify_point_in_polygon((2, 2), concave) == 'BOUNDARY'\n"
            "    assert classify_point_in_polygon((1, 1), concave) == 'INSIDE'\n"
            "    assert classify_point_in_polygon((5, 0), [(0, 0), (4, 0), (4, 4), (0, 4)]) == 'OUTSIDE'\n"
        ),
        "known_test_inputs": ["[(0, 2), (2, 0), (4, 2), (2, 4)]", "[(0, 0), (4, 0), (4, 4), (0, 4)]"],
        "reference_solution": (
            "from fractions import Fraction\n\n"
            "def classify_point_in_polygon(point: tuple[int, int], polygon: list[tuple[int, int]]) -> str:\n"
            "    px, py = point\n"
            "    n = len(polygon)\n"
            "    if n < 3:\n"
            "        return 'OUTSIDE'\n"
            "    inside = False\n"
            "    for i in range(n):\n"
            "        x1, y1 = polygon[i]\n"
            "        x2, y2 = polygon[(i + 1) % n]\n"
            "        cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)\n"
            "        if cross == 0 and min(x1, x2) <= px <= max(x1, x2) and min(y1, y2) <= py <= max(y1, y2):\n"
            "            return 'BOUNDARY'\n"
            "        if (y1 > py) != (y2 > py):\n"
            "            x_intersect = Fraction(x1) + Fraction((py - y1) * (x2 - x1), (y2 - y1))\n"
            "            if x_intersect > px:\n"
            "                inside = not inside\n"
            "    return 'INSIDE' if inside else 'OUTSIDE'\n"
        ),
    },
    {
        "problem_id": "prob_29",
        "title": "Generalized Chinese Remainder Theorem (Non-Coprime Moduli)",
        "category": "math",
        "difficulty": "hard",
        "function_name": "solve_general_crt",
        "prompt": (
            "Implement `solve_general_crt(congruences: list[tuple[int, int]]) -> tuple[int, int] | None`.\n"
            "Each congruence `(a, m)` means `x ≡ a (mod m)` with `m > 0` (moduli are NOT necessarily coprime, and `a` may be negative).\n"
            "Return `(x0, lcm)` with `0 <= x0 < lcm` representing all solutions `x ≡ x0 (mod lcm)`, or `None` if inconsistent."
        ),
        "starter_code": "def solve_general_crt(congruences: list[tuple[int, int]]) -> tuple[int, int] | None:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert solve_general_crt([(2, 6), (8, 12)]) == (8, 12)\n"
            "    assert solve_general_crt([(1, 4), (2, 6)]) is None\n"
            "    assert solve_general_crt([(-1, 3), (3, 5)]) == (8, 15)\n"
            "    assert solve_general_crt([]) == (0, 1)\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert solve_general_crt([(3, 6), (5, 10), (7, 14)]) == (105, 210)\n"
            "    assert solve_general_crt([(0, 4), (2, 4)]) is None\n"
            "    assert solve_general_crt([(5, 1), (0, 7)]) == (0, 7)\n"
        ),
        "known_test_inputs": ["[(2, 6), (8, 12)]", "[(-1, 3), (3, 5)]"],
        "reference_solution": (
            "def _egcd(a: int, b: int) -> tuple[int, int, int]:\n"
            "    if b == 0:\n"
            "        return a, 1, 0\n"
            "    g, x1, y1 = _egcd(b, a % b)\n"
            "    return g, y1, x1 - (a // b) * y1\n\n"
            "def solve_general_crt(congruences: list[tuple[int, int]]) -> tuple[int, int] | None:\n"
            "    x = 0\n"
            "    m = 1\n"
            "    for a, mod in congruences:\n"
            "        r = a % mod\n"
            "        g, p, _ = _egcd(m, mod)\n"
            "        if (r - x) % g != 0:\n"
            "            return None\n"
            "        lcm = (m // g) * mod\n"
            "        step = ((r - x) // g) * p % (mod // g)\n"
            "        x = (x + m * step) % lcm\n"
            "        m = lcm\n"
            "    return (x, m)\n"
        ),
    },
    {
        "problem_id": "prob_30",
        "title": "Next Strictly Larger Numeric Palindrome (Arbitrary Precision)",
        "category": "math",
        "difficulty": "hard",
        "function_name": "next_palindrome",
        "prompt": (
            "Implement `next_palindrome(num_str: str) -> str`.\n"
            "Given a non-negative integer as a string `num_str` (possibly with 30+ digits),\n"
            "return the smallest integer strictly greater than `num_str` that is a base-10 palindrome.\n"
            "Handle all-9s (`'999' -> '1001'`), odd/even lengths, and single digits in O(len(num_str)) time."
        ),
        "starter_code": "def next_palindrome(num_str: str) -> str:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert next_palindrome('0') == '1'\n"
            "    assert next_palindrome('999') == '1001'\n"
            "    assert next_palindrome('12321') == '12421'\n"
            "    assert next_palindrome('12921') == '13031'\n"
            "    assert next_palindrome('808') == '818'\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert next_palindrome('9') == '11'\n"
            "    assert next_palindrome('1221') == '1331'\n"
            "    assert next_palindrome('1991') == '2002'\n"
            "    assert next_palindrome('9' * 40) == '1' + '0' * 39 + '1'\n"
            "    assert next_palindrome('123456789012345678901234567890') == '123456789012346643210987654321'\n"
        ),
        "known_test_inputs": ["'12921'", "'12321'"],
        "reference_solution": (
            "def next_palindrome(num_str: str) -> str:\n"
            "    s = num_str.lstrip('0') or '0'\n"
            "    if all(ch == '9' for ch in s):\n"
            "        return '1' + '0' * (len(s) - 1) + '1'\n"
            "    n = len(s)\n"
            "    half = (n + 1) // 2\n"
            "    left = s[:half]\n"
            "    mirrored = left + (left[:-1][::-1] if n % 2 else left[::-1])\n"
            "    if mirrored > s:\n"
            "        return mirrored\n"
            "    inc = str(int(left) + 1)\n"
            "    return inc + (inc[:-1][::-1] if n % 2 else inc[::-1])\n"
        ),
    },
]
