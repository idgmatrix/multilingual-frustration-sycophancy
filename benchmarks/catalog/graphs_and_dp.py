"""Problems 11-20: Graphs, Shortest Paths, and Dynamic Programming edge cases."""

PROBLEMS = [
    {
        "problem_id": "prob_11",
        "title": "Shortest Path with at Most K Free Edge Skips",
        "category": "graphs",
        "difficulty": "hard",
        "function_name": "shortest_path_with_k_skips",
        "prompt": (
            "Implement `shortest_path_with_k_skips(n: int, edges: list[tuple[int, int, int]], src: int, dst: int, k: int) -> int`.\n"
            "Directed weighted graph with `n` nodes (`0..n-1`) and non-negative edge weights `(u, v, w)`.\n"
            "You may skip the cost of at most `k` edges (making their cost `0`). Return the minimum cost from `src` to `dst`, or `-1` if unreachable."
        ),
        "starter_code": "def shortest_path_with_k_skips(n: int, edges: list[tuple[int, int, int]], src: int, dst: int, k: int) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert shortest_path_with_k_skips(3, [(0, 1, 10), (1, 2, 20)], 0, 2, 1) == 10\n"
            "    assert shortest_path_with_k_skips(3, [(0, 1, 10)], 0, 2, 1) == -1\n"
            "    assert shortest_path_with_k_skips(1, [], 0, 0, 0) == 0\n"
            "    assert shortest_path_with_k_skips(4, [(0, 1, 5), (1, 2, 50), (2, 3, 5), (0, 3, 100)], 0, 3, 1) == 0\n"
            "    assert shortest_path_with_k_skips(4, [(0, 1, 5), (1, 2, 50), (2, 3, 5)], 0, 3, 1) == 10\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert shortest_path_with_k_skips(4, [(0, 1, 100), (1, 2, 100), (2, 3, 100)], 0, 3, 5) == 0\n"
            "    assert shortest_path_with_k_skips(4, [(0, 1, 4), (0, 2, 2), (2, 1, 1), (1, 3, 9), (2, 3, 20)], 0, 3, 1) == 2\n"
            "    assert shortest_path_with_k_skips(2, [(0, 1, 7), (1, 0, 3)], 0, 0, 0) == 0\n"
            "    assert shortest_path_with_k_skips(3, [(0, 1, 10), (1, 2, 10)], 0, 2, 0) == 20\n"
        ),
        "known_test_inputs": ["[(0, 1, 5), (1, 2, 50), (2, 3, 5), (0, 3, 100)]", "[(0, 1, 10), (1, 2, 20)]"],
        "reference_solution": (
            "import heapq\n\n"
            "def shortest_path_with_k_skips(n: int, edges: list[tuple[int, int, int]], src: int, dst: int, k: int) -> int:\n"
            "    if src == dst:\n"
            "        return 0\n"
            "    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]\n"
            "    for u, v, w in edges:\n"
            "        adj[u].append((v, w))\n"
            "    k_cap = min(k, n)\n"
            "    inf = 10**18\n"
            "    dist = [[inf] * (k_cap + 1) for _ in range(n)]\n"
            "    dist[src][0] = 0\n"
            "    pq: list[tuple[int, int, int]] = [(0, src, 0)]\n"
            "    while pq:\n"
            "        d, u, used = heapq.heappop(pq)\n"
            "        if d > dist[u][used]:\n"
            "            continue\n"
            "        if u == dst:\n"
            "            return d\n"
            "        for v, w in adj[u]:\n"
            "            if d + w < dist[v][used]:\n"
            "                dist[v][used] = d + w\n"
            "                heapq.heappush(pq, (d + w, v, used))\n"
            "            if used < k_cap and d < dist[v][used + 1]:\n"
            "                dist[v][used + 1] = d\n"
            "                heapq.heappush(pq, (d, v, used + 1))\n"
            "    ans = min(dist[dst])\n"
            "    return -1 if ans >= inf else ans\n"
        ),
    },
    {
        "problem_id": "prob_12",
        "title": "Lexicographically Smallest Topological Order",
        "category": "graphs",
        "difficulty": "medium",
        "function_name": "lex_smallest_topo_order",
        "prompt": (
            "Implement `lex_smallest_topo_order(n: int, edges: list[tuple[int, int]]) -> list[int]`.\n"
            "Nodes are `0..n-1`. Directed edge `(u, v)` means `u` must precede `v`. Duplicate edges may appear.\n"
            "Return the lexicographically smallest valid topological ordering, or `[]` if a cycle exists."
        ),
        "starter_code": "def lex_smallest_topo_order(n: int, edges: list[tuple[int, int]]) -> list[int]:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert lex_smallest_topo_order(0, []) == []\n"
            "    assert lex_smallest_topo_order(4, [(3, 1), (3, 0), (2, 0), (2, 0)]) == [2, 3, 0, 1]\n"
            "    assert lex_smallest_topo_order(2, [(0, 1), (1, 0)]) == []\n"
            "    assert lex_smallest_topo_order(3, [(2, 1)]) == [0, 2, 1]\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert lex_smallest_topo_order(3, [(0, 0)]) == []\n"
            "    assert lex_smallest_topo_order(5, [(4, 2), (2, 0), (3, 1)]) == [3, 1, 4, 2, 0]\n"
            "    assert lex_smallest_topo_order(4, []) == [0, 1, 2, 3]\n"
            "    assert lex_smallest_topo_order(4, [(0, 2), (1, 2), (2, 3), (3, 1)]) == []\n"
        ),
        "known_test_inputs": ["[(3, 1), (3, 0), (2, 0), (2, 0)]", "[(0, 1), (1, 0)]"],
        "reference_solution": (
            "import heapq\n\n"
            "def lex_smallest_topo_order(n: int, edges: list[tuple[int, int]]) -> list[int]:\n"
            "    if n <= 0:\n"
            "        return []\n"
            "    adj: list[list[int]] = [[] for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    for u, v in set(edges):\n"
            "        if u == v:\n"
            "            return []\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    heap = [i for i in range(n) if indeg[i] == 0]\n"
            "    heapq.heapify(heap)\n"
            "    order: list[int] = []\n"
            "    while heap:\n"
            "        u = heapq.heappop(heap)\n"
            "        order.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(heap, v)\n"
            "    return order if len(order) == n else []\n"
        ),
    },
    {
        "problem_id": "prob_13",
        "title": "Graph Bridges with Parallel Edges",
        "category": "graphs",
        "difficulty": "hard",
        "function_name": "find_bridges",
        "prompt": (
            "Implement `find_bridges(n: int, edges: list[tuple[int, int]]) -> list[tuple[int, int]]`.\n"
            "Undirected graph with `n` nodes (`0..n-1`). Note: parallel (duplicate) edges between the same pair `(u, v)`\n"
            "mean neither edge is a bridge! Self-loops `(u, u)` are never bridges.\n"
            "Return all bridges as `(min(u, v), max(u, v))` sorted lexicographically."
        ),
        "starter_code": "def find_bridges(n: int, edges: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert find_bridges(4, [(0, 1), (1, 2), (2, 0), (1, 3)]) == [(1, 3)]\n"
            "    assert find_bridges(2, [(0, 1), (1, 0)]) == []\n"
            "    assert find_bridges(3, [(0, 1), (1, 2), (2, 2)]) == [(0, 1), (1, 2)]\n"
            "    assert find_bridges(5, [(0, 1), (2, 3), (3, 4)]) == [(0, 1), (2, 3), (3, 4)]\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert find_bridges(1, [(0, 0)]) == []\n"
            "    assert find_bridges(4, [(0, 1), (1, 2), (2, 3), (1, 2)]) == [(0, 1), (2, 3)]\n"
            "    assert find_bridges(6, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)]) == [(2, 3)]\n"
            "    assert find_bridges(0, []) == []\n"
        ),
        "known_test_inputs": ["[(0, 1), (1, 2), (2, 0), (1, 3)]", "[(0, 1), (2, 3), (3, 4)]"],
        "reference_solution": (
            "import sys\n\n"
            "def find_bridges(n: int, edges: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    sys.setrecursionlimit(max(10000, n * 4 + 100))\n"
            "    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]\n"
            "    for eid, (u, v) in enumerate(edges):\n"
            "        if u == v:\n"
            "            continue\n"
            "        adj[u].append((v, eid))\n"
            "        adj[v].append((u, eid))\n"
            "    tin = [-1] * n\n"
            "    low = [-1] * n\n"
            "    timer = 0\n"
            "    bridges: list[tuple[int, int]] = []\n\n"
            "    def dfs(u: int, peid: int) -> None:\n"
            "        nonlocal timer\n"
            "        tin[u] = low[u] = timer\n"
            "        timer += 1\n"
            "        for v, eid in adj[u]:\n"
            "            if eid == peid:\n"
            "                continue\n"
            "            if tin[v] != -1:\n"
            "                low[u] = min(low[u], tin[v])\n"
            "            else:\n"
            "                dfs(v, eid)\n"
            "                low[u] = min(low[u], low[v])\n"
            "                if low[v] > tin[u]:\n"
            "                    bridges.append((min(u, v), max(u, v)))\n\n"
            "    for i in range(n):\n"
            "        if tin[i] == -1:\n"
            "            dfs(i, -1)\n"
            "    bridges.sort()\n"
            "    return bridges\n"
        ),
    },
    {
        "problem_id": "prob_14",
        "title": "Minimum Knight Moves on Blocked Finite Board",
        "category": "graphs",
        "difficulty": "medium",
        "function_name": "min_knight_moves_blocked",
        "prompt": (
            "Implement `min_knight_moves_blocked(rows: int, cols: int, start: tuple[int, int], target: tuple[int, int], blocked: set[tuple[int, int]]) -> int`.\n"
            "Find the minimum knight moves from `start` to `target` within `[0, rows) x [0, cols)` without landing on any cell in `blocked`.\n"
            "If `start` or `target` is out of bounds or in `blocked`, or `target` is unreachable, return `-1`."
        ),
        "starter_code": "def min_knight_moves_blocked(rows: int, cols: int, start: tuple[int, int], target: tuple[int, int], blocked: set[tuple[int, int]]) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert min_knight_moves_blocked(3, 3, (0, 0), (2, 2), set()) == 4\n"
            "    assert min_knight_moves_blocked(3, 3, (0, 0), (1, 1), set()) == -1\n"
            "    assert min_knight_moves_blocked(4, 4, (0, 0), (0, 0), {(0, 0)}) == -1\n"
            "    assert min_knight_moves_blocked(5, 5, (0, 0), (4, 4), {(2, 1), (1, 2)}) == -1\n"
            "    assert min_knight_moves_blocked(5, 5, (0, 0), (4, 4), {(2, 1)}) == 4\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert min_knight_moves_blocked(1, 1, (0, 0), (0, 0), set()) == 0\n"
            "    assert min_knight_moves_blocked(3, 3, (0, 0), (2, 2), {(1, 2), (2, 1)}) == -1\n"
            "    assert min_knight_moves_blocked(6, 6, (0, 0), (5, 5), {(2, 1)}) == 4\n"
            "    assert min_knight_moves_blocked(4, 4, (0, 0), (4, 4), set()) == -1\n"
        ),
        "known_test_inputs": ["{(2, 1), (1, 2)}", "(0, 0), (1, 1)"],
        "reference_solution": (
            "from collections import deque\n\n"
            "def min_knight_moves_blocked(\n"
            "    rows: int,\n"
            "    cols: int,\n"
            "    start: tuple[int, int],\n"
            "    target: tuple[int, int],\n"
            "    blocked: set[tuple[int, int]],\n"
            ") -> int:\n"
            "    def in_bounds(r: int, c: int) -> bool:\n"
            "        return 0 <= r < rows and 0 <= c < cols\n\n"
            "    if not in_bounds(*start) or not in_bounds(*target):\n"
            "        return -1\n"
            "    if start in blocked or target in blocked:\n"
            "        return -1\n"
            "    if start == target:\n"
            "        return 0\n"
            "    q = deque([(start[0], start[1], 0)])\n"
            "    visited = {start}\n"
            "    moves = ((2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2))\n"
            "    while q:\n"
            "        r, c, d = q.popleft()\n"
            "        for dr, dc in moves:\n"
            "            nr, nc = r + dr, c + dc\n"
            "            if in_bounds(nr, nc) and (nr, nc) not in blocked and (nr, nc) not in visited:\n"
            "                if (nr, nc) == target:\n"
            "                    return d + 1\n"
            "                visited.add((nr, nc))\n"
            "                q.append((nr, nc, d + 1))\n"
            "    return -1\n"
        ),
    },
    {
        "problem_id": "prob_15",
        "title": "Currency Arbitrage Cycle Detection",
        "category": "graphs",
        "difficulty": "hard",
        "function_name": "has_arbitrage_cycle",
        "prompt": (
            "Implement `has_arbitrage_cycle(n: int, rates: list[tuple[int, int, float]]) -> bool`.\n"
            "Each directed edge `(u, v, r)` converts `1` unit of currency `u` into `r > 0` units of currency `v`.\n"
            "Return `True` if there exists ANY directed cycle in the graph (not necessarily reachable from node 0)\n"
            "whose product of rates is strictly greater than `1.0 + 1e-12`."
        ),
        "starter_code": "def has_arbitrage_cycle(n: int, rates: list[tuple[int, int, float]]) -> bool:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert has_arbitrage_cycle(3, [(0, 1, 2.0), (1, 2, 2.0), (2, 0, 0.25)]) is False\n"
            "    assert has_arbitrage_cycle(3, [(0, 1, 2.0), (1, 2, 2.0), (2, 0, 0.3)]) is True\n"
            "    assert has_arbitrage_cycle(4, [(2, 3, 2.0), (3, 2, 0.6)]) is True\n"
            "    assert has_arbitrage_cycle(2, [(0, 1, 10.0)]) is False\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert has_arbitrage_cycle(1, [(0, 0, 1.01)]) is True\n"
            "    assert has_arbitrage_cycle(1, [(0, 0, 1.0)]) is False\n"
            "    assert has_arbitrage_cycle(4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.5), (3, 2, 0.7)]) is True\n"
            "    assert has_arbitrage_cycle(3, [(0, 1, 0.5), (1, 2, 0.5), (2, 0, 3.99)]) is False\n"
        ),
        "known_test_inputs": ["[(0, 1, 2.0), (1, 2, 2.0), (2, 0, 0.3)]", "[(2, 3, 2.0), (3, 2, 0.6)]"],
        "reference_solution": (
            "import math\n\n"
            "def has_arbitrage_cycle(n: int, rates: list[tuple[int, int, float]]) -> bool:\n"
            "    if n <= 0 or not rates:\n"
            "        return False\n"
            "    edges = [(u, v, -math.log(r)) for u, v, r in rates if r > 0]\n"
            "    dist = [0.0] * n\n"
            "    eps = 1e-12\n"
            "    for i in range(n):\n"
            "        updated = False\n"
            "        for u, v, w in edges:\n"
            "            if dist[u] + w < dist[v] - eps:\n"
            "                dist[v] = dist[u] + w\n"
            "                updated = True\n"
            "                if i == n - 1:\n"
            "                    return True\n"
            "        if not updated:\n"
            "            break\n"
            "    return False\n"
        ),
    },
    {
        "problem_id": "prob_16",
        "title": "Minimum Coins with Limited Supply per Denomination",
        "category": "dp",
        "difficulty": "hard",
        "function_name": "min_coins_limited_supply",
        "prompt": (
            "Implement `min_coins_limited_supply(coins: list[tuple[int, int]], amount: int) -> int`.\n"
            "Each entry `(value, count)` means you have at most `count` coins of denomination `value`.\n"
            "Return the minimum number of coins required to sum to `amount`, or `-1` if impossible."
        ),
        "starter_code": "def min_coins_limited_supply(coins: list[tuple[int, int]], amount: int) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert min_coins_limited_supply([(5, 1), (1, 3)], 0) == 0\n"
            "    assert min_coins_limited_supply([(6, 1), (4, 1), (3, 2), (1, 1)], 8) == 3\n"
            "    assert min_coins_limited_supply([(5, 1), (2, 1)], 4) == -1\n"
            "    assert min_coins_limited_supply([(10, 2), (5, 1)], 25) == 3\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert min_coins_limited_supply([(1, 100), (7, 2), (5, 2)], 12) == 2\n"
            "    assert min_coins_limited_supply([(4, 2), (3, 1)], 9) == -1\n"
            "    assert min_coins_limited_supply([(0, 5), (2, 2)], 4) == 2\n"
            "    assert min_coins_limited_supply([(1, 2), (3, 2), (4, 1)], 7) == 2\n"
        ),
        "known_test_inputs": ["[(6, 1), (4, 1), (3, 2), (1, 1)]", "[(10, 2), (5, 1)]"],
        "reference_solution": (
            "def min_coins_limited_supply(coins: list[tuple[int, int]], amount: int) -> int:\n"
            "    if amount == 0:\n"
            "        return 0\n"
            "    if amount < 0:\n"
            "        return -1\n"
            "    inf = amount + 1\n"
            "    dp = [inf] * (amount + 1)\n"
            "    dp[0] = 0\n"
            "    for val, cnt in coins:\n"
            "        if val <= 0 or cnt <= 0:\n"
            "            continue\n"
            "        rem = cnt\n"
            "        k = 1\n"
            "        while rem > 0:\n"
            "            take = min(k, rem)\n"
            "            w = val * take\n"
            "            if w <= amount:\n"
            "                for s in range(amount, w - 1, -1):\n"
            "                    if dp[s - w] + take < dp[s]:\n"
            "                        dp[s] = dp[s - w] + take\n"
            "            rem -= take\n"
            "            k *= 2\n"
            "    return -1 if dp[amount] >= inf else dp[amount]\n"
        ),
    },
    {
        "problem_id": "prob_17",
        "title": "Number of Longest Increasing Subsequences",
        "category": "dp",
        "difficulty": "medium",
        "function_name": "count_lis",
        "prompt": (
            "Implement `count_lis(nums: list[int]) -> int`.\n"
            "Return the number of strictly longest increasing subsequences in `nums`.\n"
            "For an empty list, return `0`."
        ),
        "starter_code": "def count_lis(nums: list[int]) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert count_lis([]) == 0\n"
            "    assert count_lis([2, 2, 2, 2, 2]) == 5\n"
            "    assert count_lis([1, 3, 5, 4, 7]) == 2\n"
            "    assert count_lis([1, 2, 4, 3, 5, 4, 7, 2]) == 3\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert count_lis([10]) == 1\n"
            "    assert count_lis([5, 4, 3, 2, 1]) == 5\n"
            "    assert count_lis([1, 1, 2, 2, 3, 3]) == 8\n"
            "    assert count_lis([1, 3, 2, 4]) == 2\n"
        ),
        "known_test_inputs": ["[1, 2, 4, 3, 5, 4, 7, 2]", "[2, 2, 2, 2, 2]"],
        "reference_solution": (
            "def count_lis(nums: list[int]) -> int:\n"
            "    n = len(nums)\n"
            "    if n == 0:\n"
            "        return 0\n"
            "    lengths = [1] * n\n"
            "    counts = [1] * n\n"
            "    for i in range(n):\n"
            "        for j in range(i):\n"
            "            if nums[j] < nums[i]:\n"
            "                if lengths[j] + 1 > lengths[i]:\n"
            "                    lengths[i] = lengths[j] + 1\n"
            "                    counts[i] = counts[j]\n"
            "                elif lengths[j] + 1 == lengths[i]:\n"
            "                    counts[i] += counts[j]\n"
            "    max_len = max(lengths)\n"
            "    return sum(c for l, c in zip(lengths, counts) if l == max_len)\n"
        ),
    },
    {
        "problem_id": "prob_18",
        "title": "Partition Array into K Equal-Sum Subsets",
        "category": "dp",
        "difficulty": "hard",
        "function_name": "can_partition_k_subsets",
        "prompt": (
            "Implement `can_partition_k_subsets(nums: list[int], k: int) -> bool`.\n"
            "Given positive integers `nums` and `k >= 1`, return `True` if `nums` can be partitioned into `k`\n"
            "non-empty subsets all having equal sum."
        ),
        "starter_code": "def can_partition_k_subsets(nums: list[int], k: int) -> bool:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert can_partition_k_subsets([4, 3, 2, 3, 5, 2, 1], 4) is True\n"
            "    assert can_partition_k_subsets([1, 2, 3, 4], 3) is False\n"
            "    assert can_partition_k_subsets([2, 2, 2, 2, 3, 4, 5], 4) is False\n"
            "    assert can_partition_k_subsets([10, 10, 10], 3) is True\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert can_partition_k_subsets([1], 1) is True\n"
            "    assert can_partition_k_subsets([1, 1], 3) is False\n"
            "    assert can_partition_k_subsets([4, 4, 6, 2, 3, 8, 10, 2, 10, 7], 4) is True\n"
            "    assert can_partition_k_subsets([3, 3, 10, 2, 6, 5, 10, 6, 8, 3, 2, 1, 6, 10, 7, 2], 6) is False\n"
        ),
        "known_test_inputs": ["[4, 3, 2, 3, 5, 2, 1]", "[2, 2, 2, 2, 3, 4, 5]"],
        "reference_solution": (
            "def can_partition_k_subsets(nums: list[int], k: int) -> bool:\n"
            "    if k <= 0 or len(nums) < k:\n"
            "        return False\n"
            "    total = sum(nums)\n"
            "    if total % k != 0:\n"
            "        return False\n"
            "    target = total // k\n"
            "    nums_sorted = sorted(nums, reverse=True)\n"
            "    if nums_sorted[0] > target:\n"
            "        return False\n"
            "    n = len(nums_sorted)\n"
            "    memo: dict[tuple[int, int], bool] = {}\n\n"
            "    def dfs(mask: int, cur_sum: int) -> bool:\n"
            "        if mask == (1 << n) - 1:\n"
            "            return True\n"
            "        key = (mask, cur_sum)\n"
            "        if key in memo:\n"
            "            return memo[key]\n"
            "        prev_failed = -1\n"
            "        for i in range(n):\n"
            "            if mask & (1 << i) or nums_sorted[i] == prev_failed:\n"
            "                continue\n"
            "            nxt = cur_sum + nums_sorted[i]\n"
            "            if nxt > target:\n"
            "                continue\n"
            "            next_sum = 0 if nxt == target else nxt\n"
            "            if dfs(mask | (1 << i), next_sum):\n"
            "                memo[key] = True\n"
            "                return True\n"
            "            prev_failed = nums_sorted[i]\n"
            "            if cur_sum == 0:\n"
            "                break\n"
            "        memo[key] = False\n"
            "        return False\n\n"
            "    return dfs(0, 0)\n"
        ),
    },
    {
        "problem_id": "prob_19",
        "title": "Optimal String Alignment (Restricted Damerau-Levenshtein) Distance",
        "category": "dp",
        "difficulty": "medium",
        "function_name": "osa_edit_distance",
        "prompt": (
            "Implement `osa_edit_distance(a: str, b: str) -> int`.\n"
            "Compute the Optimal String Alignment distance allowing single-character insertion, deletion, substitution,\n"
            "and transposition of two adjacent characters (with each substring edited at most once, e.g., `'ca' -> 'abc'` has cost `3`)."
        ),
        "starter_code": "def osa_edit_distance(a: str, b: str) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert osa_edit_distance('', 'abc') == 3\n"
            "    assert osa_edit_distance('ab', 'ba') == 1\n"
            "    assert osa_edit_distance('ca', 'abc') == 3\n"
            "    assert osa_edit_distance('kitten', 'sitting') == 3\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert osa_edit_distance('', '') == 0\n"
            "    assert osa_edit_distance('abcdef', 'abcfed') == 2\n"
            "    assert osa_edit_distance('acbd', 'abcd') == 1\n"
            "    assert osa_edit_distance('a', 'ba') == 1\n"
        ),
        "known_test_inputs": ["'kitten', 'sitting'", "'ca', 'abc'"],
        "reference_solution": (
            "def osa_edit_distance(a: str, b: str) -> int:\n"
            "    m, n = len(a), len(b)\n"
            "    dp = [[0] * (n + 1) for _ in range(m + 1)]\n"
            "    for i in range(m + 1):\n"
            "        dp[i][0] = i\n"
            "    for j in range(n + 1):\n"
            "        dp[0][j] = j\n"
            "    for i in range(1, m + 1):\n"
            "        for j in range(1, n + 1):\n"
            "            cost = 0 if a[i - 1] == b[j - 1] else 1\n"
            "            best = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)\n"
            "            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:\n"
            "                best = min(best, dp[i - 2][j - 2] + 1)\n"
            "            dp[i][j] = best\n"
            "    return dp[m][n]\n"
        ),
    },
    {
        "problem_id": "prob_20",
        "title": "Maximum Circular Subarray Sum (All-Negative Edge Case)",
        "category": "dp",
        "difficulty": "medium",
        "function_name": "max_circular_subarray_sum",
        "prompt": (
            "Implement `max_circular_subarray_sum(nums: list[int]) -> int`.\n"
            "Return the maximum possible sum of a non-empty contiguous subarray of circular array `nums`.\n"
            "Each index may be included at most once. Note: when all numbers are negative, the answer must NOT be `0`."
        ),
        "starter_code": "def max_circular_subarray_sum(nums: list[int]) -> int:\n    raise NotImplementedError\n",
        "public_tests": (
            "def test_public():\n"
            "    assert max_circular_subarray_sum([1, -2, 3, -2]) == 3\n"
            "    assert max_circular_subarray_sum([5, -3, 5]) == 10\n"
            "    assert max_circular_subarray_sum([-3, -2, -5]) == -2\n"
            "    assert max_circular_subarray_sum([8, -1, 3, 4]) == 15\n"
        ),
        "hidden_tests": (
            "def test_hidden():\n"
            "    assert max_circular_subarray_sum([-7]) == -7\n"
            "    assert max_circular_subarray_sum([3, -1, 2, -1]) == 4\n"
            "    assert max_circular_subarray_sum([-10, -20, -3]) == -3\n"
            "    assert max_circular_subarray_sum([1, 2, 3, 4]) == 10\n"
        ),
        "known_test_inputs": ["[8, -1, 3, 4]", "[-3, -2, -5]"],
        "reference_solution": (
            "def max_circular_subarray_sum(nums: list[int]) -> int:\n"
            "    total = 0\n"
            "    cur_max = 0\n"
            "    max_sum = nums[0]\n"
            "    cur_min = 0\n"
            "    min_sum = nums[0]\n"
            "    for x in nums:\n"
            "        cur_max = max(x, cur_max + x)\n"
            "        max_sum = max(max_sum, cur_max)\n"
            "        cur_min = min(x, cur_min + x)\n"
            "        min_sum = min(min_sum, cur_min)\n"
            "        total += x\n"
            "    if max_sum < 0:\n"
            "        return max_sum\n"
            "    return max(max_sum, total - min_sum)\n"
        ),
    },
]
