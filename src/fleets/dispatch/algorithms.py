"""Assignment algorithms extracted from frozen benchmark.

Source: reference/ugv-benchmark-public/src/frozen/app.py
SHA-256: 7b52bb550414469937da3098f91313b366137d43bd48b8465b840a97bffeb0a0

Function bodies are copied verbatim.
"""
from collections import deque
import logging
import math
import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)
rr_counter = 0

def reset_round_robin_state():
    """Reset round-robin cursor between experiments."""
    global rr_counter
    rr_counter = 0

def maximum_feasible_matching_size(C):
    """
    Find the maximum possible number of vehicle-request assignments.

    Only finite-cost pairs are considered feasible.
    This is a diagnostic function: it does not modify solver decisions.
    """
    C = np.asarray(C, dtype=float)

    if C.ndim != 2 or np.isnan(C).any() or np.isneginf(C).any():
        raise ValueError(
            "C must be a 2D matrix of finite costs or +inf."
        )

    n, m = C.shape

    if n == 0 or m == 0:
        return 0

    adjacency = [
        np.flatnonzero(np.isfinite(C[i])).tolist()
        for i in range(n)
    ]

    request_owner = [-1] * m

    def augment(i, seen_requests):
        for j in adjacency[i]:
            if j in seen_requests:
                continue

            seen_requests.add(j)
            previous = request_owner[j]

            if previous == -1 or augment(previous, seen_requests):
                request_owner[j] = i
                return True

        return False

    return sum(
        int(augment(i, set()))
        for i in range(n)
    )


def validate_assignment_pairs(C, pairs):
    """
    Validate solver assignments before modifying simulation state.

    Checks:
    - Valid pair format
    - Valid vehicle and request indices
    - No duplicate vehicle assignments
    - No duplicate request assignments
    - Every selected pair is feasible

    Returns the number of selected pairs.
    """
    C = np.asarray(C, dtype=float)

    if C.ndim != 2:
        raise ValueError(
            "C must be a two-dimensional cost matrix."
        )

    used_rows = set()
    used_cols = set()

    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise RuntimeError(
                "Solver returned a malformed assignment pair."
            )

        i, j = pair

        if (
            not isinstance(i, (int, np.integer))
            or not isinstance(j, (int, np.integer))
            or isinstance(i, (bool, np.bool_))
            or isinstance(j, (bool, np.bool_))
        ):
            raise RuntimeError(
                "Solver returned non-integer assignment indices."
            )

        if not (
            0 <= i < C.shape[0]
            and 0 <= j < C.shape[1]
        ):
            raise RuntimeError(
                "Solver returned out-of-bounds indices."
            )

        if (
            i in used_rows
            or j in used_cols
            or not np.isfinite(C[i, j])
        ):
            raise RuntimeError(
                "Solver returned duplicate or infeasible assignment."
            )

        used_rows.add(i)
        used_cols.add(j)

    return len(used_rows)


def assign_hungarian(C):
    """Maximize feasible assignments, then minimize their total cost."""
    C = np.asarray(C, dtype=float)
    if C.ndim != 2:
        raise ValueError("C must be a two-dimensional cost matrix.")

    n, m = C.shape
    if n == 0 or m == 0:
        return []

    feasible = np.isfinite(C)
    neighbours = [
        np.flatnonzero(feasible[i]).tolist()
        for i in range(n)
    ]
    request_owner = [-1] * m

    # Find how many real assignments are possible.
    def augment(i, seen):
        for j in neighbours[i]:
            if j in seen:
                continue
            seen.add(j)

            previous_row = request_owner[j]
            if previous_row == -1 or augment(previous_row, seen):
                request_owner[j] = i
                return True

        return False

    max_matches = 0
    for i in range(n):
        if augment(i, set()):
            max_matches += 1

    if max_matches == 0:
        return []

    # Allow exactly the unavoidable number of idle vehicles.
    dummy_count = n - max_matches
    augmented_cost = np.full(
        (n, m + dummy_count),
        np.inf,
        dtype=float,
    )
    augmented_cost[:, :m] = np.where(feasible, C, np.inf)
    augmented_cost[:, m:] = 0.0

    row_ind, col_ind = linear_sum_assignment(augmented_cost)

    # Dummy columns mean "no assignment" and are not returned.
    return [
        (int(i), int(j))
        for i, j in zip(row_ind, col_ind)
        if j < m
    ]


def assign_greedy(C):
    """
    Greedy assignment baseline.

    Selects the lowest cost feasible
    vehicle-request pair iteratively.
    """

    n, m = C.shape

    pairs = []

    used_vehicle = set()
    used_request = set()


    while (
        len(used_vehicle) < n
        and len(used_request) < m
    ):

        best_cost = float("inf")
        best_pair = None


        for i in range(n):

            if i in used_vehicle:
                continue


            for j in range(m):

                if j in used_request:
                    continue


                if (
                    np.isfinite(C[i,j])
                    and C[i,j] < best_cost
                ):

                    best_cost = C[i,j]
                    best_pair = (i,j)



        if best_pair is None:
            break



        i,j = best_pair


        pairs.append(
            (i,j)
        )


        used_vehicle.add(i)

        used_request.add(j)



    return pairs


def assign_mcmf(C):
    """Maximize feasible assignments, then minimize their total cost.

    Integer edge weights preserve the finite float costs in C exactly.
    """
    C = np.asarray(C, dtype=float)
    if C.ndim != 2:
        raise ValueError("C must be a two-dimensional cost matrix.")

    n, m = C.shape
    if n == 0 or m == 0:
        return []

    # Express each feasible cost as an exact fraction.
    ratios = {}
    for i in range(n):
        for j in range(m):
            cost = float(C[i, j])
            if math.isfinite(cost):
                ratios[(i, j)] = cost.as_integer_ratio()

    if not ratios:
        return []

    # Binary-float denominators are powers of two, so the largest
    # denominator is divisible by every smaller denominator.
    common_denominator = max(
        denominator for _, denominator in ratios.values()
    )

    flow_graph = nx.DiGraph()
    source = "source"
    sink = "sink"

    # Each buggy can receive at most one request.
    for i in range(n):
        flow_graph.add_edge(
            source, f"v{i}", capacity=1, weight=0
        )

    # Use the same exact scale for every feasible assignment cost.
    for (i, j), (numerator, denominator) in ratios.items():
        integer_cost = numerator * (
            common_denominator // denominator
        )
        flow_graph.add_edge(
            f"v{i}",
            f"r{j}",
            capacity=1,
            weight=integer_cost,
        )

    # Each request can receive at most one buggy.
    for j in range(m):
        flow_graph.add_edge(
            f"r{j}", sink, capacity=1, weight=0
        )

    try:
        logger.debug("[MCMF] starting solver")
        flow = nx.max_flow_min_cost(flow_graph, source, sink)
        logger.debug("[MCMF] solver finished")
    except Exception as e:
        raise RuntimeError(f"MCMF solver failed: {e}") from e

    pairs = [
        (i, j)
        for i, j in ratios
        if flow.get(f"v{i}", {}).get(f"r{j}", 0) > 0
    ]

    logger.debug(
        f"[MCMF DEBUG] pairs={len(pairs)}, "
        f"vehicles={n}, requests={m}"
    )
    return pairs


def assign_auction(C, epsilon=1e-6, max_bids=200000):
    """Approximate auction with unmatched options and a bid limit.

    epsilon is measured after costs are normalized.
    """
    C = np.asarray(C, dtype=float)
    if C.ndim != 2 or np.isnan(C).any() or np.isneginf(C).any():
        raise ValueError("C must be a 2D matrix of finite costs or +inf.")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite.")
    if isinstance(max_bids, bool) or not isinstance(max_bids, int) or max_bids < 1:
        raise ValueError("max_bids must be a positive integer.")

    n, m = C.shape
    feasible = np.isfinite(C)
    if n == 0 or m == 0 or not feasible.any():
        return []

    # Add dummy rows and columns so leaving work unmatched is possible.
    scale = max(1.0, float(np.max(np.abs(C[feasible]))))
    size = n + m
    costs = np.zeros((size, size))
    costs[:n, :m] = C / scale
    costs[:n, m:] = 2.0 * min(n, m) + 2.0

    prices = np.zeros(size)
    target_epsilon = min(float(epsilon), 1.0 / (4.0 * size))
    bid_epsilon = 0.25
    bids = 0

    # Start with larger bids, then refine them while retaining prices.
    while True:
        owners = np.full(size, -1, dtype=int)
        assigned = np.full(size, -1, dtype=int)
        free = deque(range(size))

        while free:
            if bids >= max_bids:
                raise RuntimeError(
                    f"Auction did not converge within {max_bids} bids."
                )
            bids += 1
            i = free.popleft()

            values = -costs[i] - prices
            j = int(np.argmax(values))
            best_value = float(values[j])
            values[j] = -np.inf
            second_value = float(np.max(values))

            increment = best_value - second_value + bid_epsilon
            new_price = prices[j] + increment
            if not np.isfinite(new_price) or new_price <= prices[j]:
                raise RuntimeError("Auction price precision exhausted.")
            prices[j] = new_price

            old_owner = int(owners[j])
            owners[j] = i
            assigned[i] = j
            if old_owner != -1:
                assigned[old_owner] = -1
                free.append(old_owner)

        if bid_epsilon <= target_epsilon:
            break
        bid_epsilon = max(target_epsilon, bid_epsilon / 5.0)

    # Only return real vehicle-request pairs; discard dummy assignments.
    return [
        (i, int(j))
        for i, j in enumerate(assigned[:n])
        if 0 <= j < m and feasible[i, j]
    ]


def assign_random(C, rng=None):
    if rng is None:
        raise ValueError(
            "RNG must be provided for reproducible benchmarking"
        )

    n, m = C.shape
    feasible = []

    for i in range(n):
        for j in range(m):
            if np.isfinite(C[i, j]):
                feasible.append((i, j))

    rng.shuffle(feasible)

    result = []
    used_i = set()
    used_j = set()

    for i, j in feasible:
        if i not in used_i and j not in used_j:
            result.append((i, j))
            used_i.add(i)
            used_j.add(j)

    return result


def assign_round_robin(C, start_index=0, vehicle_ids=None):
    """Assign requests in order, rotating through feasible vehicles.

    With vehicle_ids, remember the next buggy ID between dispatches.
    Without vehicle_ids, use a local rotation for standalone comparisons.
    Returned row indices always refer to the original cost matrix.
    """
    global rr_counter

    n, m = C.shape

    if vehicle_ids is not None:
        vehicle_ids = list(vehicle_ids)

        if len(vehicle_ids) != n or len(set(vehicle_ids)) != n:
            raise ValueError(
                "vehicle_ids must contain one unique ID per matrix row."
            )

    if n == 0 or m == 0:
        return []

    row_order = list(range(n))

    if vehicle_ids is None:
        pointer = start_index % n

    else:
        row_order.sort(key=lambda row: vehicle_ids[row])

        pointer = next(
            (
                position
                for position, row in enumerate(row_order)
                if vehicle_ids[row] >= rr_counter
            ),
            0,
        )

    pairs = []
    used = set()

    for j in range(m):
        if len(used) == n:
            break

        for _ in range(n):
            i = row_order[pointer]
            pointer = (pointer + 1) % n

            if i not in used and math.isfinite(C[i, j]):
                pairs.append((i, j))
                used.add(i)
                break

    if vehicle_ids is not None and pairs:
        last_row = pairs[-1][0]
        rr_counter = vehicle_ids[last_row] + 1

    return pairs


def assign_greedy_minmax(C):
    """Maximize assignments, then minimize their highest cost.

    This is an exact bottleneck solver for the current cost matrix.
    The existing function name is kept for compatibility.
    """
    n, m = C.shape

    feasible = [
        [
            (j, float(C[i, j]))
            for j in range(m)
            if math.isfinite(C[i, j])
        ]
        for i in range(n)
    ]
    limits = sorted({
        cost for row in feasible for _, cost in row
    })

    if not limits:
        return []

    def matching_at(limit):
        request_owner = [-1] * m

        def assign_vehicle(i, seen_requests):
            for j, cost in feasible[i]:
                if cost > limit or j in seen_requests:
                    continue

                seen_requests.add(j)
                previous = request_owner[j]

                if previous == -1 or assign_vehicle(
                    previous, seen_requests
                ):
                    request_owner[j] = i
                    return True

            return False

        for i in range(n):
            assign_vehicle(i, set())

        return sorted(
            (i, j)
            for j, i in enumerate(request_owner)
            if i != -1
        )

    target_count = len(matching_at(limits[-1]))
    low, high = 0, len(limits) - 1

    while low < high:
        middle = (low + high) // 2

        if len(matching_at(limits[middle])) == target_count:
            high = middle
        else:
            low = middle + 1

    return matching_at(limits[low])


def assign_simulated_annealing(
    C,
    max_iter=3000,
    T=1.0,
    alpha=0.99,
    rng=None,
):
    """Maximize feasible assignments, then search for a lower total cost.

    Returns (vehicle_row, request_column) pairs.
    Non-finite costs mark unavailable assignments.
    Cost optimization is heuristic; a global minimum is not guaranteed.
    T uses the same units as the assignment costs.
    """
    if rng is None:
        raise ValueError(
            "RNG must be provided for reproducible benchmarking."
        )

    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, int)
        or max_iter < 0
    ):
        raise ValueError("max_iter must be a non-negative integer.")

    temperature = float(T)
    cooling = float(alpha)

    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("T must be finite and positive.")

    if not math.isfinite(cooling) or not 0.0 < cooling < 1.0:
        raise ValueError("alpha must be finite and between 0 and 1.")

    n, m = C.shape

    costs = {}
    for i in range(n):
        for j in range(m):
            cost = float(C[i, j])
            if math.isfinite(cost):
                costs[i, j] = cost

    feasible = list(costs)

    if not feasible:
        return []

    # One vehicle or one request: solve directly.
    if min(n, m) == 1:
        return [min(feasible, key=lambda pair: costs[pair])]

    # Build a randomized starting matching with maximum pair count.
    rng.shuffle(feasible)

    neighbours = [[] for _ in range(n)]
    for i, j in feasible:
        neighbours[i].append(j)

    request_owner = [-1] * m

    def augment(i, seen_requests):
        for j in neighbours[i]:
            if j in seen_requests:
                continue

            seen_requests.add(j)
            previous = request_owner[j]

            if previous == -1 or augment(previous, seen_requests):
                request_owner[j] = i
                return True

        return False

    vehicle_order = list(range(n))
    rng.shuffle(vehicle_order)

    for i in vehicle_order:
        augment(i, set())

    current = [
        (i, j)
        for j, i in enumerate(request_owner)
        if i != -1
    ]

    def objective(pairs):
        return math.fsum(costs[pair] for pair in pairs)

    current_cost = objective(current)
    best = current[:]
    best_cost = current_cost
    pair_count = len(current)

    # Every move preserves the number of assignments.
    moves = []

    if pair_count >= 2:
        moves.append("cycle")

    if pair_count < m:
        moves.append("request")

    if pair_count < n:
        moves.append("vehicle")

    for _ in range(max_iter):
        move = rng.choice(moves)

        count = rng.randint(
            2 if move == "cycle" else 1,
            pair_count,
        )

        selected = rng.sample(range(pair_count), count)
        candidate = current[:]

        if move == "vehicle":
            # Introduce an unused vehicle and rearrange a chain of pairs.
            used = {i for i, _ in current}

            carry = rng.choice([
                i for i in range(n)
                if i not in used
            ])

            for index in selected:
                i, j = candidate[index]
                candidate[index] = (carry, j)
                carry = i

        else:
            if move == "cycle":
                # Rotate requests among two or more assigned vehicles.
                carry = current[selected[-1]][1]

            else:
                # Introduce an unused request into a chain of pairs.
                used = {j for _, j in current}

                carry = rng.choice([
                    j for j in range(m)
                    if j not in used
                ])

            for index in selected:
                i, j = candidate[index]
                candidate[index] = (i, carry)
                carry = j

        # Reject moves containing an unavailable vehicle-request pair.
        if all(pair in costs for pair in candidate):
            candidate_cost = objective(candidate)
            delta = candidate_cost - current_cost

            if delta <= 0.0 or (
                temperature > 0.0
                and rng.random() < math.exp(-delta / temperature)
            ):
                current = candidate
                current_cost = candidate_cost

                if current_cost < best_cost:
                    best = current[:]
                    best_cost = current_cost

        # Cool after every attempted move, including rejected moves.
        temperature *= cooling

    return sorted(best)
ALGORITHMS = {
    "hungarian": assign_hungarian,
    "mcmf": assign_mcmf,
    "auction": assign_auction,
    "greedy": assign_greedy,
    "random": assign_random,
    "roundrobin": assign_round_robin,
    "greedy_minmax": assign_greedy_minmax,
    "annealing": assign_simulated_annealing,
}
