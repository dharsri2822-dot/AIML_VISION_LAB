from collections import deque
import heapq

UNIT1_DATA = {
    "title": "UNIT - I: Problem Solving",
    "description": "AI agents, uninformed search (BFS, DFS), heuristic search (A*, Memory-bounded A*), and constraint satisfaction.",
    "algorithms": [
        {
            "id": "bfs_dfs",
            "name": "Uninformed Search (BFS & DFS) - Exp 1",
            "theory": "BFS explores level-by-level using a Queue (guarantees shortest path). DFS explores deep branches first using a Stack.",
            "steps": ["Initialize Start & Goal", "Push to Queue/Stack", "Expand Neighbors", "Trace Path"],
            "pros": ["BFS guarantees shortest path", "DFS uses low memory"],
            "cons": ["High complexity on large grids", "No heuristic guidance"]
        },
        {
            "id": "astar",
            "name": "Heuristic Search (A* Search) - Exp 2",
            "theory": "A* uses f(n) = g(n) + h(n) combining actual path cost and heuristic distance—used in surgical needle path planning.",
            "steps": ["Compute Heuristic h(n)", "Evaluate f(n) = g(n) + h(n)", "Pop Lowest f(n)", "Reconstruct Optimal Path"],
            "pros": ["Optimal & complete", "Explores fewer nodes than BFS"],
            "cons": ["Memory intensive on large maps"]
        }
    ]
}

def run_search(algo: str):
    grid_size = 8
    start, goal = (0, 0), (7, 7)
    obstacles = {(2, 2), (2, 3), (2, 4), (4, 4), (5, 4), (5, 2)}

    def neighbors(node):
        r, c = node
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < grid_size and 0 <= nc < grid_size and (nr, nc) not in obstacles:
                yield (nr, nc)

    visited = []
    came_from = {start: None}

    if algo == "bfs_dfs":
        queue = deque([start])
        while queue:
            curr = queue.popleft()
            visited.append(curr)
            if curr == goal:
                break
            for nxt in neighbors(curr):
                if nxt not in came_from:
                    came_from[nxt] = curr
                    queue.append(nxt)
    else:
        pq = [(0, start)]
        g_score = {start: 0}
        while pq:
            _, curr = heapq.heappop(pq)
            visited.append(curr)
            if curr == goal:
                break
            for nxt in neighbors(curr):
                tg = g_score[curr] + 1
                if tg < g_score.get(nxt, float('inf')):
                    came_from[nxt] = curr
                    g_score[nxt] = tg
                    h = abs(goal[0] - nxt[0]) + abs(goal[1] - nxt[1])
                    heapq.heappush(pq, (tg + h, nxt))

    path = []
    curr = goal
    while curr:
        path.append(curr)
        curr = came_from.get(curr)
    path.reverse()

    return {
        "algorithm": algo,
        "nodes_explored": len(visited),
        "path_length": len(path),
        "visited_order": visited,
        "optimal_path": path
    }
from collections import deque
import heapq
import random

UNIT1_DATA = {
    "title": "UNIT - I: Problem Solving",
    "description": "Introduction to AI, AI Applications, Problem-Solving Agents, Uninformed & Heuristic Search, Local Search, Adversarial Search, and CSP.",
    "algorithms": [
        {
            "id": "intro_ai",
            "name": "1. Introduction to AI & AI Applications",
            "theory": "Artificial Intelligence (AI) enables machines to mimic human intelligence—reasoning, learning, perception, and decision-making. In Biomedical Engineering, AI powers medical imaging diagnostics, drug discovery, robotic surgery, and patient monitoring.",
            "steps": ["Sense Environment (Sensors/Scans)", "Knowledge Representation", "Reasoning & Inference", "Actuate Clinical Decision"],
            "pros": ["24/7 rapid diagnostic support", "Handles massive multimodal medical data"],
            "cons": ["Requires high-quality labeled clinical data", "Black-box interpretability challenges"]
        },
        {
            "id": "agents",
            "name": "2. Problem-Solving Agents",
            "theory": "A goal-based intelligent agent formulates goals and searches for a sequence of actions that leads from an initial state to a desired goal state using PEAS (Performance, Environment, Actuators, Sensors).",
            "steps": ["Goal Formulation", "Problem Formulation (States & Actions)", "Search Execution", "Action Execution"],
            "pros": ["Structured approach to complex tasks", "Clear state-space modeling"],
            "cons": ["Assumes static and fully observable environments in basic form"]
        },
        {
            "id": "uninformed_search",
            "name": "3. Search Algorithms & Uninformed Search (BFS, DFS)",
            "theory": "Uninformed (blind) search strategies have no domain knowledge beyond the problem definition. Breadth-First Search (BFS) explores shallowest nodes first via a Queue; Depth-First Search (DFS) explores deepest nodes first via a Stack.",
            "steps": ["Initialize Root State", "Expand Frontier (FIFO Queue / LIFO Stack)", "Check Goal Test", "Backtrack Path"],
            "pros": ["BFS is complete and optimal for uniform step costs", "DFS requires minimal memory O(bm)"],
            "cons": ["Exponential time complexity O(b^d)", "Explores many irrelevant states"]
        },
        {
            "id": "heuristic_search",
            "name": "4. Heuristic Search Strategies (Greedy & A*)",
            "theory": "Informed search uses a domain-specific heuristic function h(n) estimating cost to the goal. A* Search minimizes f(n) = g(n) + h(n), guaranteeing optimality when h(n) is admissible (never overestimates).",
            "steps": ["Calculate Path Cost g(n)", "Estimate Heuristic h(n)", "Select Minimum f(n) = g(n) + h(n)", "Reconstruct Optimal Path"],
            "pros": ["Drastically reduces explored nodes", "Optimal and complete with admissible heuristics"],
            "cons": ["High memory usage (solved by IDA* / SMA*)"]
        },
        {
            "id": "local_search",
            "name": "5. Local Search & Optimization (Hill Climbing, Simulated Annealing)",
            "theory": "Local search operates using a single current state and moves to neighboring states to optimize an objective function—ideal when the path doesn't matter, only the final optimal configuration (e.g., radiotherapy dose optimization).",
            "steps": ["Generate Initial State", "Evaluate Objective / Fitness Function", "Move to Better Neighbor (or Probabilistic Jump)", "Converge to Optimum"],
            "pros": ["Uses constant O(1) memory", "Finds reasonable solutions in massive continuous spaces"],
            "cons": ["Can get stuck in local maxima, ridges, or plateaus"]
        },
        {
            "id": "adversarial_search",
            "name": "6. Adversarial Search (Minimax & Alpha-Beta Pruning)",
            "theory": "Used in competitive multi-agent environments (games/resource conflict) where two agents have opposing goals (MAX tries to maximize score, MIN tries to minimize it). Alpha-Beta pruning eliminates branches that cannot influence the final decision.",
            "steps": ["Generate Game/Decision Tree", "Compute Utility at Terminal Nodes", "Propagate Minimax Values Upward", "Prune Irrelevant Branches (Alpha-Beta)"],
            "pros": ["Optimal decision making against an optimal opponent", "Alpha-Beta doubles searchable depth"],
            "cons": ["Exponential branching factor in complex domains"]
        },
        {
            "id": "csp",
            "name": "7. Constraint Satisfaction Problems (CSP)",
            "theory": "A CSP defines a problem via Variables X, Domains D, and Constraints C (e.g., hospital shift scheduling or operating room allocation). Solved using Backtracking search, Forward Checking, and Arc Consistency (AC-3).",
            "steps": ["Define Variables & Domains", "Specify Hard/Soft Constraints", "Apply Arc Consistency / Forward Checking", "Backtrack Until Valid Assignment"],
            "pros": ["Eliminates large invalid search subspaces early", "General-purpose declarative framework"],
            "cons": ["NP-complete in worst-case scenarios"]
        }
    ]
}

def run_search(algo: str):
    grid_size = 8
    start, goal = (0, 0), (7, 7)
    obstacles = {(2, 2), (2, 3), (2, 4), (4, 4), (5, 4), (5, 2)}

    def neighbors(node):
        r, c = node
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < grid_size and 0 <= nc < grid_size and (nr, nc) not in obstacles:
                yield (nr, nc)

    visited = []
    came_from = {start: None}

    if algo in ["uninformed_search", "bfs_dfs", "intro_ai", "agents"]:
        queue = deque([start])
        while queue:
            curr = queue.popleft()
            visited.append(curr)
            if curr == goal:
                break
            for nxt in neighbors(curr):
                if nxt not in came_from:
                    came_from[nxt] = curr
                    queue.append(nxt)
    else:
        pq = [(0, start)]
        g_score = {start: 0}
        while pq:
            _, curr = heapq.heappop(pq)
            visited.append(curr)
            if curr == goal:
                break
            for nxt in neighbors(curr):
                tg = g_score[curr] + 1
                if tg < g_score.get(nxt, float('inf')):
                    came_from[nxt] = curr
                    g_score[nxt] = tg
                    h = abs(goal[0] - nxt[0]) + abs(goal[1] - nxt[1])
                    heapq.heappush(pq, (tg + h, nxt))

    path = []
    curr = goal
    while curr:
        path.append(curr)
        curr = came_from.get(curr)
    path.reverse()

    return {
        "algorithm": algo,
        "nodes_explored": len(visited),
        "path_length": len(path),
        "visited_order": visited,
        "optimal_path": path
    }

