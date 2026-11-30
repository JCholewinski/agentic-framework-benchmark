# Kontrola limitu czasu, NIE rozwiązanie wzorcowe: BFS po wszystkich stanach (pozycja A, pozycja B).
# Poprawny z definicji, ale O(N^2) stanów: zalicza małe testy, na dużych ma przekroczyć limit czasu.
import sys
from collections import deque

def main():
    data = sys.stdin.buffer.read().split()
    n, m, s, t = int(data[0]), int(data[1]), int(data[2]), int(data[3])
    adj = [[] for _ in range(n + 1)]
    for i in range(m):
        u, v = int(data[4 + 2 * i]), int(data[5 + 2 * i])
        adj[u].append(v)
        adj[v].append(u)
    start, goal = (s, t), (t, s)
    dist = {start: 0}
    q = deque([start])
    while q:
        a, b = q.popleft()
        if (a, b) == goal:
            print(dist[a, b])
            return
        dd = dist[a, b] + 1
        for na in adj[a]:
            if na != b and (na, b) not in dist:
                dist[na, b] = dd
                q.append((na, b))
        for nb in adj[b]:
            if nb != a and (a, nb) not in dist:
                dist[a, nb] = dd
                q.append((a, nb))
    print(-1)

main()
