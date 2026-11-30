n, d = map(int, input().split())
snakes = [tuple(map(int, input().split())) for _ in range(n)]
for k in range(1, d + 1):
    print(max(t * (length + k) for t, length in snakes))
