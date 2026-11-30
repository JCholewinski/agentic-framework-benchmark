from collections import Counter

cnt = Counter(map(int, input().split()))
ok = any(cnt[x] >= 3 and any(cnt[y] >= 2 for y in cnt if y != x) for x in cnt)
print("Yes" if ok else "No")
