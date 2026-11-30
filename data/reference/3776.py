class Solution:
    def minCost(self, nums: List[int]) -> int:
        # Stan: element z poprzednich kroków (indeks j) + reszta tablicy od indeksu i (i = 1, 3, 5, ...).
        n = len(nums)
        nxt = None
        for i in reversed(range(1, n + 1, 2)):
            cur = [0] * i
            for j in range(i):
                if i == n:
                    cur[j] = nums[j]
                elif i == n - 1:
                    cur[j] = max(nums[j], nums[i])
                else:
                    a, b, c = nums[j], nums[i], nums[i + 1]
                    cur[j] = min(max(b, c) + nxt[j], max(a, b) + nxt[i + 1], max(a, c) + nxt[i])
            nxt = cur
        return nxt[0]
