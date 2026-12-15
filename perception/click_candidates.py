"""Visible-object click proposals, with bounded spatial coverage."""
import numpy as np
from collections import deque

def click_candidates(frame, limit=16):
    if limit < 1:
        raise ValueError("positive click budget required")
    arr = np.asarray(frame)
    if arr.ndim == 3:
        arr = arr[-1]
    if arr.ndim != 2 or not arr.size:
        raise ValueError("expected a visible grid")
    h, w = arr.shape
    colors, counts = np.unique(arr, return_counts=True)
    background = colors[int(np.argmax(counts))]
    seen = set()
    objects = []
    for y in range(h):
        for x in range(w):
            if (y, x) in seen or arr[y, x] == background:
                continue
            color = arr[y, x]
            queue = deque([(y, x)])
            seen.add((y,x))
            pixels = []
            while queue:
                r,c = queue.popleft()
                pixels.append((r,c))
                for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)):
                    nr,nc = r+dr,c+dc
                    if 0 <= nr < h and 0 <= nc < w and (nr,nc) not in seen and arr[nr,nc] == color:
                        seen.add((nr,nc))
                        queue.append((nr,nc))
            cy = sum(r for r,c in pixels)/len(pixels)
            cx = sum(c for r,c in pixels)/len(pixels)
            r,c = min(pixels,key=lambda p: ((p[0]-cy)**2+(p[1]-cx)**2,p))
            objects.append((len(pixels),c,r))
    # Reserve at least half the budget for spatial probes.
    candidates = [(x,y) for _,x,y in sorted(objects)[:max(1,limit//2)]]
    side = max(1,int(limit**.5))
    candidates.extend((round(x*(w-1)/max(1,side-1)),round(y*(h-1)/max(1,side-1)))
                      for y in range(side) for x in range(side))
    return list(dict.fromkeys(candidates))[:limit]
