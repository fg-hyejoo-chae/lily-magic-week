import sys, numpy as np
from PIL import Image, ImageFilter
from collections import deque
src, prefix, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
modes = dict(kv.split('=') for kv in sys.argv[4:])
im = Image.open(src).convert('RGB'); a = np.asarray(im).astype(np.float32)
H, W = a.shape[:2]
mn = a.min(axis=2)
light = mn > 205            # pixels that may be background / glow
# flood from border through light pixels
bg = np.zeros((H, W), bool)
q = deque()
for x in range(W):
    for y in (0, H-1):
        if light[y, x] and not bg[y, x]: bg[y, x] = True; q.append((y, x))
for y in range(H):
    for x in (0, W-1):
        if light[y, x] and not bg[y, x]: bg[y, x] = True; q.append((y, x))
while q:
    y, x = q.popleft()
    for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
        ny, nx = y+dy, x+dx
        if 0 <= ny < H and 0 <= nx < W and light[ny, nx] and not bg[ny, nx]:
            bg[ny, nx] = True; q.append((ny, nx))
# widen the unmix zone by 2px so antialiased edges get soft alpha
bgi = Image.fromarray((bg*255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))
zone = np.asarray(bgi) > 0
alpha = np.ones((H, W), np.float32)
au = 1 - mn/255.0                       # unmix against white
au = np.clip((au - 0.02) / 0.98, 0, 1)
alpha[bg] = au[bg]
edge = zone & ~bg
alpha[edge] = np.clip(au[edge]*2.2, 0, 1)
rgb = a.copy()
m = (alpha > 0.003) & (alpha < 1)
rgb[m] = np.clip((a[m] - (1-alpha[m])[:, None]*255) / alpha[m][:, None], 0, 255)
out = np.dstack([rgb, alpha*255]).astype(np.uint8)
# components on dilated mask
solid = alpha > 0.08
d = np.asarray(Image.fromarray((solid*255).astype(np.uint8)).filter(ImageFilter.MaxFilter(31))) > 0
lab = np.zeros((H, W), np.int32); n = 0; boxes = []
for y0 in range(0, H, 4):
    for x0 in range(0, W, 4):
        if d[y0, x0] and lab[y0, x0] == 0:
            n += 1; lab[y0, x0] = n; q = deque([(y0, x0)]); ys=[y0,y0]; xs=[x0,x0]; cnt=0
            while q:
                y, x = q.popleft(); cnt += 1
                if y<ys[0]: ys[0]=y
                if y>ys[1]: ys[1]=y
                if x<xs[0]: xs[0]=x
                if x>xs[1]: xs[1]=x
                for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                    ny, nx = y+dy, x+dx
                    if 0 <= ny < H and 0 <= nx < W and d[ny, nx] and lab[ny, nx] == 0:
                        lab[ny, nx] = n; q.append((ny, nx))
            boxes.append((n, ys[0], ys[1], xs[0], xs[1], cnt))
boxes = [b for b in boxes if b[5] > 20000]
# sort into rows then columns
boxes.sort(key=lambda b: (b[1]+b[2])/2)
rows = []; 
for b in boxes:
    cy = (b[1]+b[2])/2
    if rows and abs(cy - rows[-1][0]) < 250: rows[-1][1].append(b)
    else: rows.append([cy, [b]])
i = 0
for _, r in rows:
    r.sort(key=lambda b: b[3])
    for b in r:
        i += 1
        n, y1, y2, x1, x2, cnt = b
        sub = out[y1:y2+1, x1:x2+1].copy()
        sub[..., 3][lab[y1:y2+1, x1:x2+1] != n] = 0
        o = a[y1:y2+1, x1:x2+1]; om = o.min(axis=2); hh, ww = om.shape
        mode = modes.get(str(i))
        wth = 249
        if mode and '@' in mode: mode, wth = mode.split('@')[0], int(mode.split('@')[1])
        def flood(passable, seeds):
            seen = np.zeros((hh, ww), bool); q = deque()
            for (y, x) in seeds:
                if passable[y, x] and not seen[y, x]: seen[y, x] = True; q.append((y, x))
            while q:
                y, x = q.popleft()
                for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                    ny, nx = y+dy, x+dx
                    if 0 <= ny < hh and 0 <= nx < ww and passable[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; q.append((ny, nx))
            return seen
        border = [(y, x) for y in range(hh) for x in (0, ww-1)] + [(y, x) for x in range(ww) for y in (0, hh-1)]
        if mode == 'fill':
            outside = flood(om >= 240, border)
            inside = ~outside
            sub[..., :3][inside] = o[inside].astype(np.uint8); sub[..., 3][inside] = 255
        elif mode in ('holes', 'holestop'):
            white = om >= wth
            outside = flood(white, border)
            cand = white & ~outside
            # label enclosed white comps, drop small ones
            seen = np.zeros((hh, ww), bool)
            for yy in range(hh):
                for xx in range(ww):
                    if cand[yy, xx] and not seen[yy, xx]:
                        comp = flood(cand, [(yy, xx)]); seen |= comp
                        if comp.sum() > 250 and (mode == 'holes' or np.where(comp)[0].mean() < 0.3*hh):
                            grow = np.asarray(Image.fromarray((comp*255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 0
                            grow &= om > 200
                            al = np.clip((1 - om/255.0) * 2.2, 0, 1)
                            sub[..., 3][grow] = (al[grow]*255).astype(np.uint8)
        elif mode == 'neon':
            lightm = om > 205
            outside = flood(lightm, border)
            cand = lightm & ~outside
            seen = np.zeros((hh, ww), bool)
            for yy in range(0, hh, 2):
                for xx in range(0, ww, 2):
                    if cand[yy, xx] and not seen[yy, xx]:
                        comp = flood(cand, [(yy, xx)]); seen |= comp
                        core = np.asarray(Image.fromarray((comp*255).astype(np.uint8)).filter(ImageFilter.MinFilter(25))) > 0
                        if core.any():
                            alu = np.clip(1 - om/255.0, 0.004, 1)
                            col = np.clip((o - (1-alu)[..., None]*255) / alu[..., None], 0, 255)
                            sub[..., :3][comp] = col[comp].astype(np.uint8)
                            sub[..., 3][comp] = (np.clip(1 - om/255.0, 0, 1)[comp]*255).astype(np.uint8)
        ys, xs = np.where(sub[..., 3] > 8)
        sub = sub[ys.min():ys.max()+1, xs.min():xs.max()+1]
        Image.fromarray(sub, 'RGBA').save(f'{outdir}/{prefix}_{i}.png')
        print(prefix, i, sub.shape[1], sub.shape[0])
