# Procedural textures (numpy, no downloads, no AI): oak table (colour / normal / roughness), brushed steel, cloth weave, glaze pits.
#   uvx --with numpy --with pillow python make_textures.py      -> build/tex/*.jpg
import numpy as np
from PIL import Image
rng = np.random.default_rng(7)
def up(a, shape):   # smooth (bicubic) upsample of a random grid = value noise
    return np.asarray(Image.fromarray(a.astype(np.float32), 'F').resize((shape[1], shape[0]), Image.BICUBIC))
def noise(shape, cy, cx): return up(rng.random((cy + 3, cx + 3)), shape)
def fbm(shape, cy, cx, oct=4, gain=0.5):
    out = np.zeros(shape, np.float32); a = 1.0; tot = 0
    for _ in range(oct): out += a * noise(shape, cy, cx); tot += a; a *= gain; cy *= 2; cx *= 2
    return out / tot
def save(name, a, q=93): Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(f'tex/{name}', quality=q, subsampling=0)
def normal_from_height(h, strength):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
    n = np.stack([-gx, -gy, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); return (n * 0.5 + 0.5) * 255

# ---------- oak: 4096 x 2720 px = 1.27 m x 0.84 m (0.31 mm per pixel), five boards along x
W, H = 4096, 2720; MX, MY = 1.27, 0.843; NB = 5
col = np.zeros((H, W, 3), np.float32); hgt = np.zeros((H, W), np.float32); rgh = np.zeros((H, W), np.float32)
bh = H // NB
light = np.array([218, 172, 140], np.float32); dark = np.array([126, 72, 46], np.float32); pore_c = np.array([104, 66, 46], np.float32)
for b in range(NB):
    y0 = b * bh; y1 = H if b == NB - 1 else y0 + bh; h = y1 - y0; shape = (h, W)
    u = np.linspace(0, MX, W, dtype=np.float32)[None, :].repeat(h, 0); v = np.linspace(0, MY / NB, h, dtype=np.float32)[:, None].repeat(W, 1)
    flat = rng.random() < 0.65
    # the board is a slice of a trunk: rings are circles around an axis that runs almost along the board, a few cm below it and slightly tilted
    a1 = np.radians(rng.uniform(-1.6, 1.6)); a2 = np.radians(rng.uniform(0.8, 2.6)) * rng.choice([-1, 1])
    cv = rng.uniform(0.2, 0.8) * MY / NB; d0 = rng.uniform(0.012, 0.035) if flat else rng.uniform(0.12, 0.25); u0 = rng.uniform(0, MX)
    warp = (fbm(shape, 3, 14, 3) - 0.5) * 0.010 + (fbm(shape, 10, 60, 2) - 0.5) * 0.0018
    r = np.hypot(v - cv + (u - u0) * np.tan(a1) + warp, d0 + (u - u0) * np.tan(a2) + warp * 0.6)
    ringw = 0.0030 + 0.0026 * fbm(shape, 1, 3, 2)                       # 3 - 5.6 mm per year, varying slowly
    ph = (r / ringw) % 1.0
    late = np.clip((ph - 0.55) / 0.45, 0, 1) ** 2.2 * (1 - np.clip((ph - 0.965) / 0.035, 0, 1))   # dark latewood band ending in a sharp line
    late *= 0.75 + 0.5 * fbm(shape, 6, 90, 2)
    fibre = fbm(shape, h // 2, 48, 3)                                    # long streaks along the board
    fine = noise(shape, h, 220)                                         # very fine fibre
    pores = (noise(shape, h, 300) > 0.80) & (ph < 0.45)                 # open pores sit in the earlywood: short dark dashes
    pores = pores.astype(np.float32) * (0.5 + 0.5 * noise(shape, h // 3, 500))
    tone = rng.uniform(0.93, 1.05); hue = rng.uniform(-3, 4)
    k = np.clip(late * 0.95 + (fibre - 0.5) * 0.34 + (fine - 0.5) * 0.14, 0, 1)[..., None]
    c = (light * (1 - k) + dark * k) * tone; c = c * (1 - 0.42 * pores[..., None]) + pore_c * 0.42 * pores[..., None]
    c *= (0.93 + 0.14 * fbm(shape, 2, 5, 3))[..., None]                 # slow blotchy colour drift
    c[..., 0] += hue; c[..., 2] -= hue
    if not flat:                                                        # quarter-sawn: pale ray flecks across the grain
        ray = ((noise(shape, h // 14, 1100) > 0.84) & (noise(shape, 30, 40) > 0.45)).astype(np.float32); c += ray[..., None] * 7
    seam = np.minimum(np.arange(h), h - 1 - np.arange(h))[:, None].astype(np.float32)   # px from the board edge
    sm = np.clip(seam / 3.0, 0, 1); c *= (0.55 + 0.45 * sm)[..., None]
    col[y0:y1] = c
    hgt[y0:y1] = late * 0.5 - pores * 1.0 - (1 - sm) * 2.5 + (fine - 0.5) * 0.25
    rgh[y0:y1] = 0.46 - 0.10 * late + 0.22 * pores + (fibre - 0.5) * 0.10 + (1 - sm) * 0.2
# fine scratches and wear, across all boards (roughness + a hair of height), plus a slow polish variation
scr = np.zeros((H, W), np.float32)
from PIL import ImageDraw
im = Image.new('F', (W, H), 0); dr = ImageDraw.Draw(im)
for i in range(260):
    x, y = rng.uniform(0, W), rng.uniform(0, H); ang = rng.normal(0, 0.5) + (np.pi / 2 if rng.random() < 0.25 else 0); L = rng.uniform(40, 420)
    dr.line([x, y, x + np.cos(ang) * L, y + np.sin(ang) * L], fill=float(rng.uniform(0.3, 1.0)), width=1)
scr = np.asarray(im)
rgh += scr * 0.16 + (fbm((H, W), 4, 6, 3) - 0.5) * 0.16; hgt -= scr * 0.5
save('oak_col.jpg', col); save('oak_nrm.jpg', normal_from_height(hgt, 0.55), 95)
save('oak_rgh.jpg', np.stack([np.zeros_like(rgh), np.clip(rgh, 0.18, 0.9) * 255, np.zeros_like(rgh)], -1))
# ---------- brushed steel (tiles): fine grooves along u, soft wear blotches. G = roughness; normal tilts across the grooves
S = 1024; g = fbm((S, S), 512, 3, 2) * 0.6 + noise((S, S), 1024, 6) * 0.4; blot = fbm((S, S), 4, 4, 3)
r = 0.16 + (g - 0.5) * 0.20 + (blot - 0.5) * 0.10
save('steel_rgh.jpg', np.stack([np.zeros_like(r), np.clip(r, 0.05, 0.6) * 255, np.zeros_like(r)], -1)); save('steel_nrm.jpg', normal_from_height(g, 0.35), 95)
# ---------- cloth weave (tiles): plain weave bumps
yy, xx = np.mgrid[0:256, 0:256].astype(np.float32); wv = np.sin(xx * np.pi / 4) * np.cos(yy * np.pi / 4) + 0.4 * (noise((256, 256), 64, 64) - 0.5)
save('cloth_nrm.jpg', normal_from_height(wv, 0.9), 95)
# ---------- stoneware glaze (tiles): small pits and a soft orange-peel
P = 1024; pit = np.zeros((P, P), np.float32); im = Image.new('F', (P, P), 0); dr = ImageDraw.Draw(im)
for i in range(520):
    x, y, rr = rng.uniform(0, P), rng.uniform(0, P), rng.uniform(1.0, 4.5); dr.ellipse([x - rr, y - rr, x + rr, y + rr], fill=float(rng.uniform(0.4, 1)))
pit = np.asarray(im); peel = fbm((P, P), 24, 24, 3)
save('glaze_nrm.jpg', normal_from_height(peel * 1.2 - pit * 2.0, 0.6), 95)
spk = np.full((P, P, 3), [240, 233, 222], np.float32) * (0.96 + 0.06 * fbm((P, P), 6, 6, 3))[..., None]
dots = np.zeros((P, P), np.float32); im = Image.new('F', (P, P), 0); dr = ImageDraw.Draw(im)
for i in range(900):
    x, y, rr = rng.uniform(0, P), rng.uniform(0, P), rng.uniform(0.6, 3.2); dr.ellipse([x - rr, y - rr * rng.uniform(0.6, 1), x + rr, y + rr], fill=float(rng.uniform(0.15, 0.6)))
dots = np.asarray(im)[..., None]; spk = spk * (1 - dots) + np.array([120, 104, 88], np.float32) * dots
save('glaze_col.jpg', spk)
print('ok')
