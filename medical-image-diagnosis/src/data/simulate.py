
import argparse, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

def gen_image(size=64, lesion=False, seed=None):
    rng = np.random.default_rng(seed)
    img = Image.new("L", (size,size), color=0)
    draw = ImageDraw.Draw(img)
    for _ in range(200):
        x,y = rng.integers(0,size,2)
        r = rng.integers(1,3)
        draw.ellipse((x-r,y-r,x+r,y+r), fill=int(rng.integers(10,40)))
    if lesion:
        cx, cy = rng.integers(size//3, 2*size//3, 2)
        r = rng.integers(size//8, size//5)
        draw.ellipse((cx-r,cy-r,cx+r,cy+r), fill=220)
    return img

def main(n, out):
    out = Path(out); (out/"pos").mkdir(parents=True, exist_ok=True); (out/"neg").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img_pos = gen_image(lesion=True, seed=i)
        img_pos.save(out/"pos"/f"img_{i:05d}.png")
        img_neg = gen_image(lesion=False, seed=10_000+i)
        img_neg.save(out/"neg"/f"img_{i:05d}.png")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--out", type=str, default="data/images")
    a=p.parse_args()
    main(a.n, a.out)
