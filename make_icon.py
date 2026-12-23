"""Draw paired spectra with separate cool and warm dataset fills."""
from math import exp
from PIL import Image, ImageDraw

SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)
S = 4


def render(size):
    tile = Image.new("RGBA", (256*S, 256*S))
    draw = ImageDraw.Draw(tile)
    draw.rounded_rectangle((0, 0, 256*S-1, 256*S-1), radius=52*S, fill="#0b1c34")
    gap = max(6, 128/size)
    stroke = round(S*max(7, 190/size))
    for left, right, start, end in [
        (22, 128-gap, (113, 102, 255), (27, 235, 223)),
        (128+gap, 234, (255, 195, 65), (255, 79, 125)),
    ]:
        upper, lower = [], []
        for i in range(round(left*S), round(right*S)+1):
            x = i/S
            def peaks(x):
                return sum(h*exp(-.5*((x-c)/w)**2) for c,h,w in
                           [(46, 49, 9), (91, 128, 14), (166, 99, 13), (207, 54, 9)])
            upper.append((i, round(S*(159-peaks(x)))))
            y = round(S*(195-.92*peaks(x)))
            lower.append((i, y))
            t = (x-left)/(right-left)
            color = tuple(round(a+(b-a)*t) for a,b in zip(start,end))
            draw.line((i,y,i,217*S), fill=color)
        draw.line(lower, fill="#8dfaff" if left<128 else "#ffe095", width=stroke, joint="curve")
        draw.line(upper, fill="white", width=stroke, joint="curve")
    return tile.resize((size,size), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    icons = [render(n) for n in reversed(SIZES)]
    icons[0].save("icon-check.png")
    icons[0].save("Spectra-Split.ico", sizes=[im.size for im in icons],
                  append_images=icons[1:], bitmap_format="bmp")

