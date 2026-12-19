import math

from PIL import Image, ImageDraw, ImageFont


def speedometer(speed: float, top_speed: float, height: int, color: tuple[int, int, int]) -> Image.Image:
    """
    Compteur à aiguille en demi-cercle, image RGB (2.4 height, height), gradué de 0 à top_speed km/h.

    L'arc est rempli de color jusqu'à speed. Dessiné 4 fois plus grand puis réduit, pour des traits lisses.
    """

    h = 4 * height
    image = Image.new("RGB", (round(2.4 * h), h), (25, 25, 25))
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(h / 8)

    cx, cy, r = image.width / 2, 0.88 * h, 0.68 * h
    angle = lambda v: 180 + 180 * min(v / top_speed, 1)
    point = lambda v, d: (cx + d * math.cos(math.radians(angle(v))), cy + d * math.sin(math.radians(angle(v))))

    box = (cx - r, cy - r, cx + r, cy + r)
    pen.arc(box, 180, 360, fill=(80, 80, 80), width=h // 14)
    pen.arc(box, 180, angle(speed), fill=color, width=h // 14)

    for v in range(0, int(top_speed) + 1, 50):
        pen.line([point(v, 0.8 * r), point(v, 0.9 * r)], fill="white", width=h // 80)
        pen.text(point(v, 1.18 * r), str(v), font=font, fill="white", anchor="mm")

    pen.text((cx, cy - 0.3 * r), "km/h", font=font, fill=(160, 160, 160), anchor="mm")
    pen.line([(cx, cy), point(speed, 0.86 * r)], fill="white", width=h // 35)
    pen.ellipse((cx - h / 22, cy - h / 22, cx + h / 22, cy + h / 22), fill="white")

    return image.resize((image.width // 4, height), Image.Resampling.LANCZOS)
