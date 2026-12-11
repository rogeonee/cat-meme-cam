"""Bake Santa hats into the local reaction images. Run with the project's venv."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

MEMES = Path(__file__).resolve().parents[1]
HAT_PATH = Path(__file__).with_name("santa-hat.png")
BRIM_CENTER = 635
BRIM_BOTTOM = 865
BRIM_WIDTH = 1160


@dataclass(frozen=True)
class Placement:
    # Position of the brim's bottom center, as fractions of the source image.
    x: float
    y: float
    width: float
    angle: float = 0
    height: float = 1
    flip: bool = False
    softness: float = 0
    light: tuple = (1, 1, 1)
    ears: tuple = ()
    inset: float = 0


PLACEMENTS = {
    "finger_guns/Pasted 2026-12-11 at 12.06.15.png": Placement(
        .50, .223, .54, 5, .68, False, .75, (1, .94, .86),
        inset=.036,
    ),
    "fist/Pasted 2026-12-11 at 12.06.45.png": Placement(
        .435, .138, .49, -10, .70, True, 2.8, (1, .89, .77),
    ),
    "neutral/file-8e98c677c4a00553fb632f48c815ad1e.png": Placement(
        .53, .251, .62, -3, .69, False, .4, (.94, .93, .86),
        ears=(
            ((.1, .308), (.082, .115), (.121, .054), (.161, .061),
             (.205, .104), (.264, .173), (.315, .221), (.261, .268)),
            ((.699, .229), (.757, .157), (.809, .085), (.864, .043),
             (.913, .024), (.948, .034), (.952, .111), (.931, .207),
             (.881, .295), (.821, .297), (.761, .261)),
        ),
    ),
    "point_laugh/pointing-laughing-cat.png": Placement(
        .654, .215, .40, -9, .81, False, 2.5, (.87, .91, .96),
    ),
    "shaka/shaka-cat.png": Placement(
        .466, .234, .48, 9, .72, True, 1.5, (.93, .89, .80),
        ears=(((.597, .172), (.621, .076), (.663, .013), (.707, 0),
               (.741, 0), (.756, .113), (.75, .192), (.704, .253),
               (.65, .249)),),
    ),
    "shock/shocked-white-cat.jpg": Placement(
        .499, .162, .47, -3, .65, False, .55, (.98, .93, .88),
    ),
    "shush/tabby-shush.jpg": Placement(
        .53, .246, .43, 5, .83, False, .95, (.88, .86, .76),
        ears=(
            ((.260, .254), (.247, .141), (.260, .072), (.283, .047),
             (.312, .074), (.345, .112), (.372, .159), (.411, .209),
             (.381, .24), (.341, .287), (.296, .292)),
            ((.594, .217), (.637, .145), (.675, .088), (.713, .047),
             (.751, .024), (.780, .031), (.798, .077), (.793, .139),
             (.781, .2), (.759, .257), (.719, .291), (.681, .284)),
        ),
    ),
    "shush/white-cat-shush-closeup.jpg": Placement(
        .552, .197, .48, 17, .71, True, 1.5, (.84, .89, 1),
    ),
    "side_eye/ginger-side-eye.jpg": Placement(
        .593, .118, .51, -12, .66, True, 1.25, (1, .89, .77),
    ),
    # um_actually: no hat (the user dropped it; the glasses fill the top).
}


def transform(layer, size, placement):
    width, height = size
    scale = placement.width * width / BRIM_WIDTH
    scale_y = scale * placement.height
    # A centered pivot lets a resized layer rotate around the brim's contact point.
    pivot_x = layer.width - BRIM_CENTER if placement.flip else BRIM_CENTER
    pivot = (round(scale * pivot_x), round(scale_y * BRIM_BOTTOM))
    layer = ImageOps.mirror(layer) if placement.flip else layer
    layer = layer.resize(
        (round(layer.width * scale), round(layer.height * scale_y)),
        Image.Resampling.LANCZOS,
    )
    radius = max(pivot[0], pivot[1], layer.width - pivot[0], layer.height - pivot[1])
    square = Image.new(layer.mode, (radius * 2, radius * 2))
    square.paste(layer, (radius - pivot[0], radius - pivot[1]))
    square = square.rotate(placement.angle, Image.Resampling.BICUBIC, expand=True)

    result = Image.new(layer.mode, size)
    x = round(width * placement.x - square.width / 2)
    y = round(height * placement.y - square.height / 2)
    result.paste(square, (x, y))
    return result


def bake(source, hat, placement):
    width, height = source.size
    red, green, blue, alpha = hat.split()
    channels = [
        channel.point(lambda value: min(255, round(value * gain)))
        for channel, gain in zip((red, green, blue), placement.light)
    ]
    overlay = transform(Image.merge("RGBA", (*channels, alpha)), source.size, placement)

    # Blur in premultiplied color so soft edges keep the color of the fur.
    if placement.softness:
        overlay = overlay.convert("RGBa").filter(
            ImageFilter.GaussianBlur(placement.softness)
        ).convert("RGBA")

    # Only the underside of the brim casts a contact shadow.
    shadow_source = Image.new("L", hat.size)
    shadow_source.paste(alpha.crop((118, 808, 1152, 950)), (118, 808))
    shadow = transform(shadow_source, source.size, placement)
    radius = max(1, width * placement.width * .035)
    offset = Image.new("L", source.size)
    offset.paste(shadow, (0, round(radius * .7)))
    shadow = offset.filter(ImageFilter.GaussianBlur(radius))
    shadow = shadow.point(lambda value: round(.33 * value))

    if placement.ears or placement.inset:
        keep = Image.new("L", source.size, 255)
        draw = ImageDraw.Draw(keep)
        for ear in placement.ears:
            draw.polygon([(round(width * x), round(height * y)) for x, y in ear], fill=0)
        keep = keep.filter(ImageFilter.GaussianBlur(max(.7, width * .0028)))
        if placement.inset:
            border = Image.new("L", source.size)
            inset = round(width * placement.inset)
            ImageDraw.Draw(border).rectangle(
                (inset, inset, width - inset - 1, height - inset - 1), fill=255,
            )
            keep = ImageChops.multiply(keep, border)
        overlay.putalpha(ImageChops.multiply(overlay.getchannel("A"), keep))
        shadow = ImageChops.multiply(shadow, keep)

    shade = Image.new("RGBA", source.size, (39, 19, 24))
    shade.putalpha(shadow)
    return Image.alpha_composite(Image.alpha_composite(source, shade), overlay)


def contact_sheet(pairs, destination):
    cell_width, cell_height = 190, 222
    sheet = Image.new("RGB", (cell_width * 10, cell_height * 2), "#29282c")
    draw = ImageDraw.Draw(sheet)
    for index, (label, original, result) in enumerate(pairs):
        pair_x = index % 5 * cell_width * 2
        pair_y = index // 5 * cell_height
        draw.text((pair_x + 6, pair_y + 5), label.replace("_", " "), fill="white")
        for column, (caption, image) in enumerate((("Before", original), ("After", result))):
            x = pair_x + column * cell_width
            draw.text((x + 6, pair_y + 21), caption, fill="#ccc8d0")
            image = ImageOps.contain(image, (cell_width - 10, cell_height - 39))
            sheet.paste(image, (x + (cell_width - image.width) // 2, pair_y + 36), image)
    sheet.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contact", type=Path, help="Save a before-and-after contact sheet")
    args = parser.parse_args()

    with Image.open(HAT_PATH) as asset:
        hat = asset.convert("RGBA")
    hat.putalpha(hat.getchannel("A").point(lambda value: min(255, round(value * 255 / 253))))

    overrides_path = MEMES / "hats.json"
    overrides = json.loads(overrides_path.read_text(encoding="utf-8"))
    pairs = []
    for relative, placement in PLACEMENTS.items():
        active = MEMES / relative
        original_path = MEMES / "_originals" / relative
        if active.exists() and original_path.exists():
            raise FileExistsError(f"Two copies of the source image exist for {relative}")
        with Image.open(original_path if original_path.exists() else active) as image:
            source = image.convert("RGBA")
            profile = image.info.get("icc_profile")

        result = bake(source, hat, placement)
        target = active.with_name(f"{active.stem}-santa.png")
        temporary = target.with_suffix(".tmp")
        result.save(temporary, format="PNG", icc_profile=profile)
        temporary.replace(target)
        if active.exists():
            original_path.parent.mkdir(parents=True, exist_ok=True)
            active.rename(original_path)
        overrides.pop(relative, None)

        if args.contact:
            label = active.stem if active.parent.name == "shush" else active.parent.name
            pairs.append((label, source, result))

    overrides_path.write_text(json.dumps(overrides, indent=2) + "\n", encoding="utf-8")
    if args.contact:
        contact_sheet(pairs, args.contact)


if __name__ == "__main__":
    main()
