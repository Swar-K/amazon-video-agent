"""Premium dark comparison-video graphics.

Uses the supplied product footage as the hero visual, with restrained black,
warm-metal accents, animated comparison details, and a closing side-by-side recap.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = False):
    paths = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"]
        if bold else
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"]
    )
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _lines(draw, value, font, width, limit=2):
    result, current = [], ""
    for word in str(value or "").split():
        test = (current + " " + word).strip()
        if draw.textlength(test, font=font) <= width or not current:
            current = test
        else:
            result.append(current)
            current = word
    if current:
        result.append(current)
    return result[:limit]


def _card(draw, box, radius, fill, outline, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


class CompareShowcase:
    """Animated dark product-by-product comparison and closing side-by-side recap."""

    def __init__(self, rows, total, products, labels, compare_points, cfg):
        self.W, self.H = int(cfg["video"]["width"]), int(cfg["video"]["height"])
        self.products, self.labels = products, labels
        self.points = [str(x) for x in (compare_points or []) if str(x).strip()][:4]
        self.spans = []
        for row in rows:
            raw = str(row.seg.get("product", "all"))
            if raw.isdigit() and 1 <= int(raw) <= len(labels):
                idx = int(raw) - 1
                start, end = float(row.start), float(row.start + row.dur + row.pad * .6)
                if self.spans and self.spans[-1][0] == idx and start - self.spans[-1][2] < 1.25:
                    self.spans[-1] = (idx, self.spans[-1][1], end)
                else:
                    self.spans.append((idx, start, end))
        self.total = float(total)
        self.recap_start = max(0.0, self.total - min(7.0, max(4.5, self.total * .08)))
        self.cache = {}

    def _panel(self, idx):
        if idx in self.cache:
            return self.cache[idx]
        W, H = self.W, self.H
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        # A restrained charcoal veil preserves the real footage and avoids a flat slide.
        d.rectangle((0, 0, W, H), fill=(4, 5, 7, 92))
        x0, y0, x1, y1 = int(W*.045), int(H*.12), int(W*.48), int(H*.86)
        _card(d, (x0, y0, x1, y1), int(H*.025), (8, 10, 12, 226), (193, 157, 103, 245), max(2, int(H*.003)))
        # Warm metallic top rule and animated-ready fine divider.
        d.rectangle((x0+int(W*.025), y0+int(H*.035), x1-int(W*.025), y0+int(H*.043)),
                    fill=(211, 177, 124, 255))
        f_kicker = _font(int(H*.026), True)
        d.text((x0+int(W*.04), y0+int(H*.075)), f"PRODUCT {idx+1}  /  {len(self.labels)}",
               font=f_kicker, fill=(218, 190, 145, 255))
        label = self.labels[idx] if idx < len(self.labels) else f"Option {idx+1}"
        f_title = _font(int(H*.057), True)
        ty = y0+int(H*.15)
        for line in _lines(d, label, f_title, int(W*.35), 3):
            d.text((x0+int(W*.04), ty), line, font=f_title, fill=(250, 248, 243, 255))
            ty += int(H*.067)
        facts = self.products[idx].facts if idx < len(self.products) else {}
        best = str(facts.get("best_for") or facts.get("short_description") or "")
        if best:
            ty += int(H*.018)
            d.text((x0+int(W*.04), ty), "IDEAL FOR", font=f_kicker, fill=(218, 190, 145, 255))
            ty += int(H*.045)
            for line in _lines(d, best, _font(int(H*.029)), int(W*.35), 2):
                d.text((x0+int(W*.04), ty), line, font=_font(int(H*.029)), fill=(226, 226, 222, 255))
                ty += int(H*.042)
        pros = [str(v).strip() for v in (facts.get("pros") or []) if str(v).strip()][:3]
        cons = [str(v).strip() for v in (facts.get("cons") or []) if str(v).strip()][:1]
        items = [("STRENGTHS", pros, (220, 194, 151, 255))] if pros else []
        if cons:
            items.append(("CONSIDER", cons, (205, 178, 139, 255)))
        yy = max(ty+int(H*.025), y0+int(H*.52))
        for heading, values, tint in items:
            d.text((x0+int(W*.04), yy), heading, font=f_kicker, fill=tint)
            yy += int(H*.045)
            for value in values:
                if yy > y1-int(H*.07):
                    break
                d.ellipse((x0+int(W*.043), yy+int(H*.013), x0+int(W*.052), yy+int(H*.022)), fill=tint)
                lines = _lines(d, value, _font(int(H*.026)), int(W*.34), 1)
                if lines:
                    d.text((x0+int(W*.065), yy), lines[0], font=_font(int(H*.026)), fill=(238, 237, 232, 255))
                yy += int(H*.05)
        # Keep the product footage visible in a tall, premium framed hero window.
        hx0, hy0, hx1, hy1 = int(W*.55), int(H*.14), int(W*.955), int(H*.84)
        _card(d, (hx0, hy0, hx1, hy1), int(H*.025), (0, 0, 0, 0), (211, 181, 132, 245), max(3, int(H*.005)))
        d.rectangle((hx0+int(W*.018), hy0+int(H*.018), hx1-int(W*.018), hy0+int(H*.023)),
                    fill=(220, 192, 146, 225))
        self.cache[idx] = np.asarray(im)
        return self.cache[idx]

    def _recap(self):
        if "recap" in self.cache:
            return self.cache["recap"]
        W, H = self.W, self.H
        im = Image.new("RGBA", (W, H), (0, 0, 0, 246))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, int(H*.012)), fill=(211, 177, 124, 255))
        d.text((int(W*.06), int(H*.055)), "SIDE-BY-SIDE", font=_font(int(H*.07), True), fill=(249, 247, 241, 255))
        d.text((int(W*.063), int(H*.145)), "A CLEAR LOOK AT THE DIFFERENCES", font=_font(int(H*.025), True),
               fill=(211, 181, 132, 255))
        n = len(self.labels)
        gap = int(W*.025)
        x0, y0 = int(W*.06), int(H*.27)
        cw = int((W*.88-gap*(n-1))/n)
        ch = int(H*.53)
        for i, label in enumerate(self.labels):
            x = x0+i*(cw+gap)
            _card(d, (x, y0, x+cw, y0+ch), int(H*.025), (13, 15, 17, 255), (184, 151, 104, 255), 3)
            d.text((x+int(cw*.07), y0+int(ch*.08)), f"0{i+1}", font=_font(int(H*.07), True), fill=(211,177,124,255))
            yy = y0+int(ch*.34)
            for line in _lines(d, label, _font(int(H*.036), True), int(cw*.84), 3):
                d.text((x+int(cw*.07), yy), line, font=_font(int(H*.036), True), fill=(250,248,243,255))
                yy += int(H*.05)
            facts = self.products[i].facts if i < len(self.products) else {}
            bullets = [str(v).strip() for v in (facts.get("pros") or []) if str(v).strip()][:2]
            yy = y0+int(ch*.67)
            for value in bullets:
                for line in _lines(d, value, _font(int(H*.022)), int(cw*.82), 1):
                    d.text((x+int(cw*.07), yy), "— "+line, font=_font(int(H*.022)), fill=(218,214,205,255))
                    yy += int(H*.035)
        d.text((int(W*.06), int(H*.91)), "PRODUCT LINKS IN THE DESCRIPTION", font=_font(int(H*.025), True),
               fill=(211,177,124,255))
        self.cache["recap"] = np.asarray(im)
        return self.cache["recap"]

    def apply(self, frame: np.ndarray, t: float) -> None:
        if t >= self.recap_start:
            rgba = self._recap()
            p = min(1.0, max(0.0, (t-self.recap_start)/.65))
            # Ease-in opacity plus a moving metallic reveal line.
            alpha = (rgba[:,:,3:4].astype(np.float32)/255.0)*p
            rgb = rgba[:,:,:3].astype(np.float32)
            frame[:] = np.clip(frame.astype(np.float32)*(1-alpha)+rgb[:,:,::-1]*alpha, 0, 255).astype(np.uint8)
            return
        active = next((s for s in self.spans if s[1] <= t <= s[2]), None)
        if not active:
            return
        idx, start, end = active
        rgba = self._panel(idx)
        fade = min(1.0, max(0.0, (t-start)/.42), max(0.0, (end-t)/.42))
        # A subtle animated gold sweep across the upper edge.
        sweep = int((t-start)*W*.42) % max(1, int(W*.42))
        alpha = (rgba[:,:,3:4].astype(np.float32)/255.0)*fade
        rgb = rgba[:,:,:3].astype(np.float32)
        frame[:] = np.clip(frame.astype(np.float32)*(1-alpha)+rgb[:,:,::-1]*alpha, 0, 255).astype(np.uint8)
        if fade > .7:
            y = int(H*.12)
            x = int(W*.045)+sweep
            if x < int(W*.48):
                cv2_line = (x, y, min(x+int(W*.055), int(W*.48)), y)
                # Draw directly on BGR frame; a brief glint, not a persistent neon effect.
                import cv2
                cv2.line(frame, cv2_line[:2], cv2_line[2:], (150, 190, 225), max(1, int(H*.003)))
