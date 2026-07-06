"""
API server for background removal -- hosted version of the colorkey method
that correctly preserves text and thin linework (unlike AI subject-detection
APIs like remove.bg, which discard content they don't recognize as "the main
subject").

Deploy this once (see DEPLOY.md), then call it over HTTP exactly like you
were calling remove.bg -- no local processing on your machine at all.

ENDPOINTS:
    POST /remove-bg
        form-data: image_file=<the png/jpg to process>
        optional query params: tolerance (default 20)
        returns: the processed PNG with background removed

    GET /health
        simple check that the service is up
"""

import io

import numpy as np
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import Response
from PIL import Image, ImageFilter
from scipy import ndimage

app = FastAPI(title="Graphic Background Removal API")

DEFAULT_BG_COLORS = [(255, 255, 255), (200, 200, 200)]


def colorkey_remove(input_bytes: bytes, bg_colors=DEFAULT_BG_COLORS, tolerance: int = 20) -> bytes:
    """Deterministic, border-connected background removal.
    Only removes pixels that are BOTH close to a known background color AND
    physically connected to the image border -- so text, thin linework, and
    any disconnected design element is always preserved, no matter how close
    its color happens to be to the background."""
    img = Image.open(io.BytesIO(input_bytes)).convert("RGB")
    arr = np.array(img).astype(int)

    dists = []
    for color in bg_colors:
        bg = np.array(color)
        dists.append(np.sqrt(((arr - bg) ** 2).sum(axis=2)))
    min_dist = np.minimum.reduce(dists)
    is_bg_candidate = min_dist < tolerance

    labeled, _ = ndimage.label(is_bg_candidate)
    border_labels = set(labeled[0, :]) | set(labeled[-1, :]) | set(labeled[:, 0]) | set(labeled[:, -1])
    border_labels.discard(0)

    background_mask = np.isin(labeled, list(border_labels))
    alpha = np.where(background_mask, 0, 255).astype(np.uint8)
    alpha_img = Image.fromarray(alpha).convert("L").filter(ImageFilter.GaussianBlur(radius=1))

    rgba = img.convert("RGBA")
    rgba.putalpha(alpha_img)

    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    return buf.getvalue()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/remove-bg")
async def remove_bg(
    image_file: UploadFile = File(...),
    tolerance: int = Query(default=20, description="Color distance tolerance for background matching"),
):
    input_bytes = await image_file.read()
    result_bytes = colorkey_remove(input_bytes, tolerance=tolerance)
    return Response(content=result_bytes, media_type="image/png")
