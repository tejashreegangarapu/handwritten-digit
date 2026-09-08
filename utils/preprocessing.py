"""
utils/preprocessing.py
-----------------------
Preprocessing pipeline shared by train_model.py and app.py so that every
image the model ever sees - whether it's a raw MNIST sample during
training or a real drawn/uploaded photo during inference - goes through
exactly the same transformation into a 28x28, MNIST-style,
white-stroke-on-black-background image, normalized to [0, 1].

Key robustness fixes over a naive fixed-threshold pipeline:
  - Otsu's method picks the binarization threshold adaptively per image,
    instead of a fixed cutoff that breaks under uneven real-world lighting
    and shadows.
  - Foreground/background orientation is decided by "whichever class is
    the minority of pixels is the ink" - robust regardless of whether the
    photo already looks light-on-dark or dark-on-light.
  - Only the largest connected component is kept before computing the
    bounding box / center of mass, so shadows, dust specks, and JPEG
    noise elsewhere in the frame can no longer skew the crop or the
    recentering.
  - EXIF orientation is respected so sideways/rotated phone photos are
    corrected before processing.

Dependencies: numpy, Pillow, scipy (already available transitively via
scikit-learn, which is already in requirements.txt).
"""

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

IMG_SIZE = 28
_TARGET_DIGIT_BOX = 20          # digit is scaled to fit a 20x20 box, MNIST-style
_MAX_PROCESSING_DIM = 800       # downscale huge camera photos before analysis
_MIN_FOREGROUND_PIXELS = 15     # below this we treat the image as "blank"


def normalize_pixels(images: np.ndarray) -> np.ndarray:
    """Scale uint8 pixel values in [0, 255] to floats in [0, 1]."""
    return images.astype("float32") / 255.0


def reshape_for_cnn(images: np.ndarray) -> np.ndarray:
    """Add the explicit single-channel dimension the CNN expects."""
    return images.reshape((-1, IMG_SIZE, IMG_SIZE, 1))


def _otsu_threshold(gray: np.ndarray) -> float:
    """Compute Otsu's threshold for an 8-bit grayscale image: the cutoff
    that maximizes between-class variance between two pixel populations.
    This adapts to each photo's own lighting instead of using one fixed
    cutoff for every image.
    """
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    hist = hist.astype("float64")
    total = gray.size

    sum_total = np.dot(np.arange(256), hist)
    sum_b, weight_b = 0.0, 0.0
    best_thresh, best_variance = 0, -1.0

    for t in range(256):
        weight_b += hist[t]
        if weight_b == 0:
            continue
        weight_f = total - weight_b
        if weight_f == 0:
            break
        sum_b += t * hist[t]
        mean_b = sum_b / weight_b
        mean_f = (sum_total - sum_b) / weight_f
        variance = weight_b * weight_f * (mean_b - mean_f) ** 2
        if variance > best_variance:
            best_variance = variance
            best_thresh = t

    return float(best_thresh)


def _binarize_and_orient(gray: np.ndarray) -> np.ndarray:
    """Return a boolean mask where True = the digit stroke.

    A handwritten digit is always a small minority of an image's pixels,
    no matter whether the photo is dark-ink-on-light-paper, an inverted
    scan, or a canvas drawing. So instead of guessing orientation from
    average brightness (fragile under shadows/vignetting), we simply take
    whichever side of the Otsu split covers LESS of the image as the ink.
    """
    thresh = _otsu_threshold(gray)
    dark_mask = gray < thresh

    dark_fraction = dark_mask.mean()
    if dark_fraction <= 0.5:
        mask = dark_mask
    else:
        mask = ~dark_mask

    return mask


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected blob, discarding scattered JPEG
    noise, dust specks, shadows, and vignetting that would otherwise
    corrupt the bounding box and center-of-mass calculations.
    """
    labeled, num_features = ndimage.label(mask)
    if num_features == 0:
        return mask
    sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
    largest_label = int(np.argmax(sizes)) + 1
    return labeled == largest_label


def prepare_for_prediction(pil_image: Image.Image):
    """Convert a raw PIL image (drawn canvas or uploaded photo) into the
    exact MNIST-style representation the model was trained on.

    Returns:
        display_image: (28, 28) uint8 array, for showing the user what the
            model actually saw.
        model_input: (1, 28, 28, 1) float32 array in [0, 1], ready to feed
            directly into model.predict().

    Raises:
        ValueError: if no digit strokes could be found (blank drawing or a
            photo with no visible dark marks).
    """
    # Correct sideways/upside-down phone photos before anything else.
    pil_image = ImageOps.exif_transpose(pil_image)

    gray_img = pil_image.convert("L")

    # Downscale huge phone-camera photos for speed/robustness. Purely a
    # performance step - the final output is always rescaled to 20x20
    # regardless of input resolution, so this doesn't affect the result.
    if max(gray_img.size) > _MAX_PROCESSING_DIM:
        scale = _MAX_PROCESSING_DIM / max(gray_img.size)
        new_size = (
            max(1, int(gray_img.width * scale)),
            max(1, int(gray_img.height * scale)),
        )
        gray_img = gray_img.resize(new_size, Image.LANCZOS)

    gray = np.array(gray_img, dtype=np.uint8)

    mask = _binarize_and_orient(gray)
    mask = _largest_component(mask)

    if mask.sum() < _MIN_FOREGROUND_PIXELS:
        raise ValueError(
            "The image appears to be blank. Please draw a clearer digit "
            "or upload a higher-contrast photo."
        )

    # Bounding box from the CLEANED mask, not the raw noisy grayscale -
    # so lighting gradients and shadows outside the digit can no longer
    # skew the crop.
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    top, bottom = np.where(rows)[0][[0, -1]]
    left, right = np.where(cols)[0][[0, -1]]

    # Build a clean white-on-black crop from the mask itself, so
    # background noise is fully gone but stroke shape is preserved.
    digit = np.where(mask, 255, 0).astype(np.uint8)[top : bottom + 1, left : right + 1]

    # Resize preserving aspect ratio so the longer side becomes 20px,
    # mirroring the original MNIST construction procedure.
    h, w = digit.shape
    if h > w:
        new_h = _TARGET_DIGIT_BOX
        new_w = max(1, round(w * (_TARGET_DIGIT_BOX / h)))
    else:
        new_w = _TARGET_DIGIT_BOX
        new_h = max(1, round(h * (_TARGET_DIGIT_BOX / w)))

    digit_img = Image.fromarray(digit).resize((new_w, new_h), Image.LANCZOS)
    digit_resized = np.array(digit_img, dtype=np.uint8)

    # Paste the resized digit into the center of a blank 28x28 canvas.
    canvas = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    top_left_y = (IMG_SIZE - new_h) // 2
    top_left_x = (IMG_SIZE - new_w) // 2
    canvas[top_left_y : top_left_y + new_h, top_left_x : top_left_x + new_w] = digit_resized

    # Re-center using the intensity-weighted center of mass, then shift so
    # it sits on the canvas center - the same recentering step used to
    # build the original MNIST dataset.
    cy, cx = ndimage.center_of_mass(canvas)
    shift_y = int(round(IMG_SIZE / 2.0 - cy))
    shift_x = int(round(IMG_SIZE / 2.0 - cx))
    canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), mode="constant", cval=0)
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    model_input = reshape_for_cnn(normalize_pixels(canvas[np.newaxis, ...]))
    return canvas, model_input
