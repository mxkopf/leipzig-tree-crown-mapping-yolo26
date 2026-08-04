# =============================================================================
# Channel handling for RGBI / DOP imagery
# =============================================================================
#
# Input GeoTIFF band assumption:
#   Band 1 = Red
#   Band 2 = Green
#   Band 3 = Blue
#   Band 4 = NIR
#
# After rasterio + reshape_as_image:
#   img[:, :, 0] = Red
#   img[:, :, 1] = Green
#   img[:, :, 2] = Blue
#   img[:, :, 3] = NIR
#
# Supported 3-channel strategies:
#
#   1. rgb:
#      Red, Green, Blue
#      Visible-band baseline. NIR is dropped.
#
#   2. cir_nir_red_green:
#      NIR, Red, Green
#      False-colour infrared composite. This is the current main strategy.
#
#   3. nir_red_ndvi_like:
#      nir_green_ndvi
#      NIR, Red, NDVI-like
#      Replaces Green with an NDVI-like vegetation contrast feature.
#
#   4. nir_red_gci_like:
#      NIR, Red, GCI-like
#      Replaces Green with a GCI-like NIR/Green contrast feature.
#
#   5. nir_red_hue:
#      NIR, Red, Hue
#      Replaces Green with visible RGB Hue.
#nirV, SAVI, GCI
# Notes:
#   The DOP RGBI imagery is stored as 8-bit image data, not necessarily as
#   calibrated surface reflectance. Therefore NDVI/GCI are called "like"
#   features and should be interpreted as image contrast features, not as
#   physically calibrated vegetation indices.
#
# =============================================================================

import numpy as np


EPS = 1e-6


# =============================================================================
# Validation helpers
# =============================================================================

def _check_hwb(img, name):
    """
    Check that image has shape (H, W, B).
    """
    if img.ndim != 3:
        raise ValueError(f"{name} expects shape (H, W, B), got {img.shape}")


def _check_min_bands(img, n_bands, name):
    """
    Check that image has at least n_bands.
    """
    _check_hwb(img, name)

    if img.shape[2] < n_bands:
        raise ValueError(f"{name} needs at least {n_bands} bands, got {img.shape[2]}")


def _scale_range_to_uint8(x, in_min, in_max):
    """
    Scale a float array from [in_min, in_max] to uint8 [0, 255].

    Values outside the input range are clipped.
    """
    x = (x - in_min) / (in_max - in_min)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


# =============================================================================
# Index / feature helpers
# =============================================================================

def compute_ndvi_like(img):
    """
    Compute NDVI-like feature from Red and NIR.

    Formula:
        NDVI-like = (NIR - Red) / (NIR + Red)

    Output:
        float32 array, usually in [-1, 1]
    """
    _check_min_bands(img, 4, "compute_ndvi_like")

    red = img[:, :, 0].astype(np.float32)
    nir = img[:, :, 3].astype(np.float32)

    return (nir - red) / (nir + red + EPS)


def ndvi_like_to_uint8(ndvi_like):
    """
    Convert NDVI-like values from [-1, 1] to uint8 [0, 255].

    Mapping:
        -1 -> 0
         0 -> 127.5
        +1 -> 255
    """
    return _scale_range_to_uint8(ndvi_like, -1.0, 1.0)


def compute_gci_like(img):
    """
    Compute GCI-like feature from NIR and Green.

    Formula:
        GCI-like = (NIR / Green) - 1

    Output:
        float32 array, not naturally bounded.
    """
    _check_min_bands(img, 4, "compute_gci_like")

    green = img[:, :, 1].astype(np.float32)
    nir = img[:, :, 3].astype(np.float32)

    return (nir / (green + EPS)) - 1.0


def gci_like_to_uint8(gci_like):
    """
    Convert GCI-like values to uint8 [0, 255].

    GCI-like is not naturally bounded like NDVI. For a stable training pipeline,
    we use a fixed clipping/scaling range instead of per-image percentile scaling.

    Chosen range:
        -1 -> 0
         3 -> 255

    Values below -1 or above 3 are clipped.
    """
    return _scale_range_to_uint8(gci_like, -1.0, 3.0)


def compute_rgb_hue(img):
    """
    Compute Hue from RGB.

    Input:
        Red, Green, Blue

    Output:
        hue float32 array in [0, 1]

    Notes:
        This is standard RGB hue. It does not use NIR.
    """
    _check_min_bands(img, 3, "compute_rgb_hue")

    rgb = img[:, :, :3].astype(np.float32) / 255.0

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    maxc = np.max(rgb, axis=2)
    minc = np.min(rgb, axis=2)
    delta = maxc - minc

    hue = np.zeros_like(maxc, dtype=np.float32)

    mask = delta > EPS

    # Red is max
    idx = mask & (maxc == r)
    hue[idx] = ((g[idx] - b[idx]) / (delta[idx] + EPS)) % 6.0

    # Green is max
    idx = mask & (maxc == g)
    hue[idx] = ((b[idx] - r[idx]) / (delta[idx] + EPS)) + 2.0

    # Blue is max
    idx = mask & (maxc == b)
    hue[idx] = ((r[idx] - g[idx]) / (delta[idx] + EPS)) + 4.0

    hue = hue / 6.0
    hue = np.clip(hue, 0.0, 1.0)

    return hue


def hue_to_uint8(hue):
    """
    Convert hue from [0, 1] to uint8 [0, 255].
    """
    return _scale_range_to_uint8(hue, 0.0, 1.0)


# =============================================================================
# Channel strategies
# =============================================================================

def rgb(img):
    """
    Strategy: RGB baseline.

    Input:
        Red, Green, Blue, NIR

    Output:
        Red, Green, Blue

    Meaning:
        Visible-band baseline. The NIR band is discarded.
    """
    _check_min_bands(img, 3, "rgb")
    return img[:, :, [0, 1, 2]]


def cir_nir_red_green(img):
    """
    Strategy: CIR false-colour composite.

    Input:
        Red, Green, Blue, NIR

    Output:
        NIR, Red, Green

    Meaning:
        Main false-colour strategy. Keeps NIR information while staying
        compatible with standard 3-channel pretrained YOLO models.
    """
    _check_min_bands(img, 4, "cir_nir_red_green")
    return img[:, :, [3, 0, 1]]


def nir_red_ndvi_like(img):
    """
    Strategy: NIR, Red, NDVI-like.

    Input:
        Red, Green, Blue, NIR

    Output:
        NIR, Red, NDVI-like

    Meaning:
        Keeps raw NIR and Red while adding explicit vegetation-background
        contrast from the NDVI-like feature.
    """
    _check_min_bands(img, 4, "nir_red_ndvi_like")

    ndvi = compute_ndvi_like(img)
    ndvi_u8 = ndvi_like_to_uint8(ndvi)

    out = np.empty((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    out[:, :, 0] = img[:, :, 3]   # NIR
    out[:, :, 1] = img[:, :, 0]   # Red
    out[:, :, 2] = ndvi_u8        # NDVI-like

    return out


def nir_red_gci_like(img):
    """
    Strategy: NIR, Red, GCI-like.

    Input:
        Red, Green, Blue, NIR

    Output:
        NIR, Red, GCI-like

    Meaning:
        Keeps raw NIR and Red while adding a NIR/Green contrast feature.
    """
    _check_min_bands(img, 4, "nir_red_gci_like")

    gci = compute_gci_like(img)
    gci_u8 = gci_like_to_uint8(gci)

    out = np.empty((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    out[:, :, 0] = img[:, :, 3]   # NIR
    out[:, :, 1] = img[:, :, 0]   # Red
    out[:, :, 2] = gci_u8         # GCI-like

    return out


def nir_red_hue(img):
    """
    Strategy: NIR, Red, Hue.

    Input:
        Red, Green, Blue, NIR

    Output:
        NIR, Red, Hue

    Meaning:
        Keeps raw NIR and Red while adding visible RGB Hue as a colour-angle
        feature. Hue is derived only from RGB, not from NIR.
    """
    _check_min_bands(img, 4, "nir_red_hue")

    hue = compute_rgb_hue(img)
    hue_u8 = hue_to_uint8(hue)

    out = np.empty((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    out[:, :, 0] = img[:, :, 3]   # NIR
    out[:, :, 1] = img[:, :, 0]   # Red
    out[:, :, 2] = hue_u8         # RGB Hue

    return out


# =============================================================================
# Backward-compatible old strategy
# =============================================================================

def ndvi_like_substitute(img):
    """
    Old strategy kept for backward compatibility.

    Output:
        Red, Green, NDVI-like

    Prefer the newer explicit strategy name:
        nir_red_ndvi_like
    """
    _check_min_bands(img, 4, "ndvi_like_substitute")

    ndvi = compute_ndvi_like(img)
    ndvi_u8 = ndvi_like_to_uint8(ndvi)

    out = img[:, :, [0, 1, 2]].copy()
    out[:, :, 2] = ndvi_u8

    return out


CHANNEL_STRATEGIES = {
    "rgb": rgb,
    "cir_nir_red_green": cir_nir_red_green,
    "nir_red_ndvi_like": nir_red_ndvi_like,
    "nir_red_gci_like": nir_red_gci_like,
    "nir_red_hue": nir_red_hue,

    # Backward-compatible alias / old experiment
    "ndvi_like_substitute": ndvi_like_substitute,
}


def apply_channel_strategy(img, strategy_name):
    """
    Apply selected 3-channel strategy by name.
    """
    if strategy_name not in CHANNEL_STRATEGIES:
        valid = ", ".join(CHANNEL_STRATEGIES.keys())
        raise ValueError(
            f"Unknown channel strategy: {strategy_name}. "
            f"Valid options: {valid}"
        )

    return CHANNEL_STRATEGIES[strategy_name](img)

# =============================================================================
# Flexible multichannel recipes
# =============================================================================

def rgbi(img):
    """
    Recipe: RGBI 4-channel input.

    Output:
        Red, Green, Blue, NIR
    """
    _check_min_bands(img, 4, "rgbi")
    return img[:, :, [0, 1, 2, 3]]


def rgnir3(img):
    """
    Recipe: Red, Green, NIR 3-channel input.

    Input:
        Red, Green, Blue, NIR

    Output:
        Red, Green, NIR

    Meaning:
        Drops Blue and keeps NIR while staying compatible with standard
        3-channel pretrained YOLO models.
    """
    _check_min_bands(img, 4, "rgnir3")
    return img[:, :, [0, 1, 3]]


def nirrg3(img):
    """
    Recipe: NIR, Red, Green 3-channel input.

    Input:
        Red, Green, Blue, NIR

    Output:
        NIR, Red, Green

    Meaning:
        False-colour infrared 3-channel recipe with explicit short name.
        Equivalent band order to cir_nir_red_green / cir.
    """
    _check_min_bands(img, 4, "nirrg3")
    return img[:, :, [3, 0, 1]]


def nir3(img):
    """
    Recipe: NIR-only 3-channel input.

    Input:
        Red, Green, Blue, NIR

    Output:
        NIR, NIR, NIR

    Meaning:
        Uses only the NIR band, duplicated into three channels to stay
        compatible with standard 3-channel pretrained YOLO models.
    """
    _check_min_bands(img, 4, "nir3")

    out = np.empty((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    out[:, :, 0] = img[:, :, 3]
    out[:, :, 1] = img[:, :, 3]
    out[:, :, 2] = img[:, :, 3]

    return out


def ndvi3(img):
    """
    Recipe: NDVI-like only 3-channel input.

    Input:
        Red, Green, Blue, NIR

    Output:
        NDVI-like, NDVI-like, NDVI-like

    Meaning:
        Uses only the NDVI-like feature, duplicated into three channels to stay
        compatible with standard 3-channel pretrained YOLO models.
    """
    _check_min_bands(img, 4, "ndvi3")

    ndvi = compute_ndvi_like(img)
    ndvi_u8 = ndvi_like_to_uint8(ndvi)

    out = np.empty((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    out[:, :, 0] = ndvi_u8
    out[:, :, 1] = ndvi_u8
    out[:, :, 2] = ndvi_u8

    return out


def nirrgb(img):
    """
    Recipe: NIR + RGB 4-channel input.

    Input:
        Red, Green, Blue, NIR

    Output:
        NIR, Red, Green, Blue
    """
    _check_min_bands(img, 4, "nirrgb")
    return img[:, :, [3, 0, 1, 2]]


def rgb_ndvi(img):
    """
    Recipe: RGB + NDVI-like 4-channel input.

    Output:
        Red, Green, Blue, NDVI-like
    """
    _check_min_bands(img, 4, "rgb_ndvi")

    ndvi = compute_ndvi_like(img)
    ndvi_u8 = ndvi_like_to_uint8(ndvi)

    out = np.empty((img.shape[0], img.shape[1], 4), dtype=np.uint8)
    out[:, :, 0] = img[:, :, 0]   # Red
    out[:, :, 1] = img[:, :, 1]   # Green
    out[:, :, 2] = img[:, :, 2]   # Blue
    out[:, :, 3] = ndvi_u8        # NDVI-like

    return out


def ndvirgb(img):
    """
    Recipe: NDVI-like + RGB 4-channel input.

    Input:
        Red, Green, Blue, NIR

    Output:
        NDVI-like, Red, Green, Blue
    """
    _check_min_bands(img, 4, "ndvirgb")

    ndvi = compute_ndvi_like(img)
    ndvi_u8 = ndvi_like_to_uint8(ndvi)

    out = np.empty((img.shape[0], img.shape[1], 4), dtype=np.uint8)
    out[:, :, 0] = ndvi_u8        # NDVI-like
    out[:, :, 1] = img[:, :, 0]   # Red
    out[:, :, 2] = img[:, :, 1]   # Green
    out[:, :, 3] = img[:, :, 2]   # Blue

    return out


def cir_ndvi(img):
    """
    Recipe: CIR + NDVI-like 4-channel input.

    Output:
        NIR, Red, Green, NDVI-like
    """
    _check_min_bands(img, 4, "cir_ndvi")

    ndvi = compute_ndvi_like(img)
    ndvi_u8 = ndvi_like_to_uint8(ndvi)

    out = np.empty((img.shape[0], img.shape[1], 4), dtype=np.uint8)
    out[:, :, 0] = img[:, :, 3]   # NIR
    out[:, :, 1] = img[:, :, 0]   # Red
    out[:, :, 2] = img[:, :, 1]   # Green
    out[:, :, 3] = ndvi_u8        # NDVI-like

    return out


def rgbi_ndvi(img):
    """
    Recipe: RGBI + NDVI-like 5-channel input.

    Output:
        Red, Green, Blue, NIR, NDVI-like
    """
    _check_min_bands(img, 4, "rgbi_ndvi")

    ndvi = compute_ndvi_like(img)
    ndvi_u8 = ndvi_like_to_uint8(ndvi)

    out = np.empty((img.shape[0], img.shape[1], 5), dtype=np.uint8)
    out[:, :, 0] = img[:, :, 0]   # Red
    out[:, :, 1] = img[:, :, 1]   # Green
    out[:, :, 2] = img[:, :, 2]   # Blue
    out[:, :, 3] = img[:, :, 3]   # NIR
    out[:, :, 4] = ndvi_u8        # NDVI-like

    return out




def compute_savi_like(img, L=0.5):
    """
    Compute SAVI-like feature from Red and NIR.

    Formula:
        SAVI-like = ((NIR - Red) / (NIR + Red + L)) * (1 + L)

    Notes:
        Input DOP imagery is uint8 image intensity, not calibrated reflectance.
        Therefore this is a SAVI-like image feature.
    """
    _check_min_bands(img, 4, "compute_savi_like")

    red = img[:, :, 0].astype(np.float32) / 255.0
    nir = img[:, :, 3].astype(np.float32) / 255.0

    return ((nir - red) / (nir + red + L + EPS)) * (1.0 + L)


def savi_like_to_uint8(savi_like):
    """
    Convert SAVI-like values to uint8 [0, 255].

    Mapping:
        -1 -> 0
         0 -> 127.5
        +1 -> 255

    Values outside [-1, 1] are clipped.
    """
    return _scale_range_to_uint8(np.clip(savi_like, -1.0, 1.0), -1.0, 1.0)


def ndvi_like_to_uint8_scaled_0_06(ndvi_like):
    """
    Convert NDVI-like values to uint8 [0, 255] using a contrast window.

    Mapping:
        NDVI <= 0.0 -> 0
        NDVI  = 0.3 -> 127.5
        NDVI >= 0.6 -> 255

    This is our contrast-stretched NDVI channel.
    """
    return _scale_range_to_uint8(ndvi_like, 0.0, 0.6)


def rgsavi4(img):
    """
    Recipe: Red, Green, SAVI-like, NIR.

    Output:
        Red, Green, SAVI-like, NIR
    """
    _check_min_bands(img, 4, "rgsavi4")

    savi = compute_savi_like(img, L=0.5)
    savi_u8 = savi_like_to_uint8(savi)

    out = np.empty((img.shape[0], img.shape[1], 4), dtype=np.uint8)
    out[:, :, 0] = img[:, :, 0]   # Red
    out[:, :, 1] = img[:, :, 1]   # Green
    out[:, :, 2] = savi_u8        # SAVI-like
    out[:, :, 3] = img[:, :, 3]   # NIR

    return out


def rggci4(img):
    """
    Recipe: Red, Green, GCI-like, NIR.

    Output:
        Red, Green, GCI-like, NIR
    """
    _check_min_bands(img, 4, "rggci4")

    gci = compute_gci_like(img)
    gci_u8 = gci_like_to_uint8(gci)

    out = np.empty((img.shape[0], img.shape[1], 4), dtype=np.uint8)
    out[:, :, 0] = img[:, :, 0]   # Red
    out[:, :, 1] = img[:, :, 1]   # Green
    out[:, :, 2] = gci_u8         # GCI-like
    out[:, :, 3] = img[:, :, 3]   # NIR

    return out


def rgndvis06(img):
    """
    Recipe: Red, Green, contrast-stretched NDVI-like, NIR.

    Output:
        Red, Green, NDVI-like scaled from [0.0, 0.6], NIR
    """
    _check_min_bands(img, 4, "rgndvis06")

    ndvi = compute_ndvi_like(img)
    ndvi_u8 = ndvi_like_to_uint8_scaled_0_06(ndvi)

    out = np.empty((img.shape[0], img.shape[1], 4), dtype=np.uint8)
    out[:, :, 0] = img[:, :, 0]   # Red
    out[:, :, 1] = img[:, :, 1]   # Green
    out[:, :, 2] = ndvi_u8        # NDVI-like scaled 0.0 to 0.6
    out[:, :, 3] = img[:, :, 3]   # NIR

    return out


# Add flexible recipe names.
# Existing old names stay valid.
CHANNEL_STRATEGIES.update({
    "cir": cir_nir_red_green,
    "rgbi": rgbi,
    "rgnir3": rgnir3,
    "nirrg3": nirrg3,
    "nir3": nir3,
    "ndvi3": ndvi3,
    "nirrgb": nirrgb,
    "rgb_ndvi": rgb_ndvi,
    "ndvirgb": ndvirgb,
    "cir_ndvi": cir_ndvi,
    "rgbi_ndvi": rgbi_ndvi,

    # New 4-channel vegetation-index recipes:
    "rgsavi4": rgsavi4,
    "rggci4": rggci4,
    "rgndvis06": rgndvis06,
})


def get_channel_count(strategy_name):
    """
    Return number of output channels for a channel strategy / recipe.
    """
    counts = {
        "rgb": 3,
        "cir": 3,
        "cir_nir_red_green": 3,
        "nir_red_ndvi_like": 3,
        "nir_red_gci_like": 3,
        "nir_red_hue": 3,
        "ndvi_like_substitute": 3,
        "rgnir3": 3,
        "nirrg3": 3,
        "nir3": 3,
        "ndvi3": 3,
        "rgbi": 4,
        "nirrgb": 4,
        "rgb_ndvi": 4,
        "ndvirgb": 4,
        "cir_ndvi": 4,
        "rgsavi4": 4,
        "rggci4": 4,
        "rgndvis06": 4,
        "rgbi_ndvi": 5,
    }

    if strategy_name not in counts:
        valid = ", ".join(sorted(counts.keys()))
        raise ValueError(
            f"Unknown channel strategy / recipe: {strategy_name}. "
            f"Valid options: {valid}"
        )

    return counts[strategy_name]
