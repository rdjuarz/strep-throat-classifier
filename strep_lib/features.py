"""
Color channel feature extraction for strep throat classification.

Two feature versions:
- v2: 5 basic channels (saturation, darkness, whiteness, yellowness, redness_ratio)
- v4: v2 + 5 pinkness/inflammation channels (the key improvement)

The pipeline for each image:
1. Compute color channel maps (2D arrays, one per channel)
2. Divide each map into a 14x14 spatial grid
3. Compute per-cell statistics (mean, std) plus global stats
4. Compare against a training set template to get deviation features
5. Concatenate all channel deviations into a single feature vector

The deviation approach means features represent "how different is this image
from the average throat" rather than raw color values. This makes the features
more robust to overall color shifts between cameras.
"""
import cv2
import numpy as np

# Spatial grid size for feature extraction (14x14 = 196 cells per channel)
GRID = 14


def compute_channel_maps_v2(image_bgr):
    """Extract 5 basic color channel maps from a BGR image.

    Each channel captures a different aspect of throat appearance:
    - saturation: color intensity (inflamed tissue tends to be more saturated)
    - darkness: inverse of lightness (darker = deeper tissue or shadow)
    - whiteness: bright + desaturated regions (possible exudate/pus)
    - yellowness: LAB b-channel offset (yellow tones in tissue)
    - redness_ratio: LAB a / L ratio (redness normalized by brightness)

    All channels are Gaussian-blurred to reduce noise from individual pixels.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    l, a, b_ch = cv2.split(lab)
    _, s, v = cv2.split(hsv)

    l_f = l.astype(np.float32)
    a_f = a.astype(np.float32)
    s_f = s.astype(np.float32)
    v_f = v.astype(np.float32)

    channels = {}
    channels["saturation"] = cv2.GaussianBlur(s_f, (15, 15), 0)
    channels["darkness"] = cv2.GaussianBlur(255.0 - l_f, (5, 5), 0)
    channels["whiteness"] = (v_f / 255.0) * (1.0 - s_f / 255.0)
    channels["yellowness"] = cv2.GaussianBlur(
        np.clip(b_ch.astype(np.float32) - 128.0, 0, None), (15, 15), 0)
    l_safe = np.clip(l_f, 1, 255)
    channels["redness_ratio"] = cv2.GaussianBlur(
        (a_f / l_safe) * 100, (15, 15), 0)
    return channels


def compute_channel_maps_v4(image_bgr):
    """Extract v4 channels: v2 + pinkness/inflammation channels.

    The critical insight: pinkness = redness * (1 - saturation)
    - Healthy pink throats: high redness BUT low saturation -> high pinkness
    - Inflamed strep throats: high redness AND high saturation -> low pinkness

    inflammation = redness * saturation (the inverse of pinkness)

    This separation is what pushed accuracy from 66% to 79%. Standard redness
    measures couldn't distinguish "healthy pink" from "inflammatory red" because
    both have high LAB a-channel values.
    """
    channels = compute_channel_maps_v2(image_bgr)

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    l, a, _ = cv2.split(lab)
    _, s, _ = cv2.split(hsv)

    l_f = l.astype(np.float32)
    a_f = a.astype(np.float32)
    s_f = s.astype(np.float32)
    l_safe = np.clip(l_f, 1, 255)
    redness = (a_f / l_safe) * 100
    sat_norm = s_f / 255.0
    inv_sat = 1.0 - sat_norm

    channels["pinkness"] = cv2.GaussianBlur(redness * inv_sat, (15, 15), 0)
    channels["inflammation"] = cv2.GaussianBlur(redness * sat_norm, (15, 15), 0)
    # Ratio of inflammation to pinkness -- higher = more likely strep
    pink_safe = np.clip(channels["pinkness"], 0.01, None)
    channels["inflam_ratio"] = cv2.GaussianBlur(
        channels["inflammation"] / pink_safe, (15, 15), 0)
    # Combined channels for additional signal
    channels["sat_redness"] = cv2.GaussianBlur(
        redness * (0.5 + sat_norm), (15, 15), 0)
    darkness_norm = (255.0 - l_f) / 255.0
    channels["dark_redness"] = cv2.GaussianBlur(
        redness * (0.5 + darkness_norm), (15, 15), 0)
    return channels


def compute_color_profile_features(image_bgr, strep_template, healthy_template):
    """Compute per-pixel distance to class-conditional LAB templates.

    Used by exp08 (color profiles). Each pixel's LAB value is compared to the
    average strep and healthy throat templates. The ratio indicates which
    class the local color is more similar to.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist_strep = np.sqrt(np.mean((lab - strep_template) ** 2, axis=2))
    dist_healthy = np.sqrt(np.mean((lab - healthy_template) ** 2, axis=2))
    channels = {
        "dist_strep": cv2.GaussianBlur(dist_strep, (15, 15), 0),
        "dist_healthy": cv2.GaussianBlur(dist_healthy, (15, 15), 0),
        "dist_ratio": cv2.GaussianBlur(
            dist_healthy / np.clip(dist_strep, 0.01, None), (15, 15), 0),
    }
    return channels


def compute_grid_features(channel_map, grid_size=GRID):
    """Divide a channel map into a grid and compute per-cell statistics.

    For a 14x14 grid: 196 cells x 2 stats (mean, std) = 392 features,
    plus 4 global stats = 396 features per channel.

    The grid captures spatial patterns -- e.g., "the center of the throat
    is redder than the edges" becomes a feature the GBT can learn.
    """
    h, w = channel_map.shape
    cell_h, cell_w = h // grid_size, w // grid_size
    features = []
    for r in range(grid_size):
        for c in range(grid_size):
            patch = channel_map[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
            features.append(float(np.mean(patch)))
            features.append(float(np.std(patch)))
    # Global statistics across the entire channel map
    features.extend([
        float(np.mean(channel_map)),
        float(np.std(channel_map)),
        float(np.mean(np.abs(channel_map))),
        float((channel_map > np.mean(channel_map)).sum() / channel_map.size),
    ])
    return np.array(features, dtype=np.float32)


def build_deviation_features(channel_names, channel_data, template, grid_size=GRID):
    """Build the final feature vector by subtracting the template from each channel.

    The template represents the "average throat" computed from training data.
    Deviation = (this image's channel) - (average channel), so features encode
    how each image differs from the norm rather than raw values.
    """
    img_features = []
    for ch_name in channel_names:
        deviation = channel_data[ch_name] - template[ch_name]
        img_features.append(compute_grid_features(deviation, grid_size))
    return np.concatenate(img_features)


def extract_all_features(images, channel_fn, channel_names=None):
    """Batch-extract channel data from all images.

    Returns a dict mapping channel_name -> array of shape (n_images, H, W),
    plus the list of channel names. The channel_names parameter lets you
    force a specific set of channels (useful when applying a training-set
    channel function to test data).
    """
    all_channel_data = {}
    for i, img in enumerate(images):
        channels = channel_fn(img)
        if channel_names is None:
            channel_names = list(channels.keys())
        for ch in channel_names:
            if ch not in all_channel_data:
                all_channel_data[ch] = []
            all_channel_data[ch].append(channels[ch])
    for ch in all_channel_data:
        all_channel_data[ch] = np.array(all_channel_data[ch])
    return all_channel_data, channel_names
