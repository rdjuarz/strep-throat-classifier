import cv2
import numpy as np

GRID = 14


def compute_channel_maps_v2(image_bgr):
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
    pink_safe = np.clip(channels["pinkness"], 0.01, None)
    channels["inflam_ratio"] = cv2.GaussianBlur(
        channels["inflammation"] / pink_safe, (15, 15), 0)
    channels["sat_redness"] = cv2.GaussianBlur(
        redness * (0.5 + sat_norm), (15, 15), 0)
    darkness_norm = (255.0 - l_f) / 255.0
    channels["dark_redness"] = cv2.GaussianBlur(
        redness * (0.5 + darkness_norm), (15, 15), 0)
    return channels


def compute_color_profile_features(image_bgr, strep_template, healthy_template):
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
    h, w = channel_map.shape
    cell_h, cell_w = h // grid_size, w // grid_size
    features = []
    for r in range(grid_size):
        for c in range(grid_size):
            patch = channel_map[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
            features.append(float(np.mean(patch)))
            features.append(float(np.std(patch)))
    features.extend([
        float(np.mean(channel_map)),
        float(np.std(channel_map)),
        float(np.mean(np.abs(channel_map))),
        float((channel_map > np.mean(channel_map)).sum() / channel_map.size),
    ])
    return np.array(features, dtype=np.float32)


def build_deviation_features(channel_names, channel_data, template, grid_size=GRID):
    img_features = []
    for ch_name in channel_names:
        deviation = channel_data[ch_name] - template[ch_name]
        img_features.append(compute_grid_features(deviation, grid_size))
    return np.concatenate(img_features)


def extract_all_features(images, channel_fn, channel_names=None):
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
