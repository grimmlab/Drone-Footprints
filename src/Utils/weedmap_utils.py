import numpy as np
from skimage.color import rgb2hsv
import onnxruntime
from numpy.lib.stride_tricks import as_strided
from torch.utils.data import Dataset, DataLoader
from skimage.exposure import rescale_intensity, equalize_adapthist
import torch

def color_image(img, maize_coords_local):
    for coord in maize_coords_local:
        img[coord[1]:coord[3], coord[0]:coord[2]] = 128
    return img

def detect_maize_plants(padded_patch, model_path):
    options = onnxruntime.SessionOptions()
    options.enable_profiling=True
    session = onnxruntime.InferenceSession(model_path, sess_options=options, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    dets = session.run(None, {input_name: padded_patch})

    det_out = dets[0][0]
    conf_thres = 0.2
    boxes_input_xyxy = det_out[:, 0:4]
    scores = det_out[:, 4]
    keep = scores >= conf_thres

    boxes_input_xyxy = boxes_input_xyxy[keep]

    # Clip to model-input bounds
    boxes_input_xyxy = clip_boxes(boxes_input_xyxy.copy(), 1024, 1024)
    maize_coords_local = np.round(boxes_input_xyxy,0).astype(np.uint16)
    return maize_coords_local

def get_green_hsv(img):
    hsv_img = rgb2hsv(img)
    h = hsv_img[:, :, 0]
    s = hsv_img[:, :, 1]
    v = hsv_img[:, :, 2]

    h_mask = (h > 0.15) & (h < 0.55)
    s_mask = s > 0.1
    v_mask = v > 0.1
    green_mask = h_mask & s_mask & v_mask
    return green_mask.astype(np.uint8)


def clip_boxes(boxes, w, h):
    boxes[..., [0, 2]] = np.clip(boxes[..., [0, 2]], 0, w - 1)
    boxes[..., [1, 3]] = np.clip(boxes[..., [1, 3]], 0, h - 1)
    return boxes


def fold_2d_no_overlap(patches, target_shape, original_shape):
    """
    Efficiently reconstructs a 2D array from non-overlapping patches.

    Args:
        patches: Array of shape (N, window_size, window_size)
        original_shape: Tuple (W, H) of the target array.
                        W and H must be multiples of window_size.
    """
    W, H = target_shape
    N, window_w, window_h = patches.shape

    # 1. Calculate how many windows fit across the width and height
    n_w = W // window_w
    n_h = H // window_h

    # 2. Reshape to a 4D grid of patches: (n_w, n_h, window_w, window_h)
    # This matches the 'view' shape before it was flattened in unfold_2d_safe
    grid = patches.reshape(n_w, n_h, window_w, window_h)

    # 3. Swap axes to bring window dimensions next to their grid counterparts
    # Current: (n_w, n_h, window_w, window_h)
    # Target:  (n_w, window_w, n_h, window_h)
    transposed = grid.transpose(0, 2, 1, 3)

    # 4. Reshape into the final 2D image
    return transposed.reshape(W, H)[:original_shape[0],:original_shape[1]]

def unfold_rgb(img, window_size, stride):
    """
    Input shape: (H, W, C)
    Output shape: (N, window_size, window_size, C)
    """
    arr = np.ascontiguousarray(img)
    H, W, C = arr.shape
    s0, s1, s2 = arr.strides
    n_h = (H - window_size) // stride + 1
    n_w = (W - window_size) // stride + 1
    new_shape = (n_h, n_w, window_size, window_size, C)
    new_strides = (stride * s0, stride * s1, s0, s1, s2)
    view = as_strided(arr, shape=new_shape, strides=new_strides)
    return view.reshape(-1, window_size, window_size, C)

def calc_padded(original, pad_multiple):
    if original % pad_multiple == 0:
        padded_value = original
    else:
        padded_value = ((original // pad_multiple) + 1) * pad_multiple
    return padded_value

def pad_image(img, slc_size):
    """
    Pads image to multiples of slc_size.
    :param img: original image
    :param slc_size:
    :return: padded image with correct shape
    """
    width, height, ch = img.shape
    padded_width = calc_padded(width, slc_size)
    padded_height = calc_padded(height, slc_size)

    # print(f"Padding {(width, height)} to {(padded_width, padded_height)}")
    padded_img = np.zeros((padded_width, padded_height, ch), dtype=np.uint8)
    padded_img[:width, :height, :] = img
    return padded_img


def process_loader(session, dataset, batch_size, conf_thres, target_shape, original_shape):
    input_name = session.get_inputs()[0].name
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=2, pin_memory=False, shuffle=False)
    blank = np.zeros(dataset.img.shape[:3], dtype=np.uint8)
    for imgs, idc, plantmap_patch in loader:
        patches = torch.transpose(imgs, 3, 1).numpy().astype(np.float32)
        dets = session.run(None, {input_name: patches})
        det_out_batch = dets[0]
        for det_out, idx, plantmap in zip(det_out_batch, idc, plantmap_patch):
            boxes_input_xyxy = det_out[:, 0:4]
            scores = det_out[:, 4]
            keep = scores >= conf_thres
            boxes_input_xyxy = boxes_input_xyxy[keep]
            boxes_input_xyxy = clip_boxes(boxes_input_xyxy.copy(), 1024, 1024)
            maize_coords_local = np.round(boxes_input_xyxy, 0).astype(np.uint16)
            blank[idx] = plantmap.numpy().copy()
            for coord in maize_coords_local:
                blank[idx, coord[0]:coord[2], coord[1]:coord[3]] = 2

    test = fold_2d_no_overlap(blank, target_shape, original_shape)
    return test

class DroneFootprintDataset(Dataset):
    def __init__(self, img, slc_size):
        padded_img = pad_image(img, slc_size)
        self.img = unfold_rgb(padded_img/255.0, slc_size, slc_size)
        self.idc = list(range(self.img.shape[0]))

    def __len__(self):
        return len(self.img)

    def __getitem__(self, idx):
        img_intensity = rescale_intensity(self.img[idx]/255.0)
        img_clahe = equalize_adapthist(img_intensity)
        plantmap_patch = get_green_hsv(img_clahe)
        return self.img[idx], self.idc[idx], plantmap_patch*1