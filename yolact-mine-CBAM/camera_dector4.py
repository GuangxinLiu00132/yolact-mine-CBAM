import datetime
from data import COCODetection, get_label_map, MEANS, COLORS
from yolact import Yolact
from utils.augmentations import BaseTransform, FastBaseTransform, Resize
from utils.functions import MovingAverage, ProgressBar
from layers.box_utils import jaccard, center_size, mask_iou
from utils import timer
from utils.functions import SavePath
from layers.output_utils import postprocess, undo_image_transformation
import pycocotools
from data import cfg, set_cfg, set_dataset
import torch
import torch.backends.cudnn as cudnn
from torch.autograd import Variable
import argparse
import random
import cProfile
import pickle
import json
import os
from collections import defaultdict
from pathlib import Path
from collections import OrderedDict
from PIL import Image
import sys
from PyQt5.QtWidgets import QMainWindow, QApplication, QLabel, QPushButton, QVBoxLayout, QWidget, QLineEdit, \
    QFileDialog, QHBoxLayout
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QThread, pyqtSignal, pyqtSlot, QTimer, QMutex, QMutexLocker, QWaitCondition
import pyrealsense2 as rs
from QTdetector_maduo import create_layout
from multiprocessing.pool import ThreadPool
from queue import Queue
from jixiebi_socket.robot_controller import *
from scipy.spatial.transform import Rotation as R
import cv2
import open3d as o3d
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
import math
import concurrent.futures


def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='YOLACT COCO Evaluation')
    parser.add_argument('--trained_model',
                        default='weights/ssd300_mAP_77.43_v2.pth', type=str,
                        help='Trained state_dict file path to open. If "interrupt", this will open the interrupt file.')
    parser.add_argument('--top_k', default=10, type=int,
                        help='Further restrict the number of predictions to parse')
    parser.add_argument('--cuda', default=True, type=str2bool,
                        help='Use cuda to evaulate model')
    parser.add_argument('--fast_nms', default=True, type=str2bool,
                        help='Whether to use a faster, but not entirely correct version of NMS.')
    parser.add_argument('--cross_class_nms', default=False, type=str2bool,
                        help='Whether compute NMS cross-class or per-class.')
    parser.add_argument('--display_masks', default=True, type=str2bool,
                        help='Whether or not to display masks over bounding boxes')
    parser.add_argument('--display_bboxes', default=True, type=str2bool,
                        help='Whether or not to display bboxes around masks')
    parser.add_argument('--display_text', default=True, type=str2bool,
                        help='Whether or not to display text (class [score])')
    parser.add_argument('--display_scores', default=True, type=str2bool,
                        help='Whether or not to display scores in addition to classes')
    parser.add_argument('--display', dest='display', action='store_true',
                        help='Display qualitative results instead of quantitative ones.')
    parser.add_argument('--shuffle', dest='shuffle', action='store_true',
                        help='Shuffles the images when displaying them. Doesn\'t have much of an effect when display is off though.')
    parser.add_argument('--ap_data_file', default='results/ap_data.pkl', type=str,
                        help='In quantitative mode, the file to save detections before calculating mAP.')
    parser.add_argument('--resume', dest='resume', action='store_true',
                        help='If display not set, this resumes mAP calculations from the ap_data_file.')
    parser.add_argument('--max_images', default=-1, type=int,
                        help='The maximum number of images from the dataset to consider. Use -1 for all.')
    parser.add_argument('--output_coco_json', dest='output_coco_json', action='store_true',
                        help='If display is not set, instead of processing IoU values, this just dumps detections into the coco json file.')
    parser.add_argument('--bbox_det_file', default='results/bbox_detections.json', type=str,
                        help='The output file for coco bbox results if --coco_results is set.')
    parser.add_argument('--mask_det_file', default='results/mask_detections.json', type=str,
                        help='The output file for coco mask results if --coco_results is set.')
    parser.add_argument('--config', default=None,
                        help='The config object to use.')
    parser.add_argument('--output_web_json', dest='output_web_json', action='store_true',
                        help='If display is not set, instead of processing IoU values, this dumps detections for usage with the detections viewer web thingy.')
    parser.add_argument('--web_det_path', default='web/dets/', type=str,
                        help='If output_web_json is set, this is the path to dump detections into.')
    parser.add_argument('--no_bar', dest='no_bar', action='store_true',
                        help='Do not output the status bar. This is useful for when piping to a file.')
    parser.add_argument('--display_lincomb', default=False, type=str2bool,
                        help='If the config uses lincomb masks, output a visualization of how those masks are created.')
    parser.add_argument('--benchmark', default=False, dest='benchmark', action='store_true',
                        help='Equivalent to running display mode but without displaying an image.')
    parser.add_argument('--no_sort', default=False, dest='no_sort', action='store_true',
                        help='Do not sort images by hashed image ID.')
    parser.add_argument('--seed', default=None, type=int,
                        help='The seed to pass into random.seed. Note: this is only really for the shuffle and does not (I think) affect cuda stuff.')
    parser.add_argument('--mask_proto_debug', default=False, dest='mask_proto_debug', action='store_true',
                        help='Outputs stuff for scripts/compute_mask.py.')
    parser.add_argument('--no_crop', default=False, dest='crop', action='store_false',
                        help='Do not crop output masks with the predicted bounding box.')
    parser.add_argument('--image', default=None, type=str,
                        help='A path to an image to use for display.')
    parser.add_argument('--depth_image', default=None, type=str,
                        help='A path to a depth image to use for display.')
    parser.add_argument('--images', default=None, type=str,
                        help='An input folder of images and output folder to save detected images. Should be in the format input->output.')
    parser.add_argument('--video', default=None, type=str,
                        help='A path to a video to evaluate on. Passing in a number will use that index webcam.')
    parser.add_argument('--video_multiframe', default=1, type=int,
                        help='The number of frames to evaluate in parallel to make videos play at higher fps.')
    parser.add_argument('--score_threshold', default=0.5, type=float,
                        help='Detections with a score under this threshold will not be considered. This currently only works in display mode.')
    parser.add_argument('--dataset', default=None, type=str,
                        help='If specified, override the dataset specified in the config with this one (example: coco2017_dataset).')
    parser.add_argument('--detect', default=False, dest='detect', action='store_true',
                        help='Don\'t evauluate the mask branch at all and only do object detection. This only works for --display and --benchmark.')
    parser.add_argument('--display_fps', default=False, dest='display_fps', action='store_true',
                        help='When displaying / saving video, draw the FPS on the frame')
    parser.add_argument('--emulate_playback', default=False, dest='emulate_playback', action='store_true',
                        help='When saving a video, emulate the framerate that you\'d get running in real-time mode.')

    parser.set_defaults(no_bar=False, display=False, resume=False, output_coco_json=False, output_web_json=False,
                        shuffle=False,
                        benchmark=False, no_sort=False, no_hash=False, mask_proto_debug=False, crop=True, detect=False,
                        display_fps=False,
                        emulate_playback=False)

    global args
    args = parser.parse_args(argv)

    if args.output_web_json:
        args.output_coco_json = True

    if args.seed is not None:
        random.seed(args.seed)


iou_thresholds = [x / 100 for x in range(50, 100, 5)]
coco_cats = {}  # Call prep_coco_cats to fill this
coco_cats_inv = {}
color_cache = defaultdict(lambda: {})

def compute_box_iou(box1, box2):
    """计算两个边界框的 IOU（交并比）"""
    x1, y1, x2, y2 = box1
    x1_, y1_, x2_, y2_ = box2

    # 计算交集
    inter_x1 = max(x1, x1_)
    inter_y1 = max(y1, y1_)
    inter_x2 = min(x2, x2_)
    inter_y2 = min(y2, y2_)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # 计算各自的面积
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2_ - x1_) * (y2_ - y1_)

    # 计算 IOU
    iou = inter_area / (area1 + area2 - inter_area)
    return iou


def remove_duplicate_detections(classes, scores, boxes, masks, iou_threshold=0.7):
    """
    通过 `boxes` 计算 IOU，去除高度重叠的检测结果，保留置信度最高的检测结果。
    同时，如果 mask 的最小外接 OBB 包围框的长宽比在 0.8-1.2 之间，也进行删除。

    :param classes: 目标类别列表
    :param scores: 目标置信度列表
    :param boxes: 目标边界框列表 (NumPy 数组)
    :param masks: 目标掩码列表
    :param iou_threshold: IOU 阈值，超过该阈值的检测结果视为重复
    :return: 过滤后的 classes, scores, boxes, masks
    """
    if len(scores) == 0:
        return classes, scores, boxes, masks

    if isinstance(masks, torch.Tensor):
        masks1 = masks.cpu().numpy()

    # 按置信度降序排序
    sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    filtered_classes = []
    filtered_scores = []
    filtered_boxes = []
    filtered_masks = []
    used = set()  # 记录已去重的索引

    for i in sorted_indices:
        if i in used:
            continue  # 跳过已删除的目标

        # 计算 mask 的最小外接旋转矩形（OBB）
        mask = masks1[i].astype(np.uint8)  # 转换为 uint8 类型
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            rect = cv2.minAreaRect(contours[0])  # 计算最小外接矩形（OBB）
            (cx, cy), (w, h), angle = rect  # 获取 OBB 的尺寸和角度
            aspect_ratio = max(w, h) / (min(w, h) + 1e-6)  # 避免除零错误

            if 0.8 <= aspect_ratio <= 1.2:
                used.add(i)  # 长宽比在 0.8-1.2 之间的目标删除
                continue

        filtered_classes.append(classes[i])
        filtered_scores.append(scores[i])
        filtered_boxes.append(boxes[i])
        filtered_masks.append(masks1[i])

        # 计算 IOU，移除重复的低置信度目标
        for j in sorted_indices:
            if j in used or i == j:
                continue
            iou = compute_box_iou(boxes[i], boxes[j])
            if iou > iou_threshold:
                used.add(j)  # 标记为已删除

    filtered_boxes = np.array(filtered_boxes)
    filtered_masks = np.array(filtered_masks)
    # 将 `filtered_masks` 转回 PyTorch Tensor
    filtered_masks = torch.from_numpy(filtered_masks).to(masks.device)

    return filtered_classes, filtered_scores, filtered_boxes, filtered_masks


def prep_display(dets_out, img, depth, h, w, undo_transform=True, class_color=False, mask_alpha=0.45, fps_str=''):
    """
    Note: If undo_transform=False then im_h and im_w are allowed to be None.
    """
    color_image = img
    depth_image = depth
    if undo_transform:
        img_numpy = undo_image_transformation(img, w, h)
        img_gpu = torch.Tensor(img_numpy).cuda()
    else:
        img_gpu = img / 255.0
        h, w, _ = img.shape

    with timer.env('Postprocess'):
        save = cfg.rescore_bbox
        cfg.rescore_bbox = True
        t = postprocess(dets_out, w, h, visualize_lincomb=args.display_lincomb,
                        crop_masks=args.crop,
                        score_threshold=args.score_threshold)
        cfg.rescore_bbox = save

    with timer.env('Copy'):
        idx = t[1].argsort(0, descending=True)[:args.top_k]

        if cfg.eval_mask_branch:
            masks = t[3][idx]
        classes, scores, boxes = [x[idx].cpu().numpy() for x in t[:3]]

    num_dets_to_consider = min(args.top_k, classes.shape[0])
    for j in range(num_dets_to_consider):
        if scores[j] < args.score_threshold:
            num_dets_to_consider = j
            break
    if num_dets_to_consider > 0:
        # 获取类别、置信度、边界框
        masks = masks[:num_dets_to_consider, :, :]  # 仍然保持 GPU 张量
        classes, scores, boxes = classes[:num_dets_to_consider], scores[:num_dets_to_consider], boxes[
                                                                                                :num_dets_to_consider]
        # 先去除高度重叠的目标（使用 `boxes`）
        classes, scores, boxes, masks = remove_duplicate_detections(classes, scores, boxes, masks, iou_threshold=0.7)
        # 过滤后的检测数量
        num_dets_to_consider = len(scores)
    def get_color(j, on_gpu=None):
        global color_cache
        color_idx = (classes[j] * 5 if class_color else j * 5) % len(COLORS)

        if on_gpu is not None and color_idx in color_cache[on_gpu]:
            return color_cache[on_gpu][color_idx]
        else:
            color = COLORS[color_idx]
            if not undo_transform:
                color = (color[2], color[1], color[0])
            if on_gpu is not None:
                color = torch.Tensor(color).to(on_gpu).float() / 255.
                color_cache[on_gpu][color_idx] = color
            return color

    def rotation_matrix_to_euler_angles(R):
        """
        将旋转矩阵转换为欧拉角（ZYX顺序）。
        """
        sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        singular = sy < 1e-6
        if not singular:
            x = np.arctan2(R[2, 1], R[2, 2])
            y = np.arctan2(-R[2, 0], sy)
            z = np.arctan2(R[1, 0], R[0, 0])
        else:
            x = np.arctan2(-R[1, 2], R[1, 1])
            y = np.arctan2(-R[2, 0], sy)
            z = 0
        return np.degrees(np.array([x, y, z]))
    def filter_extreme_aligned_points(aligned_points, percentile=98):
        """
        在对齐坐标系下，去除沿Z轴方向的极端点
        """
        # 只考虑Z轴方向
        z_values = aligned_points[:, 2]

        # 计算Z轴的上限和下限
        upper_bound = np.percentile(z_values, percentile)
        lower_bound = np.percentile(z_values, 100 - percentile)

        # 过滤出Z轴在上限和下限范围内的点
        mask = (z_values >= lower_bound) & (z_values <= upper_bound)

        return aligned_points[mask]
    def compute_obb_pca(points):
        """
        计算3D点云的最小定向包围盒（OBB），基于PCA分析。

        参数:
            points (numpy.ndarray): 形状为 (N, 3) 的 3D 点云数据。

        返回:
            center (numpy.ndarray): 包围盒的中心 (3,)
            extents (numpy.ndarray): OBB的尺寸 (3,)
            rotation (numpy.ndarray): 旋转矩阵 (3,3)
        """
        if points.shape[1] != 3:
            raise ValueError("输入点云必须为3D坐标点 (N,3)")

        # 计算均值，将点云居中
        centroid = np.mean(points, axis=0)
        centered_points = points - centroid
        # 计算协方差矩阵并进行SVD分解
        cov_matrix = np.cov(centered_points, rowvar=False)
        U0, S0, Vt0 = np.linalg.svd(cov_matrix)
        # 主轴方向作为旋转矩阵
        rotation = U0
        # 变换点云，使其与坐标轴对齐
        aligned_points = np.dot(centered_points, rotation)
        # 过滤极端点
        aligned_points = filter_extreme_aligned_points(aligned_points)
        # 计算点云在新坐标系中的最小/最大范围
        min_bounds = np.min(aligned_points, axis=0)
        max_bounds = np.max(aligned_points, axis=0)
        # 计算包围盒中心点和尺寸
        extents = max_bounds - min_bounds
        center_aligned = (min_bounds + max_bounds) / 2.0
        center = np.dot(center_aligned, rotation.T) + centroid
        # 计算下表面中点（即包围盒的顶部中心）
        top_center_aligned = np.array(center_aligned)
        top_center_aligned[2] = min_bounds[2]  # 下表面对应Z轴的最大值
        # 将上表面中点从对齐坐标系转换回原始坐标系
        filtered_points = np.dot(aligned_points, rotation.T) + centroid
        top_center = np.dot(top_center_aligned, rotation.T) + centroid

        return center, extents, rotation, top_center, filtered_points

    def process_target(j, img_numpy, masks, classes, scores, cfg, args, depth_image):
        mask = masks[j, :, :, 0]
        mask = (mask * 255).byte().cpu().numpy()
        # 确保掩码图和深度图尺寸一致
        if mask.shape != depth.shape:
            raise ValueError("掩码图和深度图尺寸不一致")
        # 将掩码图二值化
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        # 进行高斯模糊
        mask_blurred = cv2.GaussianBlur(mask, (21, 21), 0)
        # 对模糊后的图像进行二值化
        _, mask_smooth = cv2.threshold(mask_blurred, 127, 255, cv2.THRESH_BINARY)
        mask_blurred = cv2.GaussianBlur(mask_blurred, (21, 21), 0)
        # 对模糊后的图像进行二值化
        _, mask_smooth1 = cv2.threshold(mask_blurred, 127, 255, cv2.THRESH_BINARY)
        # 使用掩码对深度图进行裁剪
        cropped_depth = cv2.bitwise_and(depth, depth, mask=mask_smooth1)
        # 创建深度图的点云
        depth_image = o3d.geometry.Image(cropped_depth)
        # 获取深度图的尺寸
        height, width = cropped_depth.shape
        # 创建内参矩阵（假设相机内参已知）
        fx = 642.878
        fy = 642.326  # 焦距
        cx = 663.039
        cy = 358.054
        intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, cx, cy)
        # 从深度图生成点云
        depth_image_o3d = o3d.geometry.Image(depth_image)
        point_cloud = o3d.geometry.PointCloud.create_from_depth_image(depth_image_o3d, intrinsic)
        # 对点云进行体素下采样
        point_cloud = point_cloud.voxel_down_sample(voxel_size=0.004)
        # 统计滤波去除离群点
        cl, ind = point_cloud.remove_statistical_outlier(nb_neighbors=50, std_ratio=1)
        point_cloud = point_cloud.select_by_index(ind)
        # 半径滤波
        point_cloud, ind = point_cloud.remove_radius_outlier(nb_points=35, radius=0.02)
        point_cloud = point_cloud.select_by_index(ind)
        points = np.asarray(point_cloud.points)
        center, extents, rotation, top_center, filtered_points = compute_obb_pca(points)
        RPY = rotation_matrix_to_euler_angles(rotation)

        center_x, center_y, center_z = top_center
        rx, ry, rz = RPY
        # if rz > 180:
        #     rz -= 360
        # elif rz <= -180:
        #     rz += 180
        u = round((fx * center_x) / center_z + cx)
        v = round((fy * center_y) / center_z + cy)

        if args.display_text:
            _class = cfg.dataset.class_names[classes[j]]
            score = scores[j]
            text_str = f'{_class}: {score:.2f}' if args.display_scores else _class
            text_w, text_h = cv2.getTextSize(text_str, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)[0]
            cv2.putText(img_numpy, text_str, (u - text_w // 2, v - 15), cv2.FONT_HERSHEY_DUPLEX,
                        0.6, [255, 255, 255], 1, cv2.LINE_AA)

        if len(center) > 0:
            # # 在图像上绘制 (center_x, center_y) 点
            # cv2.circle(img_numpy, (u, v), 5, [0, 0, 255], -1)  # 红色的圆点，半径为5像素
            # cv2.putText(img_numpy, f'X: {x:.3f}m, Y: {y:.3f}m, Z: {z:.3f}m', (u, v + 15),
            #             cv2.FONT_HERSHEY_DUPLEX, 0.6, [255, 255, 255], 1, cv2.LINE_AA)
            return {
                'class': _class,
                'score': score,
                'coords': (center_x, center_y, center_z),
                'pixel': (u,v),
                'angle': (rx, ry, rz)
            }
        else:
            return None

    results = []

    if args.display_masks and cfg.eval_mask_branch and num_dets_to_consider > 0:
        masks = masks[:num_dets_to_consider, :, :, None]
        colors = torch.cat(
            [get_color(j, on_gpu=img_gpu.device.index).view(1, 1, 1, 3) for j in range(num_dets_to_consider)], dim=0)
        masks_color = masks.repeat(1, 1, 1, 3) * colors * mask_alpha
        inv_alph_masks = masks * (-mask_alpha) + 1

        masks_color_summand = masks_color[0]
        if num_dets_to_consider > 1:
            inv_alph_cumul = inv_alph_masks[:(num_dets_to_consider - 1)].cumprod(dim=0)
            masks_color_cumul = masks_color[1:] * inv_alph_cumul
            masks_color_summand += masks_color_cumul.sum(dim=0)

        img_gpu = img_gpu * inv_alph_masks.prod(dim=0) + masks_color_summand

    if args.display_fps:
        font_face = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.6
        font_thickness = 1

        text_w, text_h = cv2.getTextSize(fps_str, font_face, font_scale, font_thickness)[0]
        img_gpu[0:text_h + 8, 0:text_w + 8] *= 0.6  # 1 - Box alpha

    img_numpy = (img_gpu * 255).byte().cpu().numpy()

    if args.display_fps:
        text_pt = (4, text_h + 2)
        text_color = [255, 255, 255]
        cv2.putText(img_numpy, fps_str, text_pt, cv2.FONT_HERSHEY_DUPLEX, 0.6, text_color, 1, cv2.LINE_AA)

    if num_dets_to_consider == 0:
        return img_numpy, results

    if args.display_text or args.display_bboxes:
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = [executor.submit(process_target, j, img_numpy, masks, classes, scores, cfg, args, depth_image)
                       for j in reversed(range(num_dets_to_consider))]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                if result:
                    results.append(result)

    return img_numpy, results

def prep_benchmark(dets_out, h, w):
    with timer.env('Postprocess'):
        t = postprocess(dets_out, w, h, crop_masks=args.crop, score_threshold=args.score_threshold)

    with timer.env('Copy'):
        classes, scores, boxes, masks = [x[:args.top_k] for x in t]
        if isinstance(scores, list):
            box_scores = scores[0].cpu().numpy()
            mask_scores = scores[1].cpu().numpy()
        else:
            scores = scores.cpu().numpy()
        classes = classes.cpu().numpy()
        boxes = boxes.cpu().numpy()
        masks = masks.cpu().numpy()

    with timer.env('Sync'):
        # Just in case
        torch.cuda.synchronize()


def prep_coco_cats():
    """ Prepare inverted table for category id lookup given a coco cats object. """
    for coco_cat_id, transformed_cat_id_p1 in get_label_map().items():
        transformed_cat_id = transformed_cat_id_p1 - 1
        coco_cats[transformed_cat_id] = coco_cat_id
        coco_cats_inv[coco_cat_id] = transformed_cat_id


def get_coco_cat(transformed_cat_id):
    """ transformed_cat_id is [0,80) as indices in cfg.dataset.class_names """
    return coco_cats[transformed_cat_id]


def get_transformed_cat(coco_cat_id):
    """ transformed_cat_id is [0,80) as indices in cfg.dataset.class_names """
    return coco_cats_inv[coco_cat_id]


class Detections:

    def __init__(self):
        self.bbox_data = []
        self.mask_data = []

    def add_bbox(self, image_id: int, category_id: int, bbox: list, score: float):
        """ Note that bbox should be a list or tuple of (x1, y1, x2, y2) """
        bbox = [bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]]

        # Round to the nearest 10th to avoid huge file sizes, as COCO suggests
        bbox = [round(float(x) * 10) / 10 for x in bbox]

        self.bbox_data.append({
            'image_id': int(image_id),
            'category_id': get_coco_cat(int(category_id)),
            'bbox': bbox,
            'score': float(score)
        })

    def add_mask(self, image_id: int, category_id: int, segmentation: np.ndarray, score: float):
        """ The segmentation should be the full mask, the size of the image and with size [h, w]. """
        rle = pycocotools.mask.encode(np.asfortranarray(segmentation.astype(np.uint8)))
        rle['counts'] = rle['counts'].decode('ascii')  # json.dump doesn't like bytes strings

        self.mask_data.append({
            'image_id': int(image_id),
            'category_id': get_coco_cat(int(category_id)),
            'segmentation': rle,
            'score': float(score)
        })

    def dump(self):
        dump_arguments = [
            (self.bbox_data, args.bbox_det_file),
            (self.mask_data, args.mask_det_file)
        ]

        for data, path in dump_arguments:
            with open(path, 'w') as f:
                json.dump(data, f)

    def dump_web(self):
        """ Dumps it in the format for my web app. Warning: bad code ahead! """
        config_outs = ['preserve_aspect_ratio', 'use_prediction_module',
                       'use_yolo_regressors', 'use_prediction_matching',
                       'train_masks']

        output = {
            'info': {
                'Config': {key: getattr(cfg, key) for key in config_outs},
            }
        }

        image_ids = list(set([x['image_id'] for x in self.bbox_data]))
        image_ids.sort()
        image_lookup = {_id: idx for idx, _id in enumerate(image_ids)}

        output['images'] = [{'image_id': image_id, 'dets': []} for image_id in image_ids]

        # These should already be sorted by score with the way prep_metrics works.
        for bbox, mask in zip(self.bbox_data, self.mask_data):
            image_obj = output['images'][image_lookup[bbox['image_id']]]
            image_obj['dets'].append({
                'score': bbox['score'],
                'bbox': bbox['bbox'],
                'category': cfg.dataset.class_names[get_transformed_cat(bbox['category_id'])],
                'mask': mask['segmentation'],
            })

        with open(os.path.join(args.web_det_path, '%s.json' % cfg.name), 'w') as f:
            json.dump(output, f)


def _mask_iou(mask1, mask2, iscrowd=False):
    with timer.env('Mask IoU'):
        ret = mask_iou(mask1, mask2, iscrowd)
    return ret.cpu()


def _bbox_iou(bbox1, bbox2, iscrowd=False):
    with timer.env('BBox IoU'):
        ret = jaccard(bbox1, bbox2, iscrowd)
    return ret.cpu()


def prep_metrics(ap_data, dets, img, gt, gt_masks, h, w, num_crowd, image_id, detections: Detections = None):
    """ Returns a list of APs for this image, with each element being for a class  """
    if not args.output_coco_json:
        with timer.env('Prepare gt'):
            gt_boxes = torch.Tensor(gt[:, :4])
            gt_boxes[:, [0, 2]] *= w
            gt_boxes[:, [1, 3]] *= h
            gt_classes = list(gt[:, 4].astype(int))
            gt_masks = torch.Tensor(gt_masks).view(-1, h * w)

            if num_crowd > 0:
                split = lambda x: (x[-num_crowd:], x[:-num_crowd])
                crowd_boxes, gt_boxes = split(gt_boxes)
                crowd_masks, gt_masks = split(gt_masks)
                crowd_classes, gt_classes = split(gt_classes)

    with timer.env('Postprocess'):
        classes, scores, boxes, masks = postprocess(dets, w, h, crop_masks=args.crop,
                                                    score_threshold=args.score_threshold)

        if classes.size(0) == 0:
            return

        classes = list(classes.cpu().numpy().astype(int))
        if isinstance(scores, list):
            box_scores = list(scores[0].cpu().numpy().astype(float))
            mask_scores = list(scores[1].cpu().numpy().astype(float))
        else:
            scores = list(scores.cpu().numpy().astype(float))
            box_scores = scores
            mask_scores = scores
        masks = masks.view(-1, h * w).cuda()
        boxes = boxes.cuda()

    if args.output_coco_json:
        with timer.env('JSON Output'):
            boxes = boxes.cpu().numpy()
            masks = masks.view(-1, h, w).cpu().numpy()
            for i in range(masks.shape[0]):
                # Make sure that the bounding box actually makes sense and a mask was produced
                if (boxes[i, 3] - boxes[i, 1]) * (boxes[i, 2] - boxes[i, 0]) > 0:
                    detections.add_bbox(image_id, classes[i], boxes[i, :], box_scores[i])
                    detections.add_mask(image_id, classes[i], masks[i, :, :], mask_scores[i])
            return

    with timer.env('Eval Setup'):
        num_pred = len(classes)
        num_gt = len(gt_classes)

        mask_iou_cache = _mask_iou(masks, gt_masks)
        bbox_iou_cache = _bbox_iou(boxes.float(), gt_boxes.float())

        if num_crowd > 0:
            crowd_mask_iou_cache = _mask_iou(masks, crowd_masks, iscrowd=True)
            crowd_bbox_iou_cache = _bbox_iou(boxes.float(), crowd_boxes.float(), iscrowd=True)
        else:
            crowd_mask_iou_cache = None
            crowd_bbox_iou_cache = None

        box_indices = sorted(range(num_pred), key=lambda i: -box_scores[i])
        mask_indices = sorted(box_indices, key=lambda i: -mask_scores[i])

        iou_types = [
            ('box', lambda i, j: bbox_iou_cache[i, j].item(),
             lambda i, j: crowd_bbox_iou_cache[i, j].item(),
             lambda i: box_scores[i], box_indices),
            ('mask', lambda i, j: mask_iou_cache[i, j].item(),
             lambda i, j: crowd_mask_iou_cache[i, j].item(),
             lambda i: mask_scores[i], mask_indices)
        ]

    timer.start('Main loop')
    for _class in set(classes + gt_classes):
        ap_per_iou = []
        num_gt_for_class = sum([1 for x in gt_classes if x == _class])

        for iouIdx in range(len(iou_thresholds)):
            iou_threshold = iou_thresholds[iouIdx]

            for iou_type, iou_func, crowd_func, score_func, indices in iou_types:
                gt_used = [False] * len(gt_classes)

                ap_obj = ap_data[iou_type][iouIdx][_class]
                ap_obj.add_gt_positives(num_gt_for_class)

                for i in indices:
                    if classes[i] != _class:
                        continue

                    max_iou_found = iou_threshold
                    max_match_idx = -1
                    for j in range(num_gt):
                        if gt_used[j] or gt_classes[j] != _class:
                            continue

                        iou = iou_func(i, j)

                        if iou > max_iou_found:
                            max_iou_found = iou
                            max_match_idx = j

                    if max_match_idx >= 0:
                        gt_used[max_match_idx] = True
                        ap_obj.push(score_func(i), True)
                    else:
                        # If the detection matches a crowd, we can just ignore it
                        matched_crowd = False

                        if num_crowd > 0:
                            for j in range(len(crowd_classes)):
                                if crowd_classes[j] != _class:
                                    continue

                                iou = crowd_func(i, j)

                                if iou > iou_threshold:
                                    matched_crowd = True
                                    break

                        # All this crowd code so that we can make sure that our eval code gives the
                        # same result as COCOEval. There aren't even that many crowd annotations to
                        # begin with, but accuracy is of the utmost importance.
                        if not matched_crowd:
                            ap_obj.push(score_func(i), False)
    timer.stop('Main loop')


class APDataObject:
    """
    Stores all the information necessary to calculate the AP for one IoU and one class.
    Note: I type annotated this because why not.
    """

    def __init__(self):
        self.data_points = []
        self.num_gt_positives = 0

    def push(self, score: float, is_true: bool):
        self.data_points.append((score, is_true))

    def add_gt_positives(self, num_positives: int):
        """ Call this once per image. """
        self.num_gt_positives += num_positives

    def is_empty(self) -> bool:
        return len(self.data_points) == 0 and self.num_gt_positives == 0

    def get_ap(self) -> float:
        """ Warning: result not cached. """

        if self.num_gt_positives == 0:
            return 0

        # Sort descending by score
        self.data_points.sort(key=lambda x: -x[0])

        precisions = []
        recalls = []
        num_true = 0
        num_false = 0

        # Compute the precision-recall curve. The x axis is recalls and the y axis precisions.
        for datum in self.data_points:
            # datum[1] is whether the detection a true or false positive
            if datum[1]:
                num_true += 1
            else:
                num_false += 1

            precision = num_true / (num_true + num_false)
            recall = num_true / self.num_gt_positives

            precisions.append(precision)
            recalls.append(recall)

        # Smooth the curve by computing [max(precisions[i:]) for i in range(len(precisions))]
        # Basically, remove any temporary dips from the curve.
        # At least that's what I think, idk. COCOEval did it so I do too.
        for i in range(len(precisions) - 1, 0, -1):
            if precisions[i] > precisions[i - 1]:
                precisions[i - 1] = precisions[i]

        # Compute the integral of precision(recall) d_recall from recall=0->1 using fixed-length riemann summation with 101 bars.
        y_range = [0] * 101  # idx 0 is recall == 0.0 and idx 100 is recall == 1.00
        x_range = np.array([x / 100 for x in range(101)])
        recalls = np.array(recalls)

        # I realize this is weird, but all it does is find the nearest precision(x) for a given x in x_range.
        # Basically, if the closest recall we have to 0.01 is 0.009 this sets precision(0.01) = precision(0.009).
        # I approximate the integral this way, because that's how COCOEval does it.
        indices = np.searchsorted(recalls, x_range, side='left')
        for bar_idx, precision_idx in enumerate(indices):
            if precision_idx < len(precisions):
                y_range[bar_idx] = precisions[precision_idx]

        # Finally compute the riemann sum to get our integral.
        # avg([precision(x) for x in 0:0.01:1])
        return sum(y_range) / len(y_range)


def badhash(x):
    """
    Just a quick and dirty hash function for doing a deterministic shuffle based on image_id.

    Source:
    https://stackoverflow.com/questions/664014/what-integer-hash-function-are-good-that-accepts-an-integer-hash-key
    """
    x = (((x >> 16) ^ x) * 0x045d9f3b) & 0xFFFFFFFF
    x = (((x >> 16) ^ x) * 0x045d9f3b) & 0xFFFFFFFF
    x = ((x >> 16) ^ x) & 0xFFFFFFFF
    return x


# def evalimage(net: Yolact, path: str, save_path: str = None):
#     frame = torch.from_numpy(cv2.imread(path)).cuda().float()
#     batch = FastBaseTransform()(frame.unsqueeze(0))
#     preds = net(batch)
#     global image_numpy
#     image_numpy = prep_display(preds, frame, None, None, undo_transform=False)
def evalimage(net: Yolact, image: np.ndarray, depth: np.ndarray, save_path: str = None):
    # 将 numpy 数组转换为 PyTorch 张量
    frame = torch.from_numpy(image).cuda().float()
    # 添加批处理维度，并进行快速基础变换
    batch = FastBaseTransform()(frame.unsqueeze(0))
    # 执行推理
    preds = net(batch)
    # 通过 prep_display 获取处理后的图像结果
    start_time1 = time.time()  # 记录开始时间
    global image_numpy
    image_numpy, results = prep_display(preds, frame, depth, None, None, undo_transform=False)
    end_time = time.time()  # 记录结束时间
    print(f"prep_display 函数运行时间: {end_time - start_time1:.4f} 秒")  # 打印运行时间
    # 如果需要保存结果
    if save_path is not None:
        cv2.imwrite(save_path, image_numpy)
    return image_numpy, results  # 返回处理后的结果


def evalimages(net: Yolact, input_folder: str, output_folder: str):
    if not os.path.exists(output_folder):
        os.mkdir(output_folder)

    print()
    for p in Path(input_folder).glob('*'):
        path = str(p)
        name = os.path.basename(path)
        name = '.'.join(name.split('.')[:-1]) + '.png'
        out_path = os.path.join(output_folder, name)

        evalimage(net, path, out_path)
        print(path + ' -> ' + out_path)
    print('Done.')


class CustomDataParallel(torch.nn.DataParallel):
    """ A Custom Data Parallel class that properly gathers lists of dictionaries. """

    def gather(self, outputs, output_device):
        # Note that I don't actually want to convert everything to the output_device
        return sum(outputs, [])


def evalvideo(net: Yolact, path: str, out_path: str = None):
    # If the path is a digit, parse it as a webcam index
    is_webcam = path.isdigit()

    # If the input image size is constant, this make things faster (hence why we can use it in a video setting).
    cudnn.benchmark = True

    if is_webcam:
        vid = cv2.VideoCapture(int(path))
    else:
        vid = cv2.VideoCapture(path)

    if not vid.isOpened():
        print('Could not open video "%s"' % path)
        exit(-1)

    target_fps = round(vid.get(cv2.CAP_PROP_FPS))
    frame_width = round(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = round(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if is_webcam:
        num_frames = float('inf')
    else:
        num_frames = round(vid.get(cv2.CAP_PROP_FRAME_COUNT))

    net = CustomDataParallel(net).cuda()
    transform = torch.nn.DataParallel(FastBaseTransform()).cuda()
    frame_times = MovingAverage(100)
    fps = 0
    frame_time_target = 1 / target_fps
    running = True
    fps_str = ''
    vid_done = False
    frames_displayed = 0

    if out_path is not None:
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), target_fps, (frame_width, frame_height))

    def cleanup_and_exit():
        print()
        pool.terminate()
        vid.release()
        if out_path is not None:
            out.release()
        cv2.destroyAllWindows()
        exit()

    def get_next_frame(vid):
        frames = []
        for idx in range(args.video_multiframe):
            frame = vid.read()[1]
            if frame is None:
                return frames
            frames.append(frame)
        return frames

    def transform_frame(frames):
        with torch.no_grad():
            frames = [torch.from_numpy(frame).cuda().float() for frame in frames]
            return frames, transform(torch.stack(frames, 0))

    def eval_network(inp):
        with torch.no_grad():
            frames, imgs = inp
            num_extra = 0
            while imgs.size(0) < args.video_multiframe:
                imgs = torch.cat([imgs, imgs[0].unsqueeze(0)], dim=0)
                num_extra += 1
            out = net(imgs)
            if num_extra > 0:
                out = out[:-num_extra]
            return frames, out

    def prep_frame(inp, fps_str):
        with torch.no_grad():
            frame, preds = inp
            return prep_display(preds, frame, None, None, undo_transform=False, class_color=True, fps_str=fps_str)

    frame_buffer = Queue()
    video_fps = 0

    # All this timing code to make sure that
    def play_video():
        try:
            nonlocal frame_buffer, running, video_fps, is_webcam, num_frames, frames_displayed, vid_done

            video_frame_times = MovingAverage(100)
            frame_time_stabilizer = frame_time_target
            last_time = None
            stabilizer_step = 0.0005
            progress_bar = ProgressBar(30, num_frames)

            while running:
                frame_time_start = time.time()

                if not frame_buffer.empty():
                    next_time = time.time()
                    if last_time is not None:
                        video_frame_times.add(next_time - last_time)
                        video_fps = 1 / video_frame_times.get_avg()
                    if out_path is None:
                        cv2.imshow(path, frame_buffer.get())
                    else:
                        out.write(frame_buffer.get())
                    frames_displayed += 1
                    last_time = next_time

                    if out_path is not None:
                        if video_frame_times.get_avg() == 0:
                            fps = 0
                        else:
                            fps = 1 / video_frame_times.get_avg()
                        progress = frames_displayed / num_frames * 100
                        progress_bar.set_val(frames_displayed)

                        print('\rProcessing Frames  %s %6d / %6d (%5.2f%%)    %5.2f fps        '
                              % (repr(progress_bar), frames_displayed, num_frames, progress, fps), end='')

                # This is split because you don't want savevideo to require cv2 display functionality (see #197)
                if out_path is None and cv2.waitKey(1) == 27:
                    # Press Escape to close
                    running = False
                if not (frames_displayed < num_frames):
                    running = False

                if not vid_done:
                    buffer_size = frame_buffer.qsize()
                    if buffer_size < args.video_multiframe:
                        frame_time_stabilizer += stabilizer_step
                    elif buffer_size > args.video_multiframe:
                        frame_time_stabilizer -= stabilizer_step
                        if frame_time_stabilizer < 0:
                            frame_time_stabilizer = 0

                    new_target = frame_time_stabilizer if is_webcam else max(frame_time_stabilizer, frame_time_target)
                else:
                    new_target = frame_time_target

                next_frame_target = max(2 * new_target - video_frame_times.get_avg(), 0)
                target_time = frame_time_start + next_frame_target - 0.001  # Let's just subtract a millisecond to be safe

                if out_path is None or args.emulate_playback:
                    # This gives more accurate timing than if sleeping the whole amount at once
                    while time.time() < target_time:
                        time.sleep(0.001)
                else:
                    # Let's not starve the main thread, now
                    time.sleep(0.001)
        except:
            # See issue #197 for why this is necessary
            import traceback
            traceback.print_exc()

    extract_frame = lambda x, i: (
        x[0][i] if x[1][i]['detection'] is None else x[0][i].to(x[1][i]['detection']['box'].device), [x[1][i]])

    # Prime the network on the first frame because I do some thread unsafe things otherwise
    print('Initializing model... ', end='')
    first_batch = eval_network(transform_frame(get_next_frame(vid)))
    print('Done.')

    # For each frame the sequence of functions it needs to go through to be processed (in reversed order)
    sequence = [prep_frame, eval_network, transform_frame]
    pool = ThreadPool(processes=len(sequence) + args.video_multiframe + 2)
    pool.apply_async(play_video)
    active_frames = [{'value': extract_frame(first_batch, i), 'idx': 0} for i in range(len(first_batch[0]))]

    print()
    if out_path is None: print('Press Escape to close.')
    try:
        while vid.isOpened() and running:
            # Hard limit on frames in buffer so we don't run out of memory >.>
            while frame_buffer.qsize() > 100:
                time.sleep(0.001)

            start_time = time.time()

            # Start loading the next frames from the disk
            if not vid_done:
                next_frames = pool.apply_async(get_next_frame, args=(vid,))
            else:
                next_frames = None

            if not (vid_done and len(active_frames) == 0):
                # For each frame in our active processing queue, dispatch a job
                # for that frame using the current function in the sequence
                for frame in active_frames:
                    _args = [frame['value']]
                    if frame['idx'] == 0:
                        _args.append(fps_str)
                    frame['value'] = pool.apply_async(sequence[frame['idx']], args=_args)

                # For each frame whose job was the last in the sequence (i.e. for all final outputs)
                for frame in active_frames:
                    if frame['idx'] == 0:
                        frame_buffer.put(frame['value'].get())

                # Remove the finished frames from the processing queue
                active_frames = [x for x in active_frames if x['idx'] > 0]

                # Finish evaluating every frame in the processing queue and advanced their position in the sequence
                for frame in list(reversed(active_frames)):
                    frame['value'] = frame['value'].get()
                    frame['idx'] -= 1

                    if frame['idx'] == 0:
                        # Split this up into individual threads for prep_frame since it doesn't support batch size
                        active_frames += [{'value': extract_frame(frame['value'], i), 'idx': 0} for i in
                                          range(1, len(frame['value'][0]))]
                        frame['value'] = extract_frame(frame['value'], 0)

                # Finish loading in the next frames and add them to the processing queue
                if next_frames is not None:
                    frames = next_frames.get()
                    if len(frames) == 0:
                        vid_done = True
                    else:
                        active_frames.append({'value': frames, 'idx': len(sequence) - 1})

                # Compute FPS
                frame_times.add(time.time() - start_time)
                fps = args.video_multiframe / frame_times.get_avg()
            else:
                fps = 0

            fps_str = 'Processing FPS: %.2f | Video Playback FPS: %.2f | Frames in Buffer: %d' % (
                fps, video_fps, frame_buffer.qsize())
            if not args.display_fps:
                print('\r' + fps_str + '    ', end='')

    except KeyboardInterrupt:
        print('\nStopping...')

    cleanup_and_exit()


def evaluate(net: Yolact, dataset, train_mode=False):
    net.detect.use_fast_nms = args.fast_nms
    net.detect.use_cross_class_nms = args.cross_class_nms
    cfg.mask_proto_debug = args.mask_proto_debug
    # TODO Currently we do not support Fast Mask Re-scroing in evalimage, evalimages, and evalvideo
    if args.image is not None:
        start_time = time.time()  # 记录开始时间
        image_numpy, results = evalimage(net, args.image, args.depth_image)
        end_time = time.time()  # 记录结束时间
        print(f"evalimage 函数运行时间: {end_time - start_time:.4f} 秒")  # 打印运行时间
        return image_numpy, results
    elif args.images is not None:
        inp, out = args.images.split('|')
        evalimages(net, inp, out)
        return
    elif args.video is not None:
        if '|' in args.video:
            inp, out = args.video.split('|')
            evalvideo(net, inp, out)
        else:
            evalvideo(net, args.video)
        return
    print('..')
    frame_times = MovingAverage()
    dataset_size = len(dataset) if args.max_images < 0 else min(args.max_images, len(dataset))
    progress_bar = ProgressBar(30, dataset_size)

    print('...')

    if not args.display and not args.benchmark:
        # For each class and iou, stores tuples (score, isPositive)
        # Index ap_data[type][iouIdx][classIdx]
        ap_data = {
            'box': [[APDataObject() for _ in cfg.dataset.class_names] for _ in iou_thresholds],
            'mask': [[APDataObject() for _ in cfg.dataset.class_names] for _ in iou_thresholds]
        }
        detections = Detections()
    else:
        timer.disable('Load Data')

    dataset_indices = list(range(len(dataset)))

    if args.shuffle:
        random.shuffle(dataset_indices)
    elif not args.no_sort:
        # Do a deterministic shuffle based on the image ids
        #
        # I do this because on python 3.5 dictionary key order is *random*, while in 3.6 it's
        # the order of insertion. That means on python 3.6, the images come in the order they are in
        # in the annotations file. For some reason, the first images in the annotations file are
        # the hardest. To combat this, I use a hard-coded hash function based on the image ids
        # to shuffle the indices we use. That way, no matter what python version or how pycocotools
        # handles the data, we get the same result every time.
        hashed = [badhash(x) for x in dataset.ids]
        dataset_indices.sort(key=lambda x: hashed[x])

    dataset_indices = dataset_indices[:dataset_size]

    try:
        # Main eval loop
        for it, image_idx in enumerate(dataset_indices):
            timer.reset()

            with timer.env('Load Data'):
                img, gt, gt_masks, h, w, num_crowd = dataset.pull_item(image_idx)

                # Test flag, do not upvote
                if cfg.mask_proto_debug:
                    with open('scripts/info.txt', 'w') as f:
                        f.write(str(dataset.ids[image_idx]))
                    np.save('scripts/gt.npy', gt_masks)

                batch = Variable(img.unsqueeze(0))
                if args.cuda:
                    batch = batch.cuda()

            with timer.env('Network Extra'):
                preds = net(batch)
            # Perform the meat of the operation here depending on our mode.
            if args.display:
                img_numpy = prep_display(preds, img, h, w)
            elif args.benchmark:
                prep_benchmark(preds, h, w)
            else:
                prep_metrics(ap_data, preds, img, gt, gt_masks, h, w, num_crowd, dataset.ids[image_idx], detections)

            # First couple of images take longer because we're constructing the graph.
            # Since that's technically initialization, don't include those in the FPS calculations.
            if it > 1:
                frame_times.add(timer.total_time())

            if args.display:
                if it > 1:
                    print('Avg FPS: %.4f' % (1 / frame_times.get_avg()))
                plt.imshow(img_numpy)
                plt.title(str(dataset.ids[image_idx]))
                plt.show()
            elif not args.no_bar:
                if it > 1:
                    fps = 1 / frame_times.get_avg()
                else:
                    fps = 0
                progress = (it + 1) / dataset_size * 100
                progress_bar.set_val(it + 1)
                print('\rProcessing Images  %s %6d / %6d (%5.2f%%)    %5.2f fps        '
                      % (repr(progress_bar), it + 1, dataset_size, progress, fps), end='')

        if not args.display and not args.benchmark:
            print()
            if args.output_coco_json:
                print('Dumping detections...')
                if args.output_web_json:
                    detections.dump_web()
                else:
                    detections.dump()
            else:
                if not train_mode:
                    print('Saving data...')
                    with open(args.ap_data_file, 'wb') as f:
                        pickle.dump(ap_data, f)

                return calc_map(ap_data)
        elif args.benchmark:
            print()
            print()
            print('Stats for the last frame:')
            timer.print_stats()
            avg_seconds = frame_times.get_avg()
            print('Average: %5.2f fps, %5.2f ms' % (1 / frame_times.get_avg(), 1000 * avg_seconds))

    except KeyboardInterrupt:
        print('Stopping...')


def calc_map(ap_data):
    print('Calculating mAP...')
    aps = [{'box': [], 'mask': []} for _ in iou_thresholds]

    for _class in range(len(cfg.dataset.class_names)):
        for iou_idx in range(len(iou_thresholds)):
            for iou_type in ('box', 'mask'):
                ap_obj = ap_data[iou_type][iou_idx][_class]

                if not ap_obj.is_empty():
                    aps[iou_idx][iou_type].append(ap_obj.get_ap())

    all_maps = {'box': OrderedDict(), 'mask': OrderedDict()}

    # Looking back at it, this code is really hard to read :/
    for iou_type in ('box', 'mask'):
        all_maps[iou_type]['all'] = 0  # Make this first in the ordereddict
        for i, threshold in enumerate(iou_thresholds):
            mAP = sum(aps[i][iou_type]) / len(aps[i][iou_type]) * 100 if len(aps[i][iou_type]) > 0 else 0
            all_maps[iou_type][int(threshold * 100)] = mAP
        all_maps[iou_type]['all'] = (sum(all_maps[iou_type].values()) / (len(all_maps[iou_type].values()) - 1))

    print_maps(all_maps)

    # Put in a prettier format so we can serialize it to json during training
    all_maps = {k: {j: round(u, 2) for j, u in v.items()} for k, v in all_maps.items()}
    return all_maps


def print_maps(all_maps):
    # Warning: hacky
    make_row = lambda vals: (' %5s |' * len(vals)) % tuple(vals)
    make_sep = lambda n: ('-------+' * n)

    print()
    print(make_row([''] + [('.%d ' % x if isinstance(x, int) else x + ' ') for x in all_maps['box'].keys()]))
    print(make_sep(len(all_maps['box']) + 1))
    for iou_type in ('box', 'mask'):
        print(make_row([iou_type] + ['%.2f' % x if x < 100 else '%.1f' % x for x in all_maps[iou_type].values()]))
    print(make_sep(len(all_maps['box']) + 1))
    print()


class CameraThread(QThread):
    frame_ready = pyqtSignal(np.ndarray, np.ndarray)

    def __init__(self, pipeline):
        super().__init__()
        self.pipeline = pipeline
        self.align = rs.align(rs.stream.color)
        self._running = False
        self.mutex = QMutex()
        self.current_color = None
        self.current_depth = None
        self.color_image = None
        self.depth_image = None

    def start_capture(self):
        self._running = True
        self.timer = QTimer()
        self.timer.timeout.connect(self.capture_frame)
        self.timer.start(33)  # 大约每秒30帧

    def capture_frame(self):
        if not self._running:
            return
        frames = self.pipeline.wait_for_frames()  # 等待获取图像帧
        aligned_frames = self.align.process(frames)  # 获取对齐帧，将深度框与颜色框对齐
        depth_frame = aligned_frames.get_depth_frame()  # 获取对齐帧中的depth帧
        color_frame = aligned_frames.get_color_frame()  # 获取对齐帧中的color帧
        depth_image = np.asanyarray(depth_frame.get_data())  # 将深度帧转换为NumPy数组
        color_image = np.asanyarray(color_frame.get_data())  # 将彩色帧转化为numpy数组
        #### 获取相机参数 ####
        depth_intrin = depth_frame.profile.as_video_stream_profile().intrinsics  # 获取深度参数（像素坐标系转相机坐标系会用到）
        color_intrin = color_frame.profile.as_video_stream_profile().intrinsics  # 获取相机内参

        # print("depth_intrin:", depth_intrin)
        # print("color_intrin:", color_intrin)
        with QMutexLocker(self.mutex):
            self.current_color = color_image.copy()
            self.current_depth = depth_image.copy()

        if not color_frame or not depth_frame:
            print("ESC")
            return
        self.frame_ready.emit(color_image, depth_image)

    def stop(self):
        self._running = False
        if hasattr(self, 'timer'):
            self.timer.stop()
        self.wait()

    def get_current_frame(self):
        with QMutexLocker(self.mutex):
            return self.current_color.copy(), self.current_depth.copy()


class DetectionThread(QThread):
    img_result_ready = pyqtSignal(np.ndarray)
    results_ready = pyqtSignal(object)  # 用于传递 results
    results_ready_bot = pyqtSignal(object)  # 将results传递给robot

    def __init__(self, net):
        super().__init__()
        self.net = net
        self._running = True
        self.color_image = None
        self.depth_image = None
        self.mutex = QMutex()
        self.condition = QWaitCondition()
        self.task_queue = []
        self.max_queue_size = 1  # 仅保留最新任务
        self.placement_points = [
            [[-0.140, -0.040, 0.748, 0, 0, 90], [-0.030, -0.040, 0.748, 0, 0, 90], [0.080, -0.040, 0.748, 0, 0, 90],
             [0.055, -0.170, 0.748, 0, 0, 0], [-0.115, -0.170, 0.748, 0, 0, 0]],
            [[-0.140, -0.150, 0.708, 0, 0, 90], [-0.030, -0.150, 0.708, 0, 0, 90], [0.080, -0.150, 0.708, 0, 0, 90],
             [0.055, -0.020, 0.708, 0, 0, 0], [-0.115, -0.020, 0.708, 0, 0, 0]],
            [[-0.140, -0.040, 0.668, 0, 0, 90], [-0.030, -0.040, 0.668, 0, 0, 90], [0.080, -0.040, 0.668, 0, 0, 90],
             [0.055, -0.170, 0.668, 0, 0, 0], [-0.115, -0.170, 0.668, 0, 0, 0]],
            [[-0.140, -0.150, 0.708, 0, 0, 90], [-0.030, -0.150, 0.708, 0, 0, 90], [0.080, -0.150, 0.708, 0, 0, 90],
             [0.055, -0.020, 0.708, 0, 0, 0], [-0.115, -0.020, 0.708, 0, 0, 0]],
            ]
        # 计算像素坐标矩阵
        self.pixel_matrix = []
        self.counts = np.zeros([4, 5])
        self.putrange = [[-0.195, 0.135], [-0.225, 0.035]]
    def count_pixcel_matrix(self):
        fx = 642.878
        fy = 642.326
        cx = 663.039
        cy = 358.054
        for layer in self.placement_points:
            layer_pixels = []
            for x, y, z, _, _, _ in layer:
                u = round((fx * x) / z + cx)
                v = round((fy * y) / z + cy)
                layer_pixels.append((u, v, z))
            self.pixel_matrix.append(layer_pixels)


    def update_frame(self, color_image, depth_image):
        with QMutexLocker(self.mutex):
            self.color_image = color_image
            self.depth_image = depth_image

    def add_task(self, color_image, depth_image):
        with QMutexLocker(self.mutex):
            # 清空队列如果超过限制
            if len(self.task_queue) >= self.max_queue_size:
                self.task_queue.pop(0)
            self.task_queue.append((color_image, depth_image))
            self.condition.wakeAll()

    def run(self):
        with torch.no_grad():
            while self._running:
                with QMutexLocker(self.mutex):
                    while not self.task_queue and self._running:
                        self.condition.wait(self.mutex)
                    if not self._running:
                        break
                    start_time0 = time.time()
                    start_time111 = time.time()
                    color_image, depth_image = self.task_queue.pop(0)
                    if self.color_image is None or self.depth_image is None:
                        continue
                    args.image = color_image
                    args.depth_image = depth_image
                    end_time1 = time.time()  # 记录结束时间
                    print(f"图像传输运行时间: {end_time1 - start_time111:.4f} 秒")  # 打印运行时间
                    # 进行检测逻辑
                    if args.image is None and args.video is None and args.images is None:
                        self.dataset = COCODetection(cfg.dataset.valid_images, cfg.dataset.valid_info,
                                                     transform=BaseTransform(), has_gt=cfg.dataset.has_gt)
                        prep_coco_cats()
                    else:
                        self.dataset = None
                    if args.cuda:
                        self.net = self.net.cuda()
                    image_numpy, results = evaluate(self.net, self.dataset)
                    # print(results)
                    self.count_pixcel_matrix()
                    abnormalities, misplaced_positions, waiting_positions, current_layer, remaining_placement_points, counts = self.process_detection(results)
                    result_image = image_numpy  # 保留结果图像
                    if abnormalities:
                        for (u, v) in abnormalities:
                            cv2.circle(result_image, (u, v), 30, (255, 0, 0), 2)
                        cv2.putText(result_image, "Abnormality Detected", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    self.img_result_ready.emit(result_image)
                    self.results_ready.emit([abnormalities, misplaced_positions, waiting_positions, current_layer, remaining_placement_points, counts])
                    self.results_ready_bot.emit([abnormalities, misplaced_positions, waiting_positions, current_layer,
                                             remaining_placement_points, counts])
                    end_time = time.time()  # 记录结束时间
                    print(f"DetectionThread运行时间: {end_time - start_time0:.4f} 秒")  # 打印运行时间

    def stop(self):
        self._running = False
        with QMutexLocker(self.mutex):
            self.condition.wakeAll()
        self.wait()

    def get_valid_depth_mean(self, depth_image, u, v, kernel_size=10):
        """
        计算 (u, v) 位置的邻域内非零深度值的均值
        :param depth_image: 深度图
        :param u: 水平像素坐标
        :param v: 垂直像素坐标
        :param kernel_size: 邻域窗口大小，默认为 5×5
        :return: 邻域内非零深度值均值 or None
        """
        h, w = depth_image.shape  # 获取深度图尺寸
        half_k = kernel_size // 2  # 计算邻域半径
        # 计算邻域范围，确保不会超出图像边界
        u_min, u_max = max(0, u - half_k), min(w, u + half_k + 1)
        v_min, v_max = max(0, v - half_k), min(h, v + half_k + 1)
        # 获取邻域窗口
        neighbor_depths = 0.001 * depth_image[v_min:v_max, u_min:u_max]
        # 过滤掉 0 值，只取有效深度
        valid_depths = neighbor_depths[neighbor_depths > 0]
        return np.mean(valid_depths) if valid_depths.size > 0 else None  # 返回均值 or None

    def process_detection(self, results):
        # 检查 results 是否为空
        if not results:
            print("未检测到任何目标")
            return None, None, None, None, None, None   # 返回空
        abnormalities = []  # 清空异常信息
        misplaced_positions = []  # 错误放置料包的位置列表
        waiting_positions = []  # 待抓取料包的位置列表
        self.counts = np.zeros([4, 5])
        detected_layers = set()
        # 第一部分：检查是否存在翻转异常 (提前检查)
        abnormal_classes = {"Overturn2", "Overturn"}  # 异常目标类
        abnormal_results = [result for result in results if result['class'] in abnormal_classes]
        if abnormal_results:
            abnormalities = [(result['pixel']) for result in abnormal_results]
            return abnormalities, None, None, None, None, None # 立即返回，优先处理异常
        # 第二部分：检测错放料包 (根据 x, y 范围判断)
        putrange_x_min, putrange_x_max = self.putrange[0]
        putrange_y_min, putrange_y_max = self.putrange[1]
        for result in results:
            x, y, z = result['coords']
            rx, ry, rz = result['angle']
            pose = [round(x, 3), round(y, 3), round(z, 3), round(rx, 1), round(ry, 1), round(rz, 1)]
            # 第二部分：检测错放料包
            found = False  # 该目标是否匹配某个放置点
            # 判断是否在指定码垛区域内
            if putrange_x_min <= x <= putrange_x_max and putrange_y_min <= y <= putrange_y_max:
                # 如果目标在范围内，需要判断是否为错误放置点
                for layer_index, layer in enumerate(self.placement_points):
                    for point_index, point in enumerate(layer):
                        px, py, pz, prx, pry, prz = point
                        tolerance = 0.015
                        rx_tolerance, ry_tolerance, rz_tolerance = 15, 15, 15  # 旋转角度误差
                        # 判断目标是否在允许误差范围内
                        if (abs(pose[0] - px) <= tolerance and abs(pose[1] - py) <= tolerance and abs(pose[2] - pz) <= tolerance and
                            abs(abs(pose[3]) - prx) <= rx_tolerance and abs(abs(pose[4]) - pry) <= ry_tolerance):
                            if (abs(abs(pose[5]) - prz) <= rz_tolerance) or (abs(abs(pose[5]) - abs(abs(prz)-180)) <= rz_tolerance):
                                detected_layers.add(layer_index + 1)  # 记录目标所在层
                                found = True
                                self.counts[layer_index, point_index] = 1
                                break  # 退出当前层的放置点匹配
                    if found:
                        break  # 目标匹配到某一层后，跳出外层循环
                if not found:  # 如果某个目标没有匹配任何放置点
                    misplaced_positions.append(pose)  # 记录错放料包的坐标
            # 如果目标不在范围内，视为待抓取点
            else:
                waiting_positions.append(pose)  # 记录待抓取目标的位置
            # 检测正确放置料包，并判断码垛层
        if detected_layers:
            current_layer = max(detected_layers)  # 最高的已检测层
            # 输出待抓取的目标位置
            # return None, misplaced_positions, waiting_positions, current_layer, None
        else:
            current_layer = 1

        # 计算当前层及以下层的剩余码放点
        remaining_placement_points = []
        # 遍历当前层及以下所有层
        for layer_idx in range(current_layer):
            for point_idx, (u, v, expected_z) in enumerate(self.pixel_matrix[layer_idx]):
                # 获取实际深度
                actual_depth = self.get_valid_depth_mean(self.depth_image, u, v)
                # 计算深度差值，判断放置点是否为空
                print(actual_depth)
                if actual_depth is None or actual_depth - 0.030 > expected_z:
                    self.counts[layer_idx, point_idx] = 0  # 置 0 代表未放置
                elif actual_depth is None or actual_depth - expected_z < 0.01:
                    self.counts[layer_idx, point_idx] = 1  # 置 1 代表已放置
                # 记录未放置的点
                if self.counts[layer_idx, point_idx] == 0:
                    remaining_placement_points.append(self.placement_points[layer_idx][point_idx])
        print(self.counts)
        # 若当前层所有点均已放置，切换到下一层
        if all(self.counts[current_layer - 1] == 1):
            if current_layer < len(self.placement_points):  # 确保不超出层数
                remaining_placement_points = self.placement_points[current_layer]
        # 统计料包数量
        count_ones = np.count_nonzero(self.counts[current_layer - 1] == 1)
        print(f"当前层 {current_layer} 剩余码放点: {remaining_placement_points}")
        return None, misplaced_positions, waiting_positions, current_layer, remaining_placement_points, count_ones # 立即返回，不再继续检测

class DetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLACT Detection")
        self.setFixedSize(1800, 1000)  # 设置固定主窗口大小

        # 使用 create_layout 函数来生成界面布局
        main_layout, self.camera_label, self.result_label, self.show_camera_button, \
        self.show_result_button, self.select_button_model, self.load_model_button, \
        self.open_camera_button, self.close_camera_button, self.run_button, self.stop_button, \
        self.exit_button, self.dismiss_the_alert, self.connect_robot_button, self.disconnect_robot_button, \
        self.move_initial_button, self.execute_motion_button, self.execute_motion2_button, self.stop_motion_button, \
        self.reset_robot_button, self.info_text_area, self.current_layer_label, \
        self.package_count_label, self.current_layer_input, self.package_count_input = create_layout(self)

        # 设置主窗口的布局
        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        # 创建机械臂控制器
        self.robot_controller = Robot_Controller()
        # self.robot_controller.start()

        # 连接信号和槽
        self.select_button_model.clicked.connect(self.select_model_file)    # 选择权重文件
        self.load_model_button.clicked.connect(self.load_model)             # 加载权重文件
        self.open_camera_button.clicked.connect(self.open_camera)           # 打开相机
        self.close_camera_button.clicked.connect(self.close_camera)         # 连接关闭相机按钮
        self.run_button.clicked.connect(self.run_detection)                 # 执行检测任务
        self.stop_button.clicked.connect(self.stop_detection)               # 关闭检测任务并记录当前图像
        self.exit_button.clicked.connect(self.close)                        # 退出程序
        self.show_camera_button.clicked.connect(self.show_camera_feed)      # 显示相机视图
        self.show_result_button.clicked.connect(self.show_detection_result) # 显示检测结果
        self.dismiss_the_alert.clicked.connect(self.dismiss_alert)          # 解除警报
        self.connect_robot_button.clicked.connect(self.robot_controller.connect_to_robot)           # 连接机械臂
        self.disconnect_robot_button.clicked.connect(self.robot_controller.disconnect)              # 断开机械臂
        self.move_initial_button.clicked.connect(self.robot_controller.move_to_initial_position)    # 移动至初始位姿
        self.execute_motion_button.clicked.connect(self.robot_controller.execute_motion)            # 执行搬运任务
        self.stop_motion_button.clicked.connect(self.robot_controller.stop_motion)                  # 中断任务
        self.reset_robot_button.clicked.connect(self.robot_controller.resetrobot)                   # 机械臂复位

        # 初始化状态
        self.model_path = None
        self.net = None  # 预留网络对象
        self.pipeline = None
        self.detecting = False
        self.camera_thread = None
        self.detection_thread = None
        self.alert = 0
        self.frame = None
        self.results = None
    def show_camera_feed(self):
        self.camera_label.setVisible(True)
        self.result_label.setVisible(False)

    def show_detection_result(self):
        self.camera_label.setVisible(False)
        self.result_label.setVisible(True)

    def log_info(self, message):
        """向信息显示区域添加日志信息"""
        self.info_text_area.append(message)

    # 更新码垛情况显示的函数
    def update_layer_and_package_count(self, current_layer, package_count):
        # 更新当前层数
        self.current_layer_input.setText(str(current_layer))
        # 更新料包数量
        self.package_count_input.setText(str(package_count))

    def select_model_file(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Trained Model", "",
                                                   "Model Files (*.pth);;All Files (*)", options=options)
        if file_path:
            self.model_path = file_path
            # Removed label_model.setText update
            self.log_info(f"Model selected: {file_path}")

    def load_model(self):
        parse_args()
        if args.config is not None:
            set_cfg(args.config)

        if not self.model_path:
            self.log_info("Model path is not selected!")
            return
        args.trained_model = self.model_path
        if args.config is None:
            model_path_obj = SavePath.from_str(args.trained_model)
            args.config = model_path_obj.model_name + '_config'
            self.log_info(f"Config not specified. Parsed {args.config} from the file name.")
            set_cfg(args.config)

        if args.detect:
            cfg.eval_mask_branch = False

        if args.dataset is not None:
            set_dataset(args.dataset)

        with torch.no_grad():
            if not os.path.exists('results'):
                os.makedirs('results')

            if args.cuda:
                cudnn.fastest = True
                torch.set_default_tensor_type('torch.cuda.FloatTensor')
            else:
                torch.set_default_tensor_type('torch.FloatTensor')

            self.log_info('Loading model...')
            self.net = Yolact()
            self.net.load_weights(args.trained_model)
            self.net.eval()
            # 初始化检测线程（如果未启动）
            if not self.detection_thread:
                self.detection_thread = DetectionThread(self.net)
                self.detection_thread.img_result_ready.connect(self.display_detection_result)
                self.detection_thread.results_ready_bot.connect(self.robot_controller.process_detection_results)
                self.detection_thread.results_ready.connect(self.process_detection_results)
                self.detection_thread.start()
            self.log_info('Model loaded successfully.')

    def open_camera(self):
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
        config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        pipeline_profile = self.pipeline.start(config)

        device = pipeline_profile.get_device()
        sensors = device.query_sensors()

        for sensor in sensors:
            if sensor.get_info(rs.camera_info.name) == "RGB Camera":
                color_sensor = sensor
                color_sensor.set_option(rs.option.enable_auto_exposure, 0)
                color_sensor.set_option(rs.option.exposure, 400)

            elif sensor.get_info(rs.camera_info.name) == "Stereo Module":
                depth_sensor = sensor
                depth_sensor.set_option(rs.option.enable_auto_exposure, 1)
                if depth_sensor.supports(rs.option.laser_power):
                    laser_range = depth_sensor.get_option_range(rs.option.laser_power)
                    # self.log_info(f"Laser power range: {laser_range.min} - {laser_range.max}")
                    depth_sensor.set_option(rs.option.laser_power, laser_range.max)
                    # self.log_info(f"Laser power set to: {laser_range.max}")

        self.camera_thread = CameraThread(self.pipeline)
        self.camera_thread.frame_ready.connect(self.process_frame)
        self.camera_thread.start_capture()

    def close_camera(self):
        if self.pipeline:
            # 停止相机线程
            if self.camera_thread:
                self.camera_thread.stop()  # 停止线程
                self.camera_thread.wait()  # 等待线程安全退出
            # 停止管道
            self.pipeline.stop()
            self.pipeline = None
            # 清理相机标签显示
            self.camera_label.clear()
            self.result_label.clear()  # 如果需要，清理检测结果标签
            self.log_info("Camera closed.")
        else:
            self.log_info("No camera is currently open.")

    @pyqtSlot(np.ndarray, np.ndarray)
    def process_frame(self, color_image, depth_image):
        try:
            self.display_camera_feed(color_image)
            if self.detection_thread and self.detection_thread.isRunning():
                self.detection_thread.update_frame(color_image, depth_image)
        except Exception as e:
            self.log_info(f"Error in process_frame: {e}")

    @pyqtSlot(np.ndarray)
    def display_camera_feed(self, frame):
        try:
            image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(image)
            self.camera_label.setPixmap(pixmap)
        except Exception as e:
            self.log_info(f"Error in display_camera_feed: {e}")

    def run_detection(self):
        if self.alert == 1:
            self.log_info("警报尚未解除")
            return
        if not self.net:
            self.log_info("请先加载模型")
            return
        if not self.camera_thread:
            self.log_info("请先开启相机")
            return
        # 获取当前帧并提交任务
        color, depth = self.camera_thread.get_current_frame()
        if color is None:
            return
        # 初始化检测线程（如果未启动）
        if not self.detection_thread:
            self.detection_thread = DetectionThread(self.net)
            self.detection_thread.img_result_ready.connect(self.display_detection_result)
            self.detection_thread.results_ready_bot.connect(self.robot_controller.process_detection_results)
            self.detection_thread.results_ready.connect(self.process_detection_results)
            print("Signal connected to process_detection_results")
            # self.detection_thread.results_ready.connect(self.results)
            self.detection_thread.start()
        # 添加检测任务
        self.detection_thread.add_task(color, depth)

    @pyqtSlot(np.ndarray)
    def display_detection_result(self, frame):
        image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image)
        self.result_label.setPixmap(pixmap)

    def create_save_directory(self, folder_name):
        info_dir = os.path.join(os.getcwd(), "Dectetions4")
        os.makedirs(info_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(info_dir, f"{folder_name}_{timestamp}")
        os.makedirs(save_dir, exist_ok=True)
        return save_dir

    def stop_detection(self):
        if self.detection_thread:
            # 获取彩色图和深度图
            save_dir = self.create_save_directory("Dectetion")
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            image_path1 = os.path.join(save_dir, f"color_image_{timestamp}.jpg")
            image_path2 = os.path.join(save_dir, f"depth_image_{timestamp}.png")
            if hasattr(self.detection_thread, 'color_image') and self.detection_thread.color_image is not None:
                # 保存彩色图
                color_image = self.detection_thread.color_image
                cv2.imwrite(image_path1, color_image)
                self.log_info(f"Color image saved to {image_path1}")
            if hasattr(self.detection_thread, 'depth_image') and self.detection_thread.depth_image is not None:
                # 保存深度图
                depth_image = self.detection_thread.depth_image
                cv2.imwrite(image_path2, depth_image)
                self.log_info(f"Depth image saved to {image_path2}")
            # self.detection_thread.stop()  # Assuming DetectionThread has a stop method
            # self.detection_thread.wait()  # Wait for the thread to finish
            # self.detection_thread = None
            # self.log_info("Detection stopped.")

    @pyqtSlot(object)
    def process_detection_results(self, results):
        print("process_detection_results")
        # 检查 results 是否为空
        if not results:
            self.log_info("未检测到任何目标")
            return  # 直接返回，避免后续执行
        # 处理检测结果并执行相应操作
        self.abnormalities = []  # 清空异常信息
        [abnormalities, misplaced_positions, waiting_positions, current_layer, remaining_placement_points, counts] = results
        if abnormalities:
            print("adsd")
            self.log_info("There is an abnormality, request human assistance.")
            self.abnormalities = abnormalities
            self.alert = 1
            self.lock_buttons()  # 锁定相关按钮
            return  # 立即返回，优先处理异常
        if misplaced_positions:
            self.log_info(f"存在错误放置料包！位置：{misplaced_positions}")
            return  # 立即返回，不再继续检测
            # 第三部分：检测正确放置料包，并判断码垛层
        # if current_layer:
        #     self.log_info(f"当前码垛处于第 {current_layer} 层")
            # 输出待抓取的目标位置
        if waiting_positions:
            self.log_info(f"待抓取目标位置：{waiting_positions}")
        if remaining_placement_points:
            self.log_info(f"剩余放置点位置：{remaining_placement_points}")
        self.update_layer_and_package_count(current_layer, counts)

    def lock_buttons(self):
        """
        锁定相关按钮，使其无法使用
        """
        self.move_initial_button.setEnabled(False)
        self.execute_motion_button.setEnabled(False)
        self.execute_motion2_button.setEnabled(False)
        self.stop_motion_button.setEnabled(False)
        self.reset_robot_button.setEnabled(False)
        self.log_info("相关按钮已锁定，等待人工处理。")

    def unlock_buttons(self):
        """
        解锁相关按钮，使其恢复使用
        """
        self.move_initial_button.setEnabled(True)
        self.execute_motion_button.setEnabled(True)
        self.execute_motion2_button.setEnabled(True)
        self.stop_motion_button.setEnabled(True)
        self.reset_robot_button.setEnabled(True)
        self.log_info("相关按钮已解锁，恢复正常操作。")

    def dismiss_alert(self):
        """
        解除警报函数，将 self.alert 设置为 0
        """
        self.alert = 0
        self.log_info("警报已解除，alert 设置为 0。")
        self.unlock_buttons()
        self.run_detection()

    def closeEvent(self, event):
        if self.camera_thread:
            self.camera_thread.stop()
        if self.detection_thread:
            self.detection_thread.stop()
        if self.robot_controller.connected:
            self.robot_controller.disconnect()
        event.accept()


class Robot_Controller(QThread):
    def __init__(self):
        super().__init__()  # 确保调用 QThread 的构造函数
        # 初始化机械臂控制相关的参数
        self.connected = False
        # self.robot_ip = "192.168.1.201"
        self.robot_ip = "192.168.1.200"
        self.robot = RobotController(self.robot_ip)
        self.task_completed = False  # 任务完成状态标志

    def process_detection_results(self, results):
        if self.task_completed:
            print("所有放置点已完成，无需再执行抓取任务。")
            return  # 如果任务完成，跳过目标处理
        # 处理检测结果并执行相应操作
        self.misplaced_positions = []
        self.waiting_positions = []
        self.placement_list = []
        [abnormalities, misplaced_positions, waiting_positions, current_layer, remaining_placement_points, counts] = results
        # misplaced_positions, waiting_positions, remaining_placement_points  这是需要搬运的对象与待放置点
        print("Received detection results:", results)
        self.misplaced_positions = misplaced_positions
        self.waiting_positions = waiting_positions
        self.placement_list = remaining_placement_points

    def connect_to_robot(self):
        try:
            sock = self.robot.connect()
            if sock:
                self.robot.clearAlarm()
                while True:
                    time.sleep(0.1)
                    if self.robot.get_servo_brake_off_status() == '[1,1,1,1,1,1]':
                        break
                result = self.robot.syncMotorStatus()
                if result is True:
                    res = self.robot.calibrate_encoder_zero_position()
                    if res is False:
                        self.robot.set_servo_status(1)
                        print("已无需零点校正，初始化完成")
                    else:
                        print("初始化完成")
                else:
                    self.robot.clearAlarm()
                    self.robot.syncMotorStatus()
                    res = self.robot.calibrate_encoder_zero_position()
                    if res is False:
                        self.robot.set_servo_status(1)
                        print("已无需零点校正，初始化完成")
                    else:
                        print("初始化完成")
                self.connected = True
            else:
                print(self, "连接失败", "无法连接到机械臂")
        except Exception as e:
            print(self, "连接失败", f"机械臂连接失败: {e}")

    def disconnect(self):
        if self.connected:
            # 执行断开机械臂的逻辑
            self.robot.disconnect()
            print("正在断开机械臂连接...")
            self.connected = False
            print("已断开机械臂连接。")
        else:
            print("未连接机械臂，无需断开连接。")

    def move_to_initial_position(self):
        print('机械臂运行到工作初始点。')
        initial_position = [-90, -125.545, 118.641, -83.37, 91.088, 0]
        print("Resetting robot to home position...")
        suc, result, _ = self.robot.moveByJoint(initial_position, speed=10, acc=10)
        if result == 'true':
            return True
        else:
            return False

    def execute_motion(self):
        # 相机到基座的变换矩阵
        print('错放料包位置：', self.misplaced_positions)
        print('待放置料包位置：', self.waiting_positions)
        print('当前层剩余放置点：', self.placement_list)
        # R_camera2base = np.array([[0.99961238, -0.02773602, -0.0024076],
        #                           [-0.02779273, -0.99921934, -0.02807622],
        #                           [-0.001627, 0.02813225, -0.99960289]])
        # t_camera2base = 1000 * np.array([0.09015643, -0.6182492, 0.785])
        R_camera2base = np.array([[0.99983932, -0.01655967, -0.00686425],
                                  [-0.01678579, -0.9992703,  -0.03430903],
                                  [-0.00629109,  0.03441873, -0.9993877]])
        t_camera2base = 1000 * np.array([0.10415643, -0.6135492, 0.785])
        """抓取目标并将其放置到指定位置"""
        if not self.connected:
            print("机械臂未连接。")
            return
        if self.misplaced_positions:
            print("存在错放料包，对其进行调整...")
            for i, target_pose in enumerate(self.misplaced_positions):
                # 获取下一个放置点
                print(target_pose)
                print(self.placement_list)
                if i >= 0 and i < len(self.placement_list):
                    place_pose = self.placement_list[i]
                    print(f"成功获取位置{i}: {place_pose}")
                    print(f"准备抓取目标: {target_pose}，并放置到放置点 {place_pose}")
                    # 执行抓取和放置动作
                    suck_pose = self.transform_pose_camera_to_base(target_pose, R_camera2base, t_camera2base)
                    print("suck_pose:", suck_pose)
                    self.calculate_and_execute_kinematics(suck_pose)  # 执行抓取动作
                    time.sleep(0.5)
                    if i <= len(self.misplaced_positions) - 1:
                        put_pose = self.transform_pose_camera_to_base(place_pose, R_camera2base, t_camera2base)
                        print("put_pose:", put_pose)
                        self.calculate_and_execute_kinematics2(put_pose, i, len(self.waiting_positions))  # 执行放置动作
                else:
                    print(f"错误：无效索引{i} (列表长度={len(self.placement_list)})")
                    continue
                    # Todo

        else:
            print("没有错放料包，查询待放置料包位置...")
            for i, target_pose in enumerate(self.waiting_positions):
                # 获取下一个放置点
                print(target_pose)
                print(self.placement_list)
                if i >= 0 and i < len(self.placement_list):
                    place_pose = self.placement_list[i]
                    print(f"成功获取位置{i}: {place_pose}")
                    print(f"准备抓取目标: {target_pose}，并放置到放置点 {place_pose}")
                    # 执行抓取和放置动作
                    suck_pose = self.transform_pose_camera_to_base(target_pose, R_camera2base, t_camera2base)
                    print("suck_pose:", suck_pose)
                    self.calculate_and_execute_kinematics(suck_pose)  # 执行抓取动作
                    time.sleep(0.5)
                    if i <= len(self.waiting_positions) - 1:
                        put_pose = self.transform_pose_camera_to_base(place_pose, R_camera2base, t_camera2base)
                        print("put_pose:", put_pose)
                        self.calculate_and_execute_kinematics2(put_pose, i, len(self.waiting_positions))  # 执行放置动作
                else:
                    print(f"错误：无效索引{i} (列表长度={len(self.placement_list)})")
                    continue
                    # Todo

    def stop_motion(self):
        if self.connected:
            # 执行停止机械臂运动的逻辑
            result = self.robot.stop_robot()
            if result:
                print("机械臂已停止。")
            else:
                print("机械臂运行异常。")
        else:
            print("机械臂未连接。")

    def resetrobot(self):
        if self.connected:
            # 执行复位机械臂的逻辑
            result = self.robot.reset_robot(speed=10, acc=10)
            print("正在复位机械臂...")
            if result:
                print("机械臂已复位。")
            else:
                print("机械臂运行异常。")
        else:
            print("机械臂未连接。")

    def transform_pose_camera_to_base(self, pose_camera, R_camera2base, t_camera2base):
        """将目标在相机坐标系下的位姿转换为基座坐标系下的位姿
        参数:
        - pose_camera: tuple, 目标在相机坐标系下的位姿 (x, y, z, rx, ry, rz) (位置单位为米，旋转角度单位为度)
        - R_camera2base: numpy array, 相机到基座的旋转矩阵 (3x3)
        - t_camera2base: numpy array, 相机到基座的平移向量 (3x1) (单位为毫米)
        返回:
        - pose_base: tuple, 目标在基座坐标系下的位姿 (x, y, z, rx, ry, rz) (位置单位为米，旋转角度单位为度)"""
        # 分离位置信息和旋转信息
        x_cam, y_cam, z_cam, rx_cam, ry_cam, rz_cam = pose_camera
        # 目标在相机坐标系下的位置 (单位: 米 -> 毫米)
        position_cam = np.array([1000 * x_cam, 1000 * y_cam, 1000 * z_cam])
        # 目标在相机坐标系下的旋转矩阵 (欧拉角单位为度)
        R_target_cam = R.from_euler('xyz', [rx_cam, ry_cam, rz_cam], degrees=True).as_matrix()
        # 目标在相机坐标系下的变换矩阵 (4x4)
        T_target_cam = np.eye(4)
        T_target_cam[:3, :3] = R_target_cam
        T_target_cam[:3, 3] = position_cam
        # 目标在基座坐标系下的变换矩阵
        T_target_base = np.eye(4)
        T_target_base[:3, :3] = R_camera2base @ T_target_cam[:3, :3]
        T_target_base[:3, 3] = R_camera2base @ T_target_cam[:3, 3] + t_camera2base
        # 从基座坐标系下的变换矩阵提取位置信息
        target_position_base = T_target_base[:3, 3]  # 将毫米转换为米
        target_rotation_base = R.from_matrix(T_target_base[:3, :3]).as_euler('xyz', degrees=True)
        # 组合位置信息和旋转信息为输出格式
        pose_base = [target_position_base[0], target_position_base[1], target_position_base[2], target_rotation_base[0],
                     target_rotation_base[1], target_rotation_base[2]]
        return pose_base

    # 从初始点到目标点的运动方式
    def calculate_and_execute_kinematics(self, p0):
        try:
            # 从输入参数中获取 p0 的六个值
            if len(p0) != 6:
                raise ValueError("p0 should have exactly 6 values.")
            # 获取 z 值并计算 1.3z
            p0_scaled_z = p0[:]
            p0_scaled_z[2] = 1.3 * p0[2]
            # 获取当前关节位置
            joint_pos = self.robot.get_joint_pos()
            tcp_pose = self.robot.get_tcp_pose(tool_num=1)
            # 计算 [x, y, 1.3z, Rx, Ry, Rz] 的逆运动学解
            result_scaled_z = self.robot.inverseKinematic(p0_scaled_z, joint_pos, unit_type=0)
            # 计算目标点 [x, y, z, Rx, Ry, Rz] 的逆运动学解
            result_target = self.robot.inverseKinematic(p0, result_scaled_z, unit_type=0)
            # 将两个结果保存到一个列表中
            print("joint_pos:", joint_pos)
            print("tcp_pose:", tcp_pose)

            combined_results = {
                "result_scaled_z": result_scaled_z,
                "result_target": result_target
            }
            # 打印 combined_results 或保存到文件
            print("Suck Combined Results:", combined_results)
            self.points = [result_scaled_z, result_target]
            # 清除路点信息2.0
            self.robot.clearPathPoint()
            if self.points is not None:
                # 添加路径点
                for point in self.points:
                    self.robot.addPathPoint(point, speed=10, acc=10)
                # 轨迹运动2.0
                self.robot.moveByPath()
                while True:
                    result = self.robot.getRobotState()
                    if result == '0':
                        time.sleep(0.5)
                        break
                self.wait_for_suck()
                time.sleep(0.5)
            else:
                print("ERROR: points is None.")
                return False
        except ValueError as ve:
            print(f"输入错误: {str(ve)}")
            return False
        except Exception as e:
            print(f"错误: {str(e)}")
            return False

    # 从目标点到放置点的运动方式
    def calculate_and_execute_kinematics2(self, p, i, lenth):
        try:
            # 从输入参数中获取 p0 的六个值
            if len(p) != 6:
                raise ValueError("p0 should have exactly 6 values.")
            # 获取 z 值并计算 1.3z
            p0 = p.copy()
            p0_scaled_z = p0[:].copy()
            p0_scaled_z[2] = 300
            p0[2] *= 1.2
            # 获取当前关节位置
            joint_pos = self.robot.get_joint_pos()
            target_pose = self.robot.get_tcp_pose(unit_type=0)  # 机器人末端当前在基座标系下的位姿
            target_pose[2] = 300
            pass_point1 = self.robot.inverseKinematic(target_pose, joint_pos, unit_type=0)
            pass_point2 = self.robot.inverseKinematic(p0_scaled_z, pass_point1, unit_type=0)
            place_point = self.robot.inverseKinematic(p0, pass_point2, unit_type=0)
            end_pose = p0_scaled_z
            end_pose[1] += 255
            end_point = self.robot.inverseKinematic(end_pose, pass_point2, unit_type=0)
            initial_position = [-100.057, -129.933, 122.471, -84.144, 90.146, 0]
            # 将两个结果保存到一个列表中
            combined_results = {
                "pass_point1": pass_point1,
                "pass_point2": pass_point2,
                "place_point": place_point
            }
            # 打印 combined_results 或保存到文件
            print("Put Combined Results:", combined_results)
            self.points = [pass_point1, pass_point2, place_point]
            # 清除路点信息2.0
            self.robot.clearPathPoint()
            if self.points is not None:
                # 添加路径点
                for point in self.points:
                    self.robot.addPathPoint(point, speed=10, acc=10)
                # 轨迹运动2.0
                self.robot.moveByPath()
                while True:
                    result = self.robot.getRobotState()
                    if result == '0':
                        time.sleep(1)
                        break
                time.sleep(0.5)
                self.wait_for_release()
                time.sleep(0.5)
                if i == len(self.waiting_positions) - 1:
                    self.end = [place_point, pass_point2, initial_position]
                    self.robot.clearPathPoint()
                    # 添加路径点
                    for point in self.end:
                        self.robot.addPathPoint(point, speed=80, acc=30, move_type=1)
                    self.robot.moveByPath()
                else:
                    self.robot.moveByLine(pass_point2)

                while True:
                    result = self.robot.getRobotState()
                    if result == '0':
                        time.sleep(0.5)
                        break
                time.sleep(3)
                # self.robot.moveByJoint([-96.868, -122.774, 119.779, 88.618, 90.056, -95.277])
            else:
                print("ERROR: points is None.")
                return False
        except ValueError as ve:
            print(f"输入错误: {str(ve)}")
            return False
        except Exception as e:
            print(f"错误: {str(e)}")
            return False

    def suck(self):
        res = self.robot.getOutput(0)
        if res == '0':
            self.robot.setOutput(0, 1)  # 开启吸盘通道
        else:
            print('吸盘已经启动')

    def release(self):
        res = self.robot.getOutput(0)
        if res == '0':
            print('吸盘已经关闭')
        else:
            self.robot.setOutput(0, 0)  # 关闭吸盘通道

    def wait_for_release(self):
        while True:
            result = self.robot.getRobotState()
            if result == '0':
                self.release()
                time.sleep(0.5)
                break

    def wait_for_suck(self):
        while True:
            result = self.robot.getRobotState()
            if result == '0':
                self.suck()
                time.sleep(0.5)
                break
            elif result in ['1', '2', '4', '5']:
                print('机械臂暂停或运行过程中发生异常')
                break
            time.sleep(0.5)  # 每隔100ms检查一次状态


if __name__ == "__main__":
    app = QApplication(sys.argv)
    main_window = DetectionApp()
    main_window.show()
    sys.exit(app.exec_())

# 结合深度信息尝试对斜放料包进行抓取