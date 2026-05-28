#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扣式电池视觉检测系统 v4.2 - 紧急修复版"""

import ctypes
# Windows 高DPI适配：必须在创建任何 tkinter 窗口之前调用
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import glob
import math
import statistics
import time
import threading
import warnings
import pickle
from collections import Counter
from datetime import datetime

# --- BatteryAgent 本地智能助手 ---
try:
    import sys
    # battery_agent.py 与主程序同在 Desktop 下的 agent生成 目录中
    # battery_agent.py 与主程序在同一目录
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)
from battery_agent import BatteryAgent, create_agent_background
    BATTERY_AGENT_AVAILABLE = True
except Exception as _e:
    print(f"[Agent] 导入失败: {_e}")
    BATTERY_AGENT_AVAILABLE = False

# --- SmartAfter v3.0 集成 ---
try:
    # smartafter_integration.py 与主程序在同一目录
from smartafter_integration import SmartAfterClient, SmartAfterChatPanel, push_ng_alarm, update_device_health
    SMARTAFTER_AVAILABLE = True
    print("[SmartAfter] 集成模块导入成功")
except Exception as _e:
    print(f"[SmartAfter] 集成模块导入失败: {_e}")
    SMARTAFTER_AVAILABLE = False

# 抑制 pyzbar 底层 zbar 的 pdf417 警告（不影响功能但污染日志）
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from pyzbar.pyzbar import decode

# ---- WeChatQRCode 模型懒加载 ----
_wechat_qr_detector = None

def _get_wechat_qr_detector():
    """懒加载 WeChatQRCode 深度学习检测器（支持低对比度 DPM 码）"""
    global _wechat_qr_detector
    if _wechat_qr_detector is not None:
        return _wechat_qr_detector
    if not hasattr(cv2, 'wechat_qrcode_WeChatQRCode'):
        return None
    model_dir = os.path.join(os.path.expanduser("~"), "wechat_qrcode_models")
    files = ["detect.prototxt", "detect.caffemodel", "sr.prototxt", "sr.caffemodel"]
    paths = [os.path.join(model_dir, f) for f in files]
    if not all(os.path.exists(p) for p in paths):
        return None
    try:
        _wechat_qr_detector = cv2.wechat_qrcode_WeChatQRCode(*paths)
        return _wechat_qr_detector
    except Exception:
        return None

# ---- 物料类型自动识别分类器 ----
_material_classifier = None

MATERIAL_NAME_MAP = {
    "positive_shell": "正极壳",
    "positive_shim": "正极壳垫片",
    "negative_shell": "负极壳",
    "positive_plate": "正极片",
    "negative_plate": "锂片",
    "film": "隔膜",
    "shim": "垫片",
    "shrapnel": "弹片",
}
REVERSE_MATERIAL_MAP = {v: k for k, v in MATERIAL_NAME_MAP.items()}


def _load_material_classifier():
    """懒加载物料分类器模型"""
    global _material_classifier
    if _material_classifier is not None:
        return _material_classifier
    model_path = os.path.join(
        os.path.expanduser("~"), "Desktop", "agent生成", "material_classifier.pkl"
    )
    if not os.path.exists(model_path):
        return None
    try:
        with open(model_path, "rb") as f:
            _material_classifier = pickle.load(f)
        return _material_classifier
    except Exception:
        return None


def extract_material_features(img):
    """提取物料识别所需的 14 维视觉特征（12维颜色纹理 + 2维尺寸）"""
    h, w = img.shape[:2]
    orig_h, orig_w = h, w
    if max(h, w) > 512:
        scale = 512 / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ---- 尺寸特征：检测圆形物料半径（关键！区分正极壳/垫片）----
    small = cv2.resize(gray, (256, 256)) if max(h, w) > 256 else gray
    circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1.5, minDist=30,
                               param1=60, param2=25, minRadius=10, maxRadius=120)
    if circles is not None and len(circles[0]) > 0:
        circles_sorted = sorted(np.uint16(np.around(circles))[0], key=lambda c: c[2], reverse=True)
        detected_r = int(circles_sorted[0][2])
        scale_back = max(orig_h, orig_w) / max(small.shape)
        detected_r = int(detected_r * scale_back)
    else:
        detected_r = 0
    detected_area = int(np.pi * detected_r * detected_r)

    # 中心区域（聚焦物料本身，排除背景）
    cx, cy = w // 2, h // 2
    sz = min(h, w) // 3
    y1, y2 = max(0, cy - sz), min(h, cy + sz)
    x1, x2 = max(0, cx - sz), min(w, cx + sz)
    center = img[y1:y2, x1:x2]
    center_gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    center_hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV).astype(np.float32)

    h_mean = np.mean(center_hsv[:, :, 0])
    s_mean = np.mean(center_hsv[:, :, 1])
    v_mean = np.mean(center_hsv[:, :, 2])
    h_std = np.std(center_hsv[:, :, 0])
    s_std = np.std(center_hsv[:, :, 1])
    bright = np.mean(center_gray)
    bright_std = np.std(center_gray)
    lap = cv2.Laplacian(center_gray, cv2.CV_64F)
    texture = np.std(lap)
    edges = cv2.Canny(center_gray, 50, 150)
    edge_ratio = np.sum(edges > 0) / edges.size
    metal_mask = (center_hsv[:, :, 1] > 30) & (center_hsv[:, :, 2] > 120)
    metal_ratio = np.sum(metal_mask) / metal_mask.size
    b, g, r = cv2.split(center)
    rg_ratio = np.mean(r) / (np.mean(g) + 1e-6)
    rb_ratio = np.mean(r) / (np.mean(b) + 1e-6)

    return np.array([
        h_mean, s_mean, v_mean, h_std, s_std,
        bright, bright_std, texture, edge_ratio,
        metal_ratio, rg_ratio, rb_ratio,
        detected_r, detected_area,
    ])


def classify_material(img):
    """自动识别物料类型。
    返回: (english_key, confidence, chinese_name)
    confidence: 0~1, 5-NN 中同意票的比例
    """
    clf = _load_material_classifier()
    if clf is None:
        return None, 0.0, ""

    features = extract_material_features(img)
    x = (features - clf["mean"]) / clf["std"]

    # K-NN 推理 (k=5)
    dists = np.linalg.norm(clf["X_train"] - x, axis=1)
    nearest = np.argsort(dists)[:5]
    votes = Counter(clf["y_train"][nearest])
    top = votes.most_common(1)[0]
    pred_label = top[0]
    confidence = top[1] / 5.0

    chinese = MATERIAL_NAME_MAP.get(pred_label, pred_label)
    return pred_label, confidence, chinese


# 配置
IMAGE_BASE = os.path.join(os.path.expanduser("~"), "Desktop", "Image")
FOV_W_MM, FOV_H_MM = 40.0, 30.0
ALIGN_THRESH_MM = 2.0
RECHECK_THRESH_MM = 2.0

# 配色
BG = "#0f172a"
CARD = "#1e293b"
BORDER = "#334155"
HEADER = "#0ea5e9"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
GREEN = "#22c55e"
RED = "#ef4444"
BLUE = "#3b82f6"
ACCENT = HEADER
HEADER_BG = CARD

def imread_chinese(path):
    img = cv2.imread(path)
    if img is not None:
        return img
    try:
        from PIL import Image as PILImage
        pil_img = PILImage.open(path)
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except:
        pass
    try:
        with open(path, 'rb') as f:
            img_array = np.frombuffer(f.read(), np.uint8)
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    except:
        pass
    return None

class ImageViewerWindow(tk.Toplevel):
    """图像放大查看窗口 - 支持滚轮缩放和拖拽平移"""

    def __init__(self, parent, bgr_img, title="图像查看器"):
        super().__init__(parent)
        self.title(title)
        self.configure(bg="#0a0f1c")
        self.bgr_img = bgr_img
        self.rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        self.pil_img = Image.fromarray(self.rgb_img)
        self.img_w, self.img_h = self.pil_img.size

        # 窗口大小：默认 1400×1000，不超过屏幕 85%
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        win_w = min(1400, int(screen_w * 0.85))
        win_h = min(1000, int(screen_h * 0.85))
        self.geometry(f"{win_w}x{win_h}+{max(0, (screen_w - win_w) // 2)}+{max(0, (screen_h - win_h) // 2)}")

        # 信息栏
        info_bar = tk.Frame(self, bg="#1e293b", height=28)
        info_bar.pack(fill="x", side="top")
        info_bar.pack_propagate(False)
        self.lbl_info = tk.Label(info_bar, text=f"{self.img_w}x{self.img_h}  缩放: 100%  双击图像重置",
                                 bg="#1e293b", fg="#94a3b8", font=("Consolas", 10))
        self.lbl_info.pack(side="left", padx=10)
        tk.Button(info_bar, text="✕ 关闭", bg="#334155", fg="white", font=("Microsoft YaHei", 9),
                  relief="flat", command=self.destroy).pack(side="right", padx=10, pady=2)

        # Canvas
        self.canvas = tk.Canvas(self, bg="#0a0f1c", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        # 缩放和偏移
        self.scale = 1.0
        self.offset_x = win_w // 2
        self.offset_y = win_h // 2

        # 绑定事件
        self.canvas.bind("<MouseWheel>", self.on_mousewheel)
        self.canvas.bind("<Button-4>", self.on_mousewheel)
        self.canvas.bind("<Button-5>", self.on_mousewheel)
        self.canvas.bind("<ButtonPress-1>", self.on_drag_start)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_drag_end)
        self.canvas.bind("<Double-Button-1>", lambda e: self.fit_to_window())

        # 初始显示（适应窗口）
        self.after(50, self.fit_to_window)

    def fit_to_window(self):
        """将图像缩放以适应窗口"""
        cw = max(self.canvas.winfo_width(), 200)
        ch = max(self.canvas.winfo_height(), 150)
        if self.img_w == 0 or self.img_h == 0:
            return
        scale_w = cw / self.img_w
        scale_h = ch / self.img_h
        self.scale = min(scale_w, scale_h, 1.0)
        self.offset_x = cw // 2
        self.offset_y = ch // 2
        self.render()

    def render(self):
        """根据当前 scale 和 offset 渲染图像"""
        new_w = max(1, int(self.img_w * self.scale))
        new_h = max(1, int(self.img_h * self.scale))
        try:
            resized = self.pil_img.resize((new_w, new_h), Image.LANCZOS)
            self.photo = ImageTk.PhotoImage(resized)
            self.canvas.delete("all")
            self.canvas.create_image(self.offset_x, self.offset_y, anchor="center", image=self.photo)
            self.lbl_info.config(text=f"{self.img_w}x{self.img_h}  缩放: {self.scale*100:.0f}%  滚轮缩放 | 拖拽平移 | 双击重置")
        except Exception as e:
            print(f"渲染失败: {e}")

    def on_mousewheel(self, event):
        """滚轮缩放，以鼠标位置为中心"""
        if event.num == 5 or (hasattr(event, 'delta') and event.delta < 0):
            factor = 0.9
        else:
            factor = 1.1

        mx = event.x
        my = event.y

        # 缩放前鼠标位置相对于图像中心的偏移（图像坐标系）
        dx = (mx - self.offset_x) / self.scale if self.scale != 0 else 0
        dy = (my - self.offset_y) / self.scale if self.scale != 0 else 0

        self.scale *= factor
        self.scale = max(0.05, min(self.scale, 10.0))

        # 调整偏移，使鼠标下的图像点保持不变
        self.offset_x = mx - dx * self.scale
        self.offset_y = my - dy * self.scale

        self.render()

    def on_drag_start(self, event):
        self._drag_start_x = event.x
        self._drag_start_y = event.y
        self.canvas.config(cursor="fleur")

    def on_drag(self, event):
        dx = event.x - self._drag_start_x
        dy = event.y - self._drag_start_y
        self.offset_x += dx
        self.offset_y += dy
        self._drag_start_x = event.x
        self._drag_start_y = event.y
        self.render()

    def on_drag_end(self, event):
        self.canvas.config(cursor="")


def display_bgr(canvas, bgr_img, allow_zoom=True, zoom_title="图像查看器"):
    """将 BGR 图像显示到 Canvas 上。支持双击放大查看。"""
    try:
        cw = max(canvas.winfo_width(), 200)
        ch = max(canvas.winfo_height(), 150)
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        target_w = max(50, cw - 20)
        target_h = max(50, ch - 20)
        pil.thumbnail((target_w, target_h), Image.LANCZOS)
        photo = ImageTk.PhotoImage(pil)
        canvas.delete("all")
        canvas._photo = photo
        canvas.create_image(cw // 2, ch // 2, anchor="center", image=photo)

        # 保存原始图像并绑定双击放大
        if allow_zoom:
            canvas._bgr_img = bgr_img
            canvas._zoom_title = zoom_title
            if not getattr(canvas, '_viewer_bound', False):
                canvas.bind("<Double-Button-1>", lambda e, c=canvas: _open_image_viewer(c))
                canvas._viewer_bound = True
    except Exception as e:
        print(f"显示图像失败: {e}")
        canvas.delete("all")
        canvas.create_text(canvas.winfo_width() // 2, canvas.winfo_height() // 2,
                          text="图像显示失败", fill="red", font=("Microsoft YaHei", 9))


def _open_image_viewer(canvas):
    """双击 Canvas 时弹出放大窗口"""
    bgr_img = getattr(canvas, '_bgr_img', None)
    title = getattr(canvas, '_zoom_title', "图像查看器")
    if bgr_img is not None:
        ImageViewerWindow(canvas.winfo_toplevel(), bgr_img, title)

def detect_circles_hough(gray, min_r=30, max_r=400):
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT,
                               dp=1.2, minDist=100,
                               param1=50, param2=30,
                               minRadius=min_r, maxRadius=max_r)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        return [(int(c[0]), int(c[1]), int(c[2])) for c in circles[0]]
    return []

def detect_contour_circles(gray, min_area=500):
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circles = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            (x, y), r = cv2.minEnclosingCircle(cnt)
            circles.append((int(x), int(y), int(r), int(area)))
    return sorted(circles, key=lambda x: x[3], reverse=True)

def detect_double_film(img, circles):
    """隔膜双份检测 - 基于"外层圆附近的连续边缘弧段"。
    两个隔膜偏心叠放时，内层隔膜露出约30%，在外层圆边缘附近形成一段
    连续的额外边缘弧（可长达60°~150°）。单份隔膜不会有这么长的连续弧。
    方法A：霍夫圆多圆分析（两个大圆心有一定偏移）
    方法B：边缘弧段分析（外层圆附近有连续高密度边缘弧段）
    任一方法触发即判定为双份。完全不依赖亮度、面积比。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # ---- 获取主圆 ----
    if circles is not None and len(circles) > 0:
        main = max(circles, key=lambda c: c[2])
        cx, cy, r = float(main[0]), float(main[1]), float(main[2])
    else:
        # Fallback: detect main circle
        scale = 1024.0 / max(h, w)
        gray_s = cv2.resize(gray, None, fx=scale, fy=scale)
        h2, w2 = gray_s.shape
        hough = cv2.HoughCircles(gray_s, cv2.HOUGH_GRADIENT, dp=1.2, minDist=50,
                                 param1=80, param2=30, minRadius=50, maxRadius=min(h2,w2)//2)
        if hough is None or len(hough[0]) == 0:
            return False, 0, "正常(无圆)"
        cs = sorted(hough[0], key=lambda c: c[2], reverse=True)
        cx, cy, r = float(cs[0][0]) / scale, float(cs[0][1]) / scale, float(cs[0][2]) / scale

    # ---- 方法A：霍夫圆多圆分析 ----
    # 在缩放后的图像上做霍夫圆（更快），检测是否有多个大圆
    scale = 1024.0 / max(h, w)
    gray_s = cv2.resize(gray, None, fx=scale, fy=scale)
    h2, w2 = gray_s.shape
    hough_all = cv2.HoughCircles(gray_s, cv2.HOUGH_GRADIENT, dp=1.2, minDist=50,
                                 param1=80, param2=30, minRadius=50, maxRadius=min(h2,w2)//2)
    if hough_all is not None and len(hough_all[0]) >= 2:
        cs_all = sorted(hough_all[0], key=lambda c: c[2], reverse=True)
        r_max = cs_all[0][2]
        # 找半径相近的大圆
        similar = [c for c in cs_all if c[2] > r_max * 0.85]
        if len(similar) >= 2:
            # 找圆心距离最近的配对
            min_dist = float('inf')
            for i in range(len(similar)):
                for j in range(i + 1, len(similar)):
                    dist = math.hypot(similar[i][0] - similar[j][0], similar[i][1] - similar[j][1])
                    if dist < min_dist:
                        min_dist = dist
            # 25px ~ r*0.35 范围内的偏移表示双份
            if 25.0 < min_dist < r_max * 0.35:
                return True, min_dist, f"双份隔膜(霍夫双圆距{min_dist:.0f}px)"

    # ---- 方法B：边缘弧段分析 ----
    # 在外层圆边缘附近搜索额外边缘
    gray_s_u8 = np.clip(gray_s, 0, 255).astype(np.uint8)
    edges = cv2.Canny(gray_s_u8, 50, 150)

    # Ring: r-15 to r+70 (capture inner film edge slightly outside main circle)
    # 用浮点坐标计算ring mask
    cx_s, cy_s, r_s = cx * scale, cy * scale, r * scale
    ring_mask = np.zeros_like(edges)
    cv2.circle(ring_mask, (int(cx_s), int(cy_s)), int(r_s + 70), 255, -1)
    cv2.circle(ring_mask, (int(cx_s), int(cy_s)), int(r_s - 15), 0, -1)
    ring_edges = cv2.bitwise_and(edges, ring_mask)

    ys, xs = np.where(ring_edges > 0)
    if len(xs) < 80:
        return False, 0, "正常(无额外边缘)"

    # 按角度分组（36 bins，每bin 10°）
    angles = np.arctan2(ys - cy_s, xs - cx_s) * 180 / np.pi
    angles = (angles + 360) % 360
    hist, _ = np.histogram(angles, bins=36, range=(0, 360))
    mean_count = np.mean(hist)
    if mean_count < 1:
        return False, 0, "正常(边缘太少)"

    high_bins = hist > mean_count * 1.5

    # 找最长连续高密度段（考虑首尾环绕）
    max_seg = 0
    cur_seg = 0
    for i in range(36):
        if high_bins[i]:
            cur_seg += 1
            max_seg = max(max_seg, cur_seg)
        else:
            cur_seg = 0
    # Wrap-around
    if high_bins[0] and high_bins[-1]:
        head = 0
        for i in range(36):
            if high_bins[i]:
                head += 1
            else:
                break
        tail = 0
        for i in range(35, -1, -1):
            if high_bins[i]:
                tail += 1
            else:
                break
        max_seg = max(max_seg, head + tail)

    max_angle_span = max_seg * 10.0  # degrees
    threshold_angle = 60.0

    if max_angle_span >= threshold_angle:
        return True, max_angle_span, f"双份隔膜(边缘弧段{max_angle_span:.0f}°)"

    # 都不满足
    return False, max_angle_span, f"正常(弧段{max_angle_span:.0f}°)"

def detect_film_presence(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cx, cy = w // 2, h // 2
    roi_size = min(h, w) // 3
    center_roi = gray[cy-roi_size:cy+roi_size, cx-roi_size:cx+roi_size]
    if center_roi.size == 0:
        return False, 0, "ROI错误"
    mean_bright = np.mean(center_roi)
    edges = cv2.Canny(gray, 30, 100)
    edge_density = np.sum(edges > 0) / edges.size
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white_ratio = np.sum(binary > 0) / binary.size
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_v = np.mean(hsv[:, :, 2])
    
    score = 0
    if mean_bright > 100: score += 1
    if 0.005 < edge_density < 0.1: score += 1
    if white_ratio > 0.3: score += 1
    if mean_v > 100: score += 1
    
    is_present = score >= 3
    conf = score / 4
    msg = f"隔膜{'存在' if is_present else '丢失'} (置信度:{conf:.0%})"
    return is_present, conf, msg

def detect_film_presence_v2(img):
    """改进版隔膜检测，适配复检隔膜图像特征"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cx, cy = w // 2, h // 2
    roi_size = min(h, w) // 3
    center_roi = gray[cy-roi_size:cy+roi_size, cx-roi_size:cx+roi_size]
    if center_roi.size == 0:
        return False, 0, "ROI错误"
    mean_bright = np.mean(center_roi)
    edges = cv2.Canny(gray, 30, 100)
    edge_density = np.sum(edges > 0) / edges.size
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white_ratio = np.sum(binary > 0) / binary.size
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_v = np.mean(hsv[:, :, 2])
    
    score = 0
    if mean_bright > 80: score += 1
    if edge_density > 0.01: score += 1
    if white_ratio > 0.5: score += 1
    if mean_v > 80: score += 1
    
    is_present = score >= 3
    conf = score / 4
    msg = f"隔膜{'存在' if is_present else '丢失'} (置信度:{conf:.0%})"
    return is_present, conf, msg

def detect_film_recheck(img_path):
    """复检 - 隔膜存在检测（新逻辑 v5）"""
    try:
        img = imread_chinese(img_path)
        if img is None:
            return None, {"error": "无法读取图像"}
        max_size = 1024
        h, w = img.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img = cv2.resize(img, None, fx=scale, fy=scale)
            h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        px_to_mm_x = FOV_W_MM / w
        px_to_mm_y = FOV_H_MM / h
        result_img = img.copy()
        cx_img, cy_img = w // 2, h // 2
        
        # ---- 1. 先用大掩模找中心暗圆（temp_dark）----
        def find_temp_dark():
            temp_r = int(min(h, w) * 0.35)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask, (cx_img, cy_img), temp_r, 255, -1)
            pixels = gray[mask == 255]
            if len(pixels) == 0:
                return None
            for pct in (20, 30):
                thresh = int(np.percentile(pixels, pct))
                _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
                binary = cv2.bitwise_and(binary, mask)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                best = None
                best_score = -1
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < 50:
                        continue
                    M = cv2.moments(cnt)
                    if M['m00'] == 0:
                        continue
                    cx_m = int(M['m10'] / M['m00'])
                    cy_m = int(M['m01'] / M['m00'])
                    dist = math.hypot(cx_m - cx_img, cy_m - cy_img)
                    if dist >= temp_r * 0.8:
                        continue
                    eq_r = int(np.sqrt(area / np.pi))
                    if eq_r < 15 or eq_r > temp_r * 0.85:
                        continue
                    # 大幅加强靠近图像中心的权重，防止大轮廓偏离
                    score = area * 0.5 - dist * 100.0
                    if score > best_score:
                        best_score = score
                        best = (area, eq_r, (cx_m, cy_m))
                if best:
                    return best
            return None
        
        temp_dark = find_temp_dark()
        temp_dc = temp_dark[2] if temp_dark else None
        temp_dr = temp_dark[1] if temp_dark else None
        
        # ---- 2. 验证暗圆真伪（中心灰区只需略暗于周围亮区）----
        def validate_dark(dc, dr, shell_center, shell_r):
            if dc is None:
                return False
            mask_shell = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask_shell, shell_center, int(shell_r * 0.85), 255, -1)
            mask_dark = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask_dark, dc, int(dr * 0.8), 255, -1)
            annulus = mask_shell.copy()
            cv2.circle(annulus, dc, int(dr * 1.2), 0, -1)
            dark_pixels = gray[mask_dark == 255]
            annulus_pixels = gray[annulus == 255]
            if len(dark_pixels) == 0 or len(annulus_pixels) == 0:
                return False
            dark_mean = float(np.mean(dark_pixels))
            annulus_mean = float(np.mean(annulus_pixels))
            # 中心极片区是灰色，只需略暗于周围亮区（避免太严格把真目标过滤掉）
            return (annulus_mean - dark_mean) > 5.0
        
        # ---- 2.5 距离变换精修中心：对非规则圆形区域更鲁棒 ----
        def refine_center_by_dist(cnt, shell_center):
            """用距离变换找轮廓的真正几何中心，替代 minEnclosingCircle 的形心"""
            if cnt is None or len(cnt) < 5:
                return None
            contour_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(contour_mask, [cnt], -1, 255, -1)
            dist_transform = cv2.distanceTransform(contour_mask, cv2.DIST_L2, 5)
            _, _, _, max_loc = cv2.minMaxLoc(dist_transform)
            # 只在距离变换中心附近重新拟合等效半径
            eq_r = int(np.sqrt(cv2.contourArea(cnt) / np.pi))
            return (max_loc[0], max_loc[1], eq_r)
        
        # ---- 3. 找 shell 候选（轮廓分析优先 + Hough fallback）----
        def find_shell_candidates():
            # 方法 A: 轮廓分析（对大/小图都鲁棒，且快）
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cands = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 1000:
                    continue
                (x, y), r = cv2.minEnclosingCircle(cnt)
                if math.hypot(x - cx_img, y - cy_img) < min(w, h) * 0.35 and r > min(w, h) * 0.15:
                    mask_shell = np.zeros((h, w), dtype=np.uint8)
                    cv2.circle(mask_shell, (int(x), int(y)), int(r * 0.85), 255, -1)
                    shell_pixels = gray[mask_shell == 255]
                    mean_bright = float(np.mean(shell_pixels)) if len(shell_pixels) > 0 else 0.0
                    cands.append((mean_bright, int(r), area, (int(x), int(y))))
            if cands:
                return cands
            
            # 方法 B: Hough fallback（小半径限制，避免慢）
            max_r = min(h, w) // 2
            blurred2 = cv2.GaussianBlur(gray, (9, 9), 2)
            circles = cv2.HoughCircles(blurred2, cv2.HOUGH_GRADIENT,
                                       dp=1.2, minDist=100, param1=50, param2=30,
                                       minRadius=50, maxRadius=max_r)
            cands = []
            if circles is not None:
                for c in np.uint16(np.around(circles))[0]:
                    x, y, r = int(c[0]), int(c[1]), int(c[2])
                    if math.hypot(x - cx_img, y - cy_img) < min(w, h) * 0.35 and r > min(w, h) * 0.15:
                        mask_shell = np.zeros((h, w), dtype=np.uint8)
                        cv2.circle(mask_shell, (x, y), int(r * 0.85), 255, -1)
                        shell_pixels = gray[mask_shell == 255]
                        mean_bright = float(np.mean(shell_pixels)) if len(shell_pixels) > 0 else 0.0
                        cands.append((mean_bright, r, 0, (x, y)))
            return cands
        
        candidates = find_shell_candidates()
        
        # 选择 shell：优先包含 temp_dark 的候选，再选平均亮度最高的
        shell = None
        if temp_dc and candidates:
            valid = [c for c in candidates if math.hypot(c[3][0] - temp_dc[0], c[3][1] - temp_dc[1]) < c[1] * 0.75]
            if valid:
                valid.sort(key=lambda c: c[0], reverse=True)
                shell = valid[0]
        if shell is None and candidates:
            candidates.sort(key=lambda c: c[0], reverse=True)
            shell = candidates[0]
        if shell is None:
            # 最终 fallback
            shell_r = min(h, w) // 3
            shell = (0.0, shell_r, 0, (cx_img, cy_img))
        
        mean_bright, sr, _, (sx, sy) = shell
        
        # ---- 4. 在选定的 shell 内部找暗圆（中心电极），多阈值候选 + 距离变换修正 ----
        dark_circle = None
        offset_mm = 0.0
        mask_shell = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask_shell, (sx, sy), int(sr * 0.85), 255, -1)
        shell_pixels = gray[mask_shell == 255]
        
        if len(shell_pixels) > 0:
            min_dark_area = max(500, int(sr * sr * 0.02))
            cand_list = []   # (cx, cy, r, score)
            dt_center = None
            for pct in (15, 25, 35):
                thresh_val = int(np.percentile(shell_pixels, pct))
                _, dark_binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY_INV)
                dark_binary = cv2.bitwise_and(dark_binary, mask_shell)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                dark_binary = cv2.morphologyEx(dark_binary, cv2.MORPH_CLOSE, kernel)
                dark_binary = cv2.morphologyEx(dark_binary, cv2.MORPH_OPEN, kernel)
                contours, _ = cv2.findContours(dark_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < min_dark_area:
                        continue
                    (x, y), r = cv2.minEnclosingCircle(cnt)
                    dist_to_shell = math.hypot(x - sx, y - sy)
                    # 必须严格靠近 shell 中心（极片就在正中间）
                    if dist_to_shell >= sr * 0.25 or r < 10 or r > sr * 0.85:
                        continue
                    circ = area / (np.pi * r * r) if r > 0 else 0
                    # 放宽圆度：极片+隔膜+电解液组合区域不一定是标准圆
                    if circ < 0.20:
                        continue
                    M = cv2.moments(cnt)
                    if M['m00'] > 0:
                        cx_m = int(M['m10'] / M['m00'])
                        cy_m = int(M['m01'] / M['m00'])
                    else:
                        cx_m, cy_m = int(x), int(y)
                    if validate_dark((cx_m, cy_m), int(r), (sx, sy), sr):
                        score = area * circ
                        cand_list.append((cx_m, cy_m, int(r), score))
                # 记录 pct-15 最大轮廓的距离变换几何中心，用于后续修正
                if pct == 15 and contours:
                    largest = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(largest) >= min_dark_area:
                        (x, y), r = cv2.minEnclosingCircle(largest)
                        if math.hypot(x - sx, y - sy) < sr * 0.6 and r >= 15 and r <= sr * 0.85:
                            contour_mask = np.zeros((h, w), dtype=np.uint8)
                            cv2.drawContours(contour_mask, [largest], -1, 255, -1)
                            dist_transform = cv2.distanceTransform(contour_mask, cv2.DIST_L2, 5)
                            _, _, _, max_loc = cv2.minMaxLoc(dist_transform)
                            dt_center = max_loc
            
            best_dark = None
            if cand_list:
                # 优先选靠近 shell 几何中心且面积大的候选，而不是简单 median
                # 因为median会把偏移的异常候选也平均进来
                def _score(c):
                    dist_to_shell_center = math.hypot(c[0] - sx, c[1] - sy)
                    # 面积分高，距离 shell 中心越近分越高
                    return c[3] - dist_to_shell_center * 50.0
                cand_list_sorted = sorted(cand_list, key=_score, reverse=True)
                best = cand_list_sorted[0]
                best_dark = (best[0], best[1], best[2])
            
            if best_dark:
                dark_circle = best_dark
                offset_mm = math.hypot((best_dark[0] - sx) * px_to_mm_x, (best_dark[1] - sy) * px_to_mm_y)
        
        # 隔膜判定：亮度+暗圆存在性综合判断（中心灰区不需要特别亮）
        has_film = mean_bright >= 80.0 or dark_circle is not None
        
        # ---- 5. 判定 ----
        defects = []
        if not has_film:
            defects.append("隔膜丢失")
        if not dark_circle:
            defects.append("未检测到中心电极")
        elif offset_mm > 2.0:
            defects.append(f"隔膜偏移{offset_mm:.2f}mm")
        
        status = "NG" if defects else "OK"
        color = (0, 255, 0) if status == "OK" else (0, 0, 255)
        
        cv2.circle(result_img, (sx, sy), sr, (255, 0, 0), 3)
        if dark_circle:
            cv2.circle(result_img, (dark_circle[0], dark_circle[1]), dark_circle[2], (0, 0, 255), 3)
            cv2.circle(result_img, (sx, sy), 5, (255, 0, 0), -1)
            cv2.circle(result_img, (dark_circle[0], dark_circle[1]), 5, (0, 0, 255), -1)
            cv2.line(result_img, (sx, sy), (dark_circle[0], dark_circle[1]), (0, 255, 255), 2)
        
        cv2.putText(result_img, status, (w - 120, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
        info_text = f"Bright:{mean_bright:.0f} OFF:{offset_mm:.2f}mm"
        cv2.putText(result_img, info_text, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return result_img, {
            "status": status,
            "has_film": has_film,
            "mean_bright": mean_bright,
            "offset_mm": offset_mm,
            "defects": defects
        }
    except Exception as e:
        print(f"隔膜复检错误: {e}")
        return None, {"error": f"检测异常: {str(e)[:100]}"}

def detect_electrolyte_recheck(img_path):
    """复检 - 电解液检测"""
    try:
        img = imread_chinese(img_path)
        if img is None:
            return None, {"error": "无法读取图像"}
        max_size = 1024
        h, w = img.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img = cv2.resize(img, None, fx=scale, fy=scale)
            h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        px_to_mm_x = FOV_W_MM / w
        px_to_mm_y = FOV_H_MM / h
        result_img = img.copy()
        cx_img, cy_img = w // 2, h // 2
        
        def find_shell_candidates():
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cands = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 1000:
                    continue
                (x, y), r = cv2.minEnclosingCircle(cnt)
                if math.hypot(x - cx_img, y - cy_img) < min(w, h) * 0.35 and r > min(w, h) * 0.15:
                    mask_shell = np.zeros((h, w), dtype=np.uint8)
                    cv2.circle(mask_shell, (int(x), int(y)), int(r * 0.85), 255, -1)
                    shell_pixels = gray[mask_shell == 255]
                    mean_bright = float(np.mean(shell_pixels)) if len(shell_pixels) > 0 else 0.0
                    cands.append((mean_bright, int(r), area, (int(x), int(y))))
            if cands:
                return cands
            max_r = min(h, w) // 2
            blurred2 = cv2.GaussianBlur(gray, (9, 9), 2)
            circles = cv2.HoughCircles(blurred2, cv2.HOUGH_GRADIENT,
                                       dp=1.2, minDist=100, param1=50, param2=30,
                                       minRadius=50, maxRadius=max_r)
            cands = []
            if circles is not None:
                for c in np.uint16(np.around(circles))[0]:
                    x, y, r = int(c[0]), int(c[1]), int(c[2])
                    if math.hypot(x - cx_img, y - cy_img) < min(w, h) * 0.35 and r > min(w, h) * 0.15:
                        mask_shell = np.zeros((h, w), dtype=np.uint8)
                        cv2.circle(mask_shell, (x, y), int(r * 0.85), 255, -1)
                        shell_pixels = gray[mask_shell == 255]
                        mean_bright = float(np.mean(shell_pixels)) if len(shell_pixels) > 0 else 0.0
                        cands.append((mean_bright, r, 0, (x, y)))
            return cands
        
        candidates = find_shell_candidates()
        shell = None
        if candidates:
            candidates.sort(key=lambda c: c[0], reverse=True)
            shell = candidates[0]
        if shell is None:
            shell_r = min(h, w) // 3
            shell = (0.0, shell_r, 0, (cx_img, cy_img))
        mean_bright, sr, _, (sx, sy) = shell
        
        def validate_dark(dc, dr, shell_center, shell_r):
            if dc is None:
                return False
            mask_shell = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask_shell, shell_center, int(shell_r * 0.85), 255, -1)
            mask_dark = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask_dark, dc, int(dr * 0.8), 255, -1)
            annulus = mask_shell.copy()
            cv2.circle(annulus, dc, int(dr * 1.1), 0, -1)
            dark_pixels = gray[mask_dark == 255]
            annulus_pixels = gray[annulus == 255]
            if len(dark_pixels) == 0 or len(annulus_pixels) == 0:
                return False
            return float(np.mean(annulus_pixels)) - float(np.mean(dark_pixels)) > 20.0
        
        dark_circle = None
        mask_shell = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask_shell, (sx, sy), int(sr * 0.85), 255, -1)
        shell_pixels = gray[mask_shell == 255]
        if len(shell_pixels) > 0:
            min_dark_area = max(500, int(sr * sr * 0.02))
            cand_list = []
            for pct in (15, 25, 35):
                thresh_val = int(np.percentile(shell_pixels, pct))
                _, dark_binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY_INV)
                dark_binary = cv2.bitwise_and(dark_binary, mask_shell)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                dark_binary = cv2.morphologyEx(dark_binary, cv2.MORPH_CLOSE, kernel)
                dark_binary = cv2.morphologyEx(dark_binary, cv2.MORPH_OPEN, kernel)
                contours, _ = cv2.findContours(dark_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < min_dark_area:
                        continue
                    (x, y), r = cv2.minEnclosingCircle(cnt)
                    dist_to_shell = math.hypot(x - sx, y - sy)
                    if dist_to_shell >= sr * 0.6 or r < 15 or r > sr * 0.85:
                        continue
                    circ = area / (np.pi * r * r) if r > 0 else 0
                    if circ < 0.35:
                        continue
                    M = cv2.moments(cnt)
                    if M['m00'] > 0:
                        cx_m = int(M['m10'] / M['m00'])
                        cy_m = int(M['m01'] / M['m00'])
                    else:
                        cx_m, cy_m = int(x), int(y)
                    # 强几何中心约束 + 评分
                    dist_to_img_center = math.hypot(cx_m - cx_img, cy_m - cy_img)
                    if dist_to_img_center > min(w, h) * 0.15:
                        continue
                    if validate_dark((cx_m, cy_m), int(r), (sx, sy), sr):
                        score = area * circ - dist_to_img_center * 2.0
                        cand_list.append((cx_m, cy_m, int(r), score))
                
            if cand_list:
                best = max(cand_list, key=lambda c: c[3])
                dark_circle = (best[0], best[1], best[2])
        
        has_electrolyte = False
        std_val = 0.0
        spot_ratio = 0.0
        grad_score = 0.0
        if dark_circle:
            dcx, dcy, dr = dark_circle
            inner_r = int(dr * 0.7)
            mask_inner = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask_inner, (dcx, dcy), inner_r, 255, -1)
            inner_pixels = gray[mask_inner == 255]
            std_val = float(np.std(inner_pixels)) if len(inner_pixels) > 0 else 0.0
            
            # 方法1：亮斑检测（电解液水滴会产生反光亮点）
            roi = gray.copy()
            roi[mask_inner == 0] = 0
            mean_in = float(np.mean(inner_pixels)) if len(inner_pixels) > 0 else 128.0
            _, bright_spots = cv2.threshold(roi, int(mean_in + 12), 255, cv2.THRESH_BINARY)
            spots_contours, _ = cv2.findContours(bright_spots, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            spot_area = sum(cv2.contourArea(c) for c in spots_contours if cv2.contourArea(c) > 3)
            total_inner = int(np.sum(mask_inner > 0))
            spot_ratio = spot_area / total_inner if total_inner > 0 else 0.0
            
            # 方法2：梯度/纹理检测（电解液边缘丰富，局部方差大）
            y1, y2 = max(0, dcy - inner_r), min(h, dcy + inner_r)
            x1, x2 = max(0, dcx - inner_r), min(w, dcx + inner_r)
            roi_gray = gray[y1:y2, x1:x2]
            if roi_gray.size > 0:
                lap = cv2.Laplacian(roi_gray, cv2.CV_64F)
                grad_score = float(np.var(lap))
            
            # 综合判定：标准差够大 或 有足够亮斑 或 纹理丰富
            has_electrolyte = (std_val >= 8.0) or (spot_ratio > 0.015) or (grad_score > 300.0)
        
        defects = []
        if not has_electrolyte:
            defects.append("无电解液")
        
        status = "NG" if defects else "OK"
        color = (0, 255, 0) if status == "OK" else (0, 0, 255)
        
        cv2.circle(result_img, (sx, sy), sr, (255, 0, 0), 3)
        if dark_circle:
            cv2.circle(result_img, (dark_circle[0], dark_circle[1]), dark_circle[2], (0, 0, 255), 3)
        if has_electrolyte:
            cv2.putText(result_img, "Electrolyte OK", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(result_img, "No Electrolyte", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.putText(result_img, status, (w - 120, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
        info_text = f"Bright:{mean_bright:.0f} STD:{std_val:.1f}" if dark_circle else f"Bright:{mean_bright:.0f}"
        cv2.putText(result_img, info_text, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return result_img, {
            "status": status,
            "has_electrolyte": has_electrolyte,
            "mean_bright": mean_bright,
            "defects": defects
        }
    except Exception as e:
        print(f"电解液复检错误: {e}")
        return None, {"error": f"检测异常: {str(e)[:100]}"}

def detect_battery_recheck(img_path):
    """复检 - 成品检测（锂电池），检测负极壳是否在正极壳内且居中"""
    try:
        img = imread_chinese(img_path)
        if img is None:
            return None, {"error": "无法读取图像"}
        max_size = 1024
        h, w = img.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img = cv2.resize(img, None, fx=scale, fy=scale)
            h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        result_img = img.copy()
        px_to_mm_x = FOV_W_MM / w
        px_to_mm_y = FOV_H_MM / h
        cx_img, cy_img = w // 2, h // 2
        
        # 1. 找负极壳内圈轮廓候选（inner）——用形态学轮廓检测
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        contour_candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 1000:
                continue
            (x, y), r = cv2.minEnclosingCircle(cnt)
            if math.hypot(x-cx_img, y-cy_img) < min(w, h)*0.25 and r < min(w, h)*0.45:
                contour_candidates.append((int(r), area, (int(x), int(y))))
        contour_candidates.sort(key=lambda c: c[0], reverse=True)
        
        # 2. 找正极壳外圈（shell）——优先用 Hough，并用轮廓 inner 约束避免假阳性
        shell = None
        inner = None
        hough_circles = detect_circles_hough(gray, min_r=50, max_r=min(h, w)//2)
        if hough_circles:
            center_candidates = [c for c in hough_circles
                                if math.hypot(c[0]-cx_img, c[1]-cy_img) < min(w, h)*0.25]
            if center_candidates:
                center_candidates.sort(key=lambda c: c[2], reverse=True)
                # 先用轮廓候选约束：Hough 圆应包裹最大的轮廓且圆心接近
                if contour_candidates:
                    inner_r, inner_area, (inner_x, inner_y) = contour_candidates[0]
                    for c in center_candidates:
                        if c[2] > inner_r * 1.05:
                            dist = math.hypot(c[0]-inner_x, c[1]-inner_y)
                            if dist < inner_r * 0.4:
                                shell = c
                                break
                # 若约束失败，回退到最大 Hough 圆
                if shell is None:
                    shell = center_candidates[0]
        
        # 3. 配对 inner
        if shell:
            for c in contour_candidates:
                r, area, (x, y) = c
                if r < shell[2] * 0.95:
                    offset_px = math.hypot(x - shell[0], y - shell[1])
                    if offset_px < shell[2] * 0.3:
                        inner = (x, y, r)
                        break
        else:
            # Hough 失败时，尝试从轮廓中直接配对
            if len(contour_candidates) >= 2:
                for i in range(len(contour_candidates)):
                    for j in range(i+1, len(contour_candidates)):
                        r1, a1, c1 = contour_candidates[i]
                        r2, a2, c2 = contour_candidates[j]
                        if r1 <= 0 or r2 <= 0:
                            continue
                        ratio = r1 / r2
                        dist = math.hypot(c1[0]-c2[0], c1[1]-c2[1])
                        if 1.05 < ratio < 1.5 and dist < r2 * 0.3:
                            shell = c1 + (r1,)
                            inner = c2 + (r2,)
                            break
                    if shell and inner:
                        break
        
        # 3. 可视化
        if shell:
            cv2.circle(result_img, (shell[0], shell[1]), shell[2], (255, 0, 0), 3)  # 蓝圈：正极壳
        if inner:
            cv2.circle(result_img, (inner[0], inner[1]), inner[2], (0, 0, 255), 3)   # 红圈：负极壳
            if shell:
                cv2.circle(result_img, (shell[0], shell[1]), 5, (255, 0, 0), -1)
                cv2.circle(result_img, (inner[0], inner[1]), 5, (0, 0, 255), -1)
                cv2.line(result_img, (shell[0], shell[1]), (inner[0], inner[1]), (0, 255, 255), 2)
        
        # 4. 判定逻辑
        defects = []
        offset_mm = 0.0
        if not shell:
            defects.append("未检测到正极壳")
        elif not inner:
            defects.append("负极壳缺失")
        else:
            offset_mm = math.hypot((inner[0]-shell[0])*px_to_mm_x,
                                   (inner[1]-shell[1])*px_to_mm_y)
            if offset_mm > RECHECK_THRESH_MM:
                defects.append(f"负极壳偏移{offset_mm:.2f}mm")
            if inner[2] < shell[2] * 0.4:
                defects.append("负极壳异常")
        
        status = "NG" if defects else "OK"
        color = (0, 255, 0) if status == "OK" else (0, 0, 255)
        cv2.putText(result_img, status, (w-120, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
        
        if shell and inner:
            cv2.putText(result_img, f"OFF:{offset_mm:.2f}mm", (10, h-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        elif not shell:
            cv2.putText(result_img, "NO SHELL", (10, h-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            cv2.putText(result_img, "NO INNER", (10, h-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return result_img, {
            "status": status,
            "offset_mm": offset_mm,
            "defects": defects
        }
    except Exception as e:
        print(f"成品复检错误: {e}")
        return None, {"error": f"检测异常: {str(e)[:100]}"}

def detect_qrcode(img, shell_center=None, shell_radius=None, result_img=None,
                    draw_box=True, box_color=(0, 255, 255)):
    """二维码识别 - 基于壳体位置定位 ROI，WeChatQRCode 多尺度优先，pyzbar 回退。
    针对激光刻印 DPM 码优化。WeChatQRCode 对输入尺寸极其敏感，
    因此尝试多个离散尺寸（300/500/350/450/250/600px）以提高成功率。
    """
    t0 = time.time()
    try:
        h, w = img.shape[:2]

        # ---- 基于壳体位置确定 ROI ----
        if shell_center is not None and shell_radius is not None:
            cx, cy = int(shell_center[0]), int(shell_center[1])
            r = int(shell_radius)
            margin = int(r * 0.2)
            x1 = max(0, cx - r - margin)
            y1 = max(0, cy - r - margin)
            x2 = min(w, cx + r + margin)
            y2 = min(h, cy + r + margin)
        else:
            cx, cy = w // 2, h // 2
            sz = min(w, h) // 2
            x1, y1 = max(0, cx - sz), max(0, cy - sz)
            x2, y2 = min(w, cx + sz), min(h, cy + sz)

        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            return ""

        # 在结果图上画出二维码 ROI 框
        if result_img is not None and draw_box:
            cv2.rectangle(result_img, (x1, y1), (x2, y2), box_color, 2)
            label = "QR-ROI" if box_color == (0, 255, 255) else "QR-ROI?"
            cv2.putText(result_img, label, (x1 + 3, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2)

        rh, rw = roi.shape[:2]

        # ---- 阶段 1: WeChatQRCode 多尺度 ----
        detector = _get_wechat_qr_detector()
        if detector is not None:
            # 离线测试表明最佳识别尺寸分散在 200-600px 范围
            # 按经验成功率排序：300/500 覆盖最多，350 覆盖特殊案例
            test_sizes = [300, 500, 350, 450, 250, 600]

            for sz in test_sizes:
                if (time.time() - t0) * 1000 > 700:
                    break

                if max(rh, rw) > sz:
                    sc = sz / max(rh, rw)
                    test = cv2.resize(roi, None, fx=sc, fy=sc)
                else:
                    test = roi

                results, _ = detector.detectAndDecode(test)
                for r in results:
                    if r and len(r) >= 3:
                        elapsed = (time.time() - t0) * 1000
                        print(f"[QR] WeChatQRCode({sz}px) 识别成功: {r} ({elapsed:.0f}ms)")
                        return r

        # ---- 阶段 2: pyzbar 回退（限制 800px，pyzbar 对大图效果差）----
        if max(rh, rw) > 800:
            sc = 800 / max(rh, rw)
            roi_small = cv2.resize(roi, None, fx=sc, fy=sc)
        else:
            roi_small = roi

        gray = cv2.cvtColor(roi_small, cv2.COLOR_BGR2GRAY) if len(roi_small.shape) == 3 else roi_small

        for src in [roi_small, gray]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    results = decode(src)
                    if results:
                        data = results[0].data.decode('utf-8', errors='replace')
                        elapsed = (time.time() - t0) * 1000
                        print(f"[QR] pyzbar 识别成功: {data} ({elapsed:.0f}ms)")
                        return data
                except Exception:
                    pass

        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        for prep in [enhanced,
                     cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 21, 5)]:
            rgb = cv2.cvtColor(prep, cv2.COLOR_GRAY2RGB) if len(prep.shape) == 2 else prep
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    results = decode(rgb)
                    if results:
                        data = results[0].data.decode('utf-8', errors='replace')
                        elapsed = (time.time() - t0) * 1000
                        print(f"[QR] pyzbar 识别成功(增强): {data} ({elapsed:.0f}ms)")
                        return data
                except Exception:
                    pass

        elapsed = (time.time() - t0) * 1000
        print(f"[QR] 未识别到二维码 ({elapsed:.0f}ms)")
        return ""
    except Exception as e:
        print(f"[QR] 检测异常: {e}")
        return ""


def detect_positive_plate_integrity(img, center, plate_radius):
    """
    正极片完整性检测：综合圆度 + 扇区极值比 + 面积比
    正极片应该是接近完美的圆形，任何方向的缺损/不规整都能被检出
    
    参数:
        img: BGR图像
        center: (cx, cy) 正极片中心（来自Hough圆检测，已准确）
        plate_radius: 正极片期望半径（像素），约为检测圆半径的0.65倍
    
    返回:
        (is_ok, circularity, area_ratio, sector_ratio)
        is_ok: True=完整, False=不规整
        circularity: 圆度（完美圆=1.0）
        area_ratio: 实际面积/期望面积
        sector_ratio: 扇区最小半径/最大半径（<0.70=某方向明显缺损）
    """
    import numpy as np
    cx, cy = int(center[0]), int(center[1])
    h, w = img.shape[:2]
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 创建ROI掩码：以center为中心，plate_radius为半径的圆
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(roi_mask, (cx, cy), int(plate_radius), 255, -1)
    
    # 在ROI内，正极片是深色的（灰度值较低）
    roi_values = gray[roi_mask > 0]
    if len(roi_values) == 0:
        return False, 0, 0, 0
    
    # 取ROI内灰度值的较低50%作为正极片区域（经验值，比35%更能提取完整轮廓）
    dark_threshold = np.percentile(roi_values, 50)
    
    # 二值化：提取正极片区域
    plate_mask = np.zeros((h, w), dtype=np.uint8)
    plate_mask[(gray <= dark_threshold) & (roi_mask > 0)] = 255
    
    # 轻微形态学操作：只去噪，不过度平滑边缘
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    plate_mask = cv2.morphologyEx(plate_mask, cv2.MORPH_OPEN, kernel)
    
    # 找轮廓
    contours, _ = cv2.findContours(plate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, 0, 0, 0
    
    # 取最大轮廓（正极片主体）
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, True)
    
    if perimeter == 0 or area < 500:
        return False, 0, 0, 0
    
    # 1. 圆度 = 4π×面积/周长²，完美圆=1.0
    circularity = 4 * np.pi * area / (perimeter ** 2)
    
    # 2. 面积比
    expected_area = np.pi * plate_radius ** 2
    area_ratio = area / expected_area
    
    # 3. 扇区极值比：将轮廓按角度分扇区，找最小/最大平均半径
    # 能检测特定方向的缺损（如上方缺角、边缘不规整）
    M = cv2.moments(largest)
    if M["m00"] > 0:
        mc_x = int(M["m10"] / M["m00"])
        mc_y = int(M["m01"] / M["m00"])
    else:
        mc_x, mc_y = cx, cy
    
    points = largest.reshape(-1, 2)
    dx = points[:, 0] - mc_x
    dy = points[:, 1] - mc_y
    distances = np.sqrt(dx**2 + dy**2)
    angles = np.arctan2(dy, dx) * 180 / np.pi
    
    sector_means = []
    for start in range(-180, 165, 15):
        end = start + 15
        mask = (angles >= start) & (angles < end)
        if np.sum(mask) > 3:
            sector_means.append(np.mean(distances[mask]))
    
    if sector_means:
        sector_ratio = min(sector_means) / max(sector_means) if max(sector_means) > 0 else 0
    else:
        sector_ratio = 0
    
    # 判NG阈值（经验值，可调）
    # 圆度<0.70：整体不规整
    # 扇区比<0.70：某方向明显缺损（如缺角、边缘收缩）
    # 面积比<0.25：正极片缺失太多（适应红框偏大情况）
    is_ok = (circularity >= 0.70) and (sector_ratio >= 0.70) and (area_ratio >= 0.25)
    
    return is_ok, circularity, area_ratio, sector_ratio


def detect_alignment(img_path, enable_qr=False):
    """对位检测 - 带异常保护。自动识别物料类型，仅在正极壳时启用二维码。"""
    try:
        img = imread_chinese(img_path)
        if img is None:
            return None, {"error": "无法读取图像"}
        
        # ---- 自动识别物料类型 ----
        mat_key, mat_conf, mat_name = classify_material(img)
        
        # 限制图像大小防止内存问题
        max_size = 1024
        h, w = img.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img = cv2.resize(img, None, fx=scale, fy=scale)
            h, w = img.shape[:2]
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        px_to_mm_x = FOV_W_MM / w
        px_to_mm_y = FOV_H_MM / h
        cx_img, cy_img = w // 2, h // 2
        
        result_img = img.copy()
        
        # 在结果图上标注自动识别结果
        if mat_name:
            conf_text = f"AI:{mat_name}({mat_conf:.0%})"
            cv2.putText(result_img, conf_text, (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 192, 0), 2)
        
        circles = detect_circles_hough(gray, min_r=30, max_r=min(h,w)//2)
        if not circles:
            circles = detect_contour_circles(gray, min_area=500)
        
        if not circles:
            cv2.putText(result_img, "NO CIRCLE", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            info = {"status": "NG", "error": "未检测到圆形物料",
                    "material_auto": mat_name, "material_confidence": round(mat_conf, 2)}
            return result_img, info
        
        if len(circles[0]) == 4:
            ocx, ocy, r, area = circles[0]
        else:
            ocx, ocy, r = circles[0]
            area = int(np.pi * r * r)
        
        # ---- 二维码识别：仅在自动识别为正极壳时启用 ----
        qrcode_data = ""
        if enable_qr and mat_key == "positive_shell":
            # 霍夫圆检测的第一个圆不一定是正极壳，尝试半径最大的3个候选圆
            candidate_circles = sorted(circles, key=lambda c: c[2], reverse=True)[:3]
            colors = [(0, 255, 255), (255, 0, 255), (0, 255, 0)]  # 黄/紫/绿
            for idx, circ in enumerate(candidate_circles):
                if len(circ) == 4:
                    cx_c, cy_c, r_c, _ = circ
                else:
                    cx_c, cy_c, r_c = circ
                qrcode_data = detect_qrcode(img, shell_center=(cx_c, cy_c), shell_radius=r_c,
                                             result_img=result_img,
                                             draw_box=(idx == 0), box_color=colors[idx])
                if qrcode_data:
                    break
        
        dx_mm = round((ocx - cx_img) * px_to_mm_x, 3)
        dy_mm = round((ocy - cy_img) * px_to_mm_y, 3)
        offset_mm = math.sqrt(dx_mm**2 + dy_mm**2)
        
        # ---- 双份检测：只在隔膜时启用，其他物料跳过 ----
        is_double = False
        area_ratio = 0
        double_msg = "正常"
        if mat_key == "film":
            is_double, area_ratio, double_msg = detect_double_film(img, circles)
        
        # ---- 正极片完整性检测：当AI识别为正极片时启用 ----
        plate_integrity_ok = True
        plate_circularity = 1.0
        plate_area_ratio = 1.0
        plate_sector_ratio = 1.0
        if mat_key == "positive_plate":
            # 正极片半径估算：约为检测圆半径的0.65倍（经验值，红框偏大时仍能框住极片）
            plate_radius = int(r * 0.65)
            plate_integrity_ok, plate_circularity, plate_area_ratio, plate_sector_ratio = detect_positive_plate_integrity(
                img, (ocx, ocy), plate_radius
            )
            # 在结果图上绘制正极片轮廓（黄色）和期望圆（紫色）
            if not plate_integrity_ok:
                # 绘制期望圆
                cv2.circle(result_img, (ocx, ocy), plate_radius, (255, 0, 255), 2)
                cv2.putText(result_img, f"PLATE NG circ={plate_circularity:.2f}",
                           (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        if is_double:
            status = "NG"
            reason = double_msg
        elif mat_key == "positive_plate" and not plate_integrity_ok:
            status = "NG"
            # 根据哪个指标异常给出更具体的原因
            if plate_sector_ratio < 0.70:
                reason = f"正极片缺损(扇区比{plate_sector_ratio:.2f})"
            elif plate_circularity < 0.70:
                reason = f"正极片不规整(圆度{plate_circularity:.2f})"
            else:
                reason = f"正极片缺失(面积比{plate_area_ratio:.2f})"
        
        elif offset_mm > ALIGN_THRESH_MM:
            status = "NG"
            reason = f"位置偏移{offset_mm:.2f}mm"
        else:
            status = "OK"
            reason = "位置合格"
        
        color = (0, 255, 0) if status == "OK" else (0, 0, 255)
        cv2.circle(result_img, (ocx, ocy), r, color, 3)
        cv2.circle(result_img, (ocx, ocy), 6, color, -1)
        cv2.line(result_img, (cx_img, cy_img), (ocx, ocy), color, 2)
        cv2.line(result_img, (cx_img-40, cy_img), (cx_img+40, cy_img), (0, 165, 255), 2)
        cv2.line(result_img, (cx_img, cy_img-40), (cx_img, cy_img+40), (0, 165, 255), 2)
        cv2.putText(result_img, f"DX:{dx_mm:+.2f} DY:{dy_mm:+.2f}", (10, h-50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(result_img, f"OFF:{offset_mm:.2f}mm", (10, h-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(result_img, status, (w-120, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
        
        if qrcode_data:
            qr_text = f"QR:{qrcode_data}"
            cv2.putText(result_img, qr_text, (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        if is_double:
            cv2.putText(result_img, "DOUBLE!", (w-180, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        
        info = {
            "status": status,
            "dx_mm": dx_mm,
            "dy_mm": dy_mm,
            "offset_mm": offset_mm,
            "is_double": is_double,
            "reason": reason,
            "material_auto": mat_name,
            "material_confidence": round(mat_conf, 2),
        }
        if mat_key == "positive_plate":
            info["plate_integrity_ok"] = plate_integrity_ok
            info["plate_circularity"] = round(plate_circularity, 3)
            info["plate_area_ratio"] = round(plate_area_ratio, 3)
            info["plate_sector_ratio"] = round(plate_sector_ratio, 3)
        if qrcode_data:
            info["qrcode_data"] = qrcode_data
        return result_img, info
    except Exception as e:
        print(f"对位检测错误: {e}")
        return None, {"error": f"检测异常: {str(e)[:100]}"}

def detect_recheck(img_path):
    """复检检测 - 带异常保护"""
    try:
        img = imread_chinese(img_path)
        if img is None:
            return None, {"error": "无法读取图像"}
        
        # 限制图像大小
        max_size = 1024
        h, w = img.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img = cv2.resize(img, None, fx=scale, fy=scale)
            h, w = img.shape[:2]
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        px_to_mm_x = FOV_W_MM / w
        px_to_mm_y = FOV_H_MM / h
        
        result_img = img.copy()
        film_present, film_conf, film_msg = detect_film_presence(img)
        
        circles = detect_circles_hough(gray, min_r=50, max_r=min(h,w)//2)
        if not circles:
            circles = detect_contour_circles(gray, min_area=1000)
        
        offset_mm = 0
        if circles:
            if len(circles[0]) == 4:
                shell = circles[0]
                cv2.circle(result_img, (shell[0], shell[1]), shell[2], (255, 150, 0), 3)
                if len(circles) >= 2:
                    inner = circles[1]
                    cv2.circle(result_img, (inner[0], inner[1]), inner[2], (0, 200, 255), 3)
                    dx_mm = round((inner[0] - shell[0]) * px_to_mm_x, 3)
                    dy_mm = round((inner[1] - shell[1]) * px_to_mm_y, 3)
                    offset_mm = math.sqrt(dx_mm**2 + dy_mm**2)
            else:
                shell = circles[0]
                cv2.circle(result_img, (shell[0], shell[1]), shell[2], (255, 150, 0), 3)
                if len(circles) >= 2:
                    inner = circles[1]
                    cv2.circle(result_img, (inner[0], inner[1]), inner[2], (0, 200, 255), 3)
                    dx_mm = round((inner[0] - shell[0]) * px_to_mm_x, 3)
                    dy_mm = round((inner[1] - shell[1]) * px_to_mm_y, 3)
                    offset_mm = math.sqrt(dx_mm**2 + dy_mm**2)
        
        defects = []
        if not film_present:
            defects.append("隔膜丢失")
        if offset_mm > RECHECK_THRESH_MM:
            defects.append(f"位置偏移{offset_mm:.2f}mm")
        
        status = "NG" if defects else "OK"
        color = (0, 255, 0) if status == "OK" else (0, 0, 255)
        cv2.putText(result_img, status, (w-120, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
        cv2.putText(result_img, film_msg, (10, h-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return result_img, {
            "status": status,
            "film_present": film_present,
            "film_confidence": film_conf,
            "offset_mm": offset_mm,
            "defects": defects
        }
    except Exception as e:
        print(f"复检检测错误: {e}")
        return None, {"error": f"检测异常: {str(e)[:100]}"}



# ============================================================
# 新版 UI - 模仿 Web UI 风格 (v4.4)
# ============================================================

import logging
import csv
import json

# 日志与历史配置
LOG_FILE = "battery_inspection.log"
HISTORY_FILE = "inspection_history.csv"

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    encoding="utf-8"
)
logger = logging.getLogger(__name__)


class SystemStatusPanel(tk.Frame):
    """左侧系统状态面板"""
    DEVICES = [
        ("model", "模型加载"),
        ("camera1", "相机一(辅材)"),
        ("camera2", "相机二(壳体)"),
        ("recheck_camera", "复检相机"),
        ("light", "光源控制器"),
    ]

    def __init__(self, parent):
        super().__init__(parent, bg=CARD)
        self.stats = {"total": 0, "ok": 0, "ng": 0}
        self.device_states = {k: False for k, _ in self.DEVICES}
        self._build_ui()

    def _build_ui(self):
        title = tk.Frame(self, bg=CARD)
        title.pack(fill="x", padx=12, pady=(12, 8))
        tk.Label(title, text="系统状态", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 11, "bold")).pack(anchor="w")

        # 设备连接
        dev_frame = tk.LabelFrame(self, text=" 设备连接 ", bg=CARD, fg=MUTED,
                                  font=("Microsoft YaHei", 9),
                                  bd=1, relief="solid")
        dev_frame.pack(fill="x", padx=10, pady=4)
        self.device_labels = {}
        for key, name in self.DEVICES:
            row = tk.Frame(dev_frame, bg=CARD)
            row.pack(fill="x", padx=8, pady=2)
            tk.Label(row, text=name, bg=CARD, fg=TEXT,
                    font=("Microsoft YaHei", 10)).pack(side="left")
            lbl = tk.Label(row, text="离线", bg="#7f1d1d" if key != "model" else "#334155",
                          fg="white", font=("Microsoft YaHei", 9),
                          padx=6, pady=1)
            lbl.pack(side="right")
            lbl.bind("<Button-1>", lambda e, k=key: self.toggle_device(k))
            self.device_labels[key] = lbl

        # 检测统计
        stat_frame = tk.LabelFrame(self, text=" 检测统计 ", bg=CARD, fg=MUTED,
                                   font=("Microsoft YaHei", 9),
                                   bd=1, relief="solid")
        stat_frame.pack(fill="x", padx=10, pady=4)

        total_row = tk.Frame(stat_frame, bg=CARD)
        total_row.pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(total_row, text="总检测数", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 10)).pack(side="left")
        self.lbl_total = tk.Label(total_row, text="0", bg=CARD, fg=TEXT,
                                  font=("Consolas", 10, "bold"))
        self.lbl_total.pack(side="right")

        nums = tk.Frame(stat_frame, bg=CARD)
        nums.pack(fill="x", padx=8, pady=4)

        ok_frame = tk.Frame(nums, bg="#1a2e1a", bd=1, relief="solid",
                            highlightbackground=GREEN, highlightthickness=1)
        ok_frame.pack(side="left", expand=True, fill="both", padx=(0, 4))
        tk.Label(ok_frame, text="合格 (OK)", bg="#1a2e1a", fg=GREEN,
                font=("Microsoft YaHei", 9)).pack(pady=(4, 0))
        self.lbl_ok = tk.Label(ok_frame, text="0", bg="#1a2e1a", fg=GREEN,
                              font=("Consolas", 18, "bold"))
        self.lbl_ok.pack(pady=(0, 4))

        ng_frame = tk.Frame(nums, bg="#2e1a1a", bd=1, relief="solid",
                            highlightbackground=RED, highlightthickness=1)
        ng_frame.pack(side="left", expand=True, fill="both", padx=(4, 0))
        tk.Label(ng_frame, text="不合格 (NG)", bg="#2e1a1a", fg=RED,
                font=("Microsoft YaHei", 9)).pack(pady=(4, 0))
        self.lbl_ng = tk.Label(ng_frame, text="0", bg="#2e1a1a", fg=RED,
                              font=("Consolas", 18, "bold"))
        self.lbl_ng.pack(pady=(0, 4))

        prog_row = tk.Frame(stat_frame, bg=CARD)
        prog_row.pack(fill="x", padx=8, pady=(2, 6))
        tk.Label(prog_row, text="合格率", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 10)).pack(side="left")
        self.lbl_ok_rate = tk.Label(prog_row, text="0.0%", bg=CARD, fg=TEXT,
                                    font=("Consolas", 10))
        self.lbl_ok_rate.pack(side="right")

        self.canvas_prog = tk.Canvas(stat_frame, bg=BORDER, height=6,
                                     highlightthickness=0)
        self.canvas_prog.pack(fill="x", padx=8, pady=(0, 6))
        self.prog_rect = self.canvas_prog.create_rectangle(0, 0, 0, 6, fill=GREEN, outline="")

        # ---- SmartAfter 设备健康评分 ----
        health_frame = tk.LabelFrame(self, text=" 设备健康评分 ", bg=CARD, fg=MUTED,
                                     font=("Microsoft YaHei", 9),
                                     bd=1, relief="solid")
        health_frame.pack(fill="x", padx=10, pady=4)
        health_row = tk.Frame(health_frame, bg=CARD)
        health_row.pack(fill="x", padx=8, pady=6)
        self.lbl_health_score = tk.Label(health_row, text="--", bg=CARD, fg=TEXT,
                                         font=("Consolas", 28, "bold"))
        self.lbl_health_score.pack(side="left")
        self.lbl_health_status = tk.Label(health_row, text="等待数据", bg=CARD, fg=MUTED,
                                          font=("Microsoft YaHei", 10))
        self.lbl_health_status.pack(side="left", padx=(8, 0))
        # 状态颜色条
        self.canvas_health = tk.Canvas(health_frame, bg=BORDER, height=8,
                                       highlightthickness=0)
        self.canvas_health.pack(fill="x", padx=8, pady=(0, 6))
        self.health_rect = self.canvas_health.create_rectangle(0, 0, 0, 8, fill="#67c23a", outline="")

        # 系统配置
        cfg_frame = tk.LabelFrame(self, text=" 系统配置 ", bg=CARD, fg=MUTED,
                                  font=("Microsoft YaHei", 9),
                                  bd=1, relief="solid")
        cfg_frame.pack(fill="x", padx=10, pady=4)
        configs = [
            ("视野尺寸", "40mm x 30mm"),
            ("偏移阈值", f"±{ALIGN_THRESH_MM}mm"),
            ("标定状态", "未完成"),
        ]
        self.cfg_calib_lbl = None
        for name, val in configs:
            row = tk.Frame(cfg_frame, bg=CARD)
            row.pack(fill="x", padx=8, pady=2)
            tk.Label(row, text=name, bg=CARD, fg=MUTED,
                    font=("Microsoft YaHei", 10)).pack(side="left")
            lbl = tk.Label(row, text=val, bg=CARD, fg=TEXT,
                          font=("Consolas", 10))
            lbl.pack(side="right")
            if name == "标定状态":
                self.cfg_calib_lbl = lbl

        # 运行状态
        self.status_frame = tk.Frame(self, bg=CARD, bd=1, relief="solid",
                                     highlightbackground=BORDER, highlightthickness=1)
        self.status_frame.pack(fill="x", padx=10, pady=8)
        self.status_dot = tk.Label(self.status_frame, text="●", fg=MUTED,
                                   bg=CARD, font=("Arial", 12))
        self.status_dot.pack(side="left", padx=(10, 4))
        self.status_text = tk.Label(self.status_frame, text="系统待机",
                                    bg=CARD, fg=MUTED,
                                    font=("Microsoft YaHei", 12, "bold"))
        self.status_text.pack(side="left", pady=6)

        # --- BatteryAgent 班末报告 ---
        report_frame = tk.LabelFrame(self, text=" 班末报告 ", bg=CARD, fg=MUTED,
                                     font=("Microsoft YaHei", 9),
                                     bd=1, relief="solid")
        report_frame.pack(fill="x", padx=10, pady=4)
        self.btn_report = tk.Button(report_frame, text="生成班末报告", bg=BLUE, fg="white",
                                    font=("Microsoft YaHei", 10), relief="flat",
                                    command=self._on_generate_report)
        self.btn_report.pack(fill="x", padx=10, pady=(8, 4))
        self.lbl_report = tk.Label(report_frame, text="点击按钮生成班末总结", bg=CARD, fg=MUTED,
                                   font=("Microsoft YaHei", 9), wraplength=420, justify="left")
        self.lbl_report.pack(anchor="w", padx=10, pady=(0, 8))

        # --- BatteryAgent 操作问答 ---
        qa_frame = tk.LabelFrame(self, text=" 操作问答 ", bg=CARD, fg=MUTED,
                                 font=("Microsoft YaHei", 9),
                                 bd=1, relief="solid")
        qa_frame.pack(fill="x", padx=10, pady=4)
        self.qa_entry = tk.Entry(qa_frame, bg="#0a0f1c", fg=TEXT,
                                 font=("Microsoft YaHei", 9),
                                 highlightthickness=1, highlightbackground=BORDER)
        self.qa_entry.pack(fill="x", padx=10, pady=(8, 4))
        self.qa_entry.bind("<Return>", self._on_ask_question)
        tk.Button(qa_frame, text="提问", bg=BORDER, fg=TEXT,
                  font=("Microsoft YaHei", 9), relief="flat",
                  command=self._on_ask_question).pack(fill="x", padx=10, pady=(0, 4))
        self.lbl_qa = tk.Label(qa_frame, text="输入问题后按回车", bg=CARD, fg=MUTED,
                               font=("Microsoft YaHei", 9), wraplength=420, justify="left")
        self.lbl_qa.pack(anchor="w", padx=10, pady=(0, 8))

    def _on_generate_report(self):
        """生成班末报告"""
        app = self.winfo_toplevel()
        if not getattr(app, "agent", None):
            self.lbl_report.config(text="[Agent未加载]", fg=RED)
            return
        if not app.agent.llm_ready:
            self.lbl_report.config(text="[LLM未就绪，无法生成报告]", fg=RED)
            return
        total = self.stats.get("total", 0)
        ok = self.stats.get("ok", 0)
        ng = self.stats.get("ng", 0)
        if total == 0:
            self.lbl_report.config(text="暂无检测数据", fg=MUTED)
            return
        facts = {
            "total": total, "ok": ok, "ng": ng,
            "ng_breakdown": f"NG共{ng}件",
            "top_problem": "详见日志",
        }
        try:
            report = app.agent.generate_report(facts)
            self.lbl_report.config(text=report, fg=TEXT)
        except Exception as e:
            self.lbl_report.config(text=f"[生成失败: {e}]", fg=RED)

    def _on_ask_question(self, event=None):
        """操作员问答"""
        app = self.winfo_toplevel()
        q = self.qa_entry.get().strip()
        if not q:
            return
        if not getattr(app, "agent", None):
            self.lbl_qa.config(text="[Agent未加载]", fg=RED)
            return
        try:
            ans = app.agent.answer_question(q)
            self.lbl_qa.config(text=ans, fg=ACCENT)
        except Exception as e:
            self.lbl_qa.config(text=f"[回答失败: {e}]", fg=RED)

    def toggle_device(self, key):
        self.device_states[key] = not self.device_states[key]
        self._update_device_label(key)

    def set_device_state(self, key, state):
        self.device_states[key] = state
        self._update_device_label(key)

    def _update_device_label(self, key):
        state = self.device_states[key]
        lbl = self.device_labels[key]
        if state:
            lbl.config(text="在线", bg=GREEN, fg="white")
        else:
            lbl.config(text="离线", bg="#7f1d1d" if key != "model" else "#334155", fg="white")

    def update_stats(self, total, ok, ng):
        self.stats["total"] = total
        self.stats["ok"] = ok
        self.stats["ng"] = ng
        self.lbl_total.config(text=str(total))
        self.lbl_ok.config(text=str(ok))
        self.lbl_ng.config(text=str(ng))
        rate = (ok / total * 100) if total > 0 else 0.0
        self.lbl_ok_rate.config(text=f"{rate:.1f}%")
        w = self.canvas_prog.winfo_width()
        if w > 0:
            fill_w = int(w * rate / 100)
            self.canvas_prog.coords(self.prog_rect, 0, 0, fill_w, 6)

        # ---- SmartAfter 健康评分 ----
        if SMARTAFTER_AVAILABLE and total > 0:
            health_score = min(100, max(0, int(80 + (ok / total) * 20 - ng * 2)))
            self.lbl_health_score.config(text=str(health_score))
            hw = self.canvas_health.winfo_width()
            if hw > 0:
                fill_hw = int(hw * health_score / 100)
                self.canvas_health.coords(self.health_rect, 0, 0, fill_hw, 8)
            # 状态文字 + 颜色
            if health_score >= 90:
                status, color = "优秀", "#67c23a"
            elif health_score >= 75:
                status, color = "良好", "#409eff"
            elif health_score >= 60:
                status, color = "一般", "#e6a23c"
            else:
                status, color = "警告", "#f56c6c"
            self.lbl_health_status.config(text=f"{status}  (OK率 {rate:.1f}%)", fg=color)
            self.canvas_health.itemconfig(self.health_rect, fill=color)
            # 异步推送SmartAfter
            update_device_health(total=total, ok=ok, ng=ng)

    def set_running(self, running):
        if running:
            self.status_dot.config(fg=GREEN)
            self.status_text.config(text="系统运行中", fg=GREEN)
            self.status_frame.config(highlightbackground=GREEN)
        else:
            self.status_dot.config(fg=MUTED)
            self.status_text.config(text="系统待机", fg=MUTED)
            self.status_frame.config(highlightbackground=BORDER)

    def set_calibration_status(self, completed):
        if self.cfg_calib_lbl:
            if completed:
                self.cfg_calib_lbl.config(text="已完成", fg=GREEN)
            else:
                self.cfg_calib_lbl.config(text="未完成", fg=TEXT)


class PLCControlPanel(tk.Frame):
    """左侧PLC控制面板"""
    def __init__(self, parent):
        super().__init__(parent, bg=CARD)
        self.connected = False
        self._build_ui()

    def _build_ui(self):
        title = tk.Frame(self, bg=CARD)
        title.pack(fill="x", padx=12, pady=(12, 8))
        tk.Label(title, text="PLC通信控制", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 11, "bold")).pack(anchor="w")

        st_row = tk.Frame(self, bg=CARD)
        st_row.pack(fill="x", padx=12, pady=2)
        tk.Label(st_row, text="连接状态", bg=CARD, fg=MUTED,
                font=("Microsoft YaHei", 10)).pack(side="left")
        self.lbl_status = tk.Label(st_row, text="未连接", bg="#7f1d1d",
                                   fg="white", font=("Microsoft YaHei", 8),
                                   padx=6, pady=1)
        self.lbl_status.pack(side="right")

        sep = tk.Frame(self, bg=BORDER, height=1)
        sep.pack(fill="x", padx=10, pady=6)

        cfg = tk.Frame(self, bg=CARD)
        cfg.pack(fill="x", padx=12, pady=2)

        tk.Label(cfg, text="PLC IP地址", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 10)).pack(anchor="w")
        self.entry_host = tk.Entry(cfg, bg="#0a0f1c", fg=TEXT,
                                   insertbackground=TEXT,
                                   font=("Consolas", 9),
                                   highlightbackground=BORDER,
                                   highlightthickness=1, bd=0)
        self.entry_host.pack(fill="x", pady=(2, 6))
        self.entry_host.insert(0, "192.168.1.10")

        tk.Label(cfg, text="端口号", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 10)).pack(anchor="w")
        self.entry_port = tk.Entry(cfg, bg="#0a0f1c", fg=TEXT,
                                   insertbackground=TEXT,
                                   font=("Consolas", 9),
                                   highlightbackground=BORDER,
                                   highlightthickness=1, bd=0)
        self.entry_port.pack(fill="x", pady=(2, 6))
        self.entry_port.insert(0, "502")

        mock_row = tk.Frame(cfg, bg=CARD)
        mock_row.pack(fill="x", pady=2)
        tk.Label(mock_row, text="使用模拟PLC", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 10)).pack(side="left")
        self.mock_var = tk.BooleanVar(value=True)
        tk.Checkbutton(mock_row, variable=self.mock_var, bg=CARD,
                       selectcolor=CARD, activebackground=CARD).pack(side="right")

        sep2 = tk.Frame(self, bg=BORDER, height=1)
        sep2.pack(fill="x", padx=10, pady=6)

        btn_frame = tk.Frame(self, bg=CARD)
        btn_frame.pack(fill="x", padx=12, pady=(2, 8))
        self.btn_connect = tk.Button(btn_frame, text="连接PLC", bg=BLUE, fg="white",
                                     font=("Microsoft YaHei", 9, "bold"),
                                     relief="flat", command=self.toggle_connect)
        self.btn_connect.pack(fill="x", pady=2)

        self.test_frame = tk.Frame(btn_frame, bg=CARD)
        self.btn_test_assembly = tk.Button(self.test_frame, text="测试对位数据",
                                           bg=BORDER, fg=TEXT,
                                           font=("Microsoft YaHei", 9),
                                           relief="flat")
        self.btn_test_assembly.pack(side="left", expand=True, fill="x", padx=(0, 2))
        self.btn_test_recheck = tk.Button(self.test_frame, text="测试复检数据",
                                          bg=BORDER, fg=TEXT,
                                          font=("Microsoft YaHei", 9),
                                          relief="flat")
        self.btn_test_recheck.pack(side="left", expand=True, fill="x", padx=(2, 0))

    def toggle_connect(self):
        self.connected = not self.connected
        if self.connected:
            self.lbl_status.config(text="已连接", bg=GREEN)
            self.btn_connect.config(text="断开连接", bg=RED)
            self.entry_host.config(state="disabled")
            self.entry_port.config(state="disabled")
            self.test_frame.pack(fill="x", pady=(4, 0))
            logger.info("PLC 已连接")
        else:
            self.lbl_status.config(text="未连接", bg="#7f1d1d")
            self.btn_connect.config(text="连接PLC", bg=BLUE)
            self.entry_host.config(state="normal")
            self.entry_port.config(state="normal")
            self.test_frame.pack_forget()
            logger.info("PLC 已断开")



class DetectionPanel(tk.Frame):
    MATERIAL_TYPES = [
        ("positive_shell", "正极壳"),
        ("positive_shim", "正极壳垫片"),
        ("positive_plate", "正极片"),
        ("film", "隔膜"),
        ("negative_plate", "锂片"),
        ("shim", "垫片"),
        ("shrapnel", "弹片"),
        ("negative_shell", "负极壳"),
    ]

    def __init__(self, parent, title, detect_func, **kw):
        super().__init__(parent, bg=BG, **kw)
        self.title = title
        self.detect_func = detect_func
        self.img_list = []
        self.img_idx = 0
        self.stats = {"total": 0, "ok": 0, "ng": 0}
        self.is_detecting = False
        self.on_stats_update = None
        self._build_ui()
        self.load_images()

    def _build_ui(self):
        tk.Label(self, text=self.title, bg=BG, fg=ACCENT,
                font=("Microsoft YaHei", 11, "bold")).pack(anchor="w", padx=10, pady=(10, 5))

        content = tk.Frame(self, bg=BG)
        content.pack(fill="both", expand=True, padx=10, pady=5)

        # 左侧图像区
        left = tk.Frame(content, bg=BG, width=950)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        # 原始图像卡片
        orig_card = tk.Frame(left, bg=CARD, bd=1, relief="solid",
                             highlightbackground=BORDER, highlightthickness=1)
        orig_card.pack(fill="x", pady=3)
        tk.Label(orig_card, text="原始图像", bg=CARD, fg=MUTED,
                font=("Microsoft YaHei", 9)).pack(anchor="w", padx=10, pady=(8, 4))
        self.canvas_orig = tk.Canvas(orig_card, bg="#0a0f1c", height=450, width=900,
                                    highlightthickness=0)
        self.canvas_orig.pack(padx=10, pady=(0, 10))
        self.canvas_orig.create_text(450, 225, text="选择图像", fill=MUTED,
                                     font=("Microsoft YaHei", 9))

        # 结果图像卡片
        res_card = tk.Frame(left, bg=CARD, bd=1, relief="solid",
                            highlightbackground=BORDER, highlightthickness=1)
        res_card.pack(fill="x", pady=3)
        tk.Label(res_card, text="检测结果", bg=CARD, fg=MUTED,
                font=("Microsoft YaHei", 9)).pack(anchor="w", padx=10, pady=(8, 4))
        self.canvas_res = tk.Canvas(res_card, bg="#0a0f1c", height=450, width=900,
                                   highlightthickness=0)
        self.canvas_res.pack(padx=10, pady=(0, 10))
        self.canvas_res.create_text(450, 225, text="检测结果", fill=MUTED,
                                    font=("Microsoft YaHei", 9))

        # 右侧控制面板
        right = tk.Frame(content, bg=BG, width=470)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)

        # 物料类型卡片
        type_card = tk.Frame(right, bg=CARD, bd=1, relief="solid",
                             highlightbackground=BORDER, highlightthickness=1)
        type_card.pack(fill="x", pady=3)
        tk.Label(type_card, text="物料类型", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", padx=10, pady=(10, 5))
        self.material_var = tk.StringVar(value=self.MATERIAL_TYPES[0][0])
        self.material_combo = ttk.Combobox(type_card, textvariable=self.material_var, state="readonly")
        self.material_combo["values"] = [v[1] for v in self.MATERIAL_TYPES]
        self.material_combo.current(0)
        self.material_combo.pack(fill="x", padx=10, pady=(0, 5))

        # 文件信息卡片
        file_card = tk.Frame(right, bg=CARD, bd=1, relief="solid",
                             highlightbackground=BORDER, highlightthickness=1)
        file_card.pack(fill="x", pady=3)
        tk.Label(file_card, text="当前图像", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", padx=10, pady=(10, 5))
        self.lbl_filename = tk.Label(file_card, text="(无)", bg=CARD, fg=MUTED,
                                    font=("Microsoft YaHei", 9), wraplength=420)
        self.lbl_filename.pack(anchor="w", padx=10)
        self.lbl_file_idx = tk.Label(file_card, text="0 / 0", bg=CARD, fg=MUTED,
                                    font=("Consolas", 10))
        self.lbl_file_idx.pack(anchor="w", padx=10, pady=(0, 10))

        # 操作按钮卡片
        btn_card = tk.Frame(right, bg=CARD, bd=1, relief="solid",
                            highlightbackground=BORDER, highlightthickness=1)
        btn_card.pack(fill="x", pady=3)
        tk.Label(btn_card, text="检测操作", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", padx=10, pady=(10, 5))

        self.btn_detect = tk.Button(btn_card, text="开始检测", bg=BLUE, fg="white",
                                   font=("Microsoft YaHei", 12, "bold"),
                                   relief="flat", command=self.do_detect)
        self.btn_detect.pack(fill="x", padx=10, pady=(0, 5))

        nav = tk.Frame(btn_card, bg=CARD)
        nav.pack(fill="x", padx=10, pady=2)
        tk.Button(nav, text="◀ 上一张", bg=BORDER, fg=TEXT,
                 font=("Microsoft YaHei", 9), relief="flat",
                 command=self.prev_image).pack(side="left", expand=True, fill="x", padx=(0, 3))
        tk.Button(nav, text="下一张 ▶", bg=BORDER, fg=TEXT,
                 font=("Microsoft YaHei", 9), relief="flat",
                 command=self.next_image).pack(side="left", expand=True, fill="x", padx=(3, 0))

        tk.Button(btn_card, text="打开文件夹", bg=BORDER, fg=TEXT,
                 font=("Microsoft YaHei", 9), relief="flat",
                 command=self.open_folder).pack(fill="x", padx=10, pady=4)

        # 结果卡片
        result_card = tk.Frame(right, bg=CARD, bd=1, relief="solid",
                               highlightbackground=BORDER, highlightthickness=1)
        result_card.pack(fill="x", pady=3)
        tk.Label(result_card, text="检测结果", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", padx=10, pady=(10, 5))

        self.lbl_status = tk.Label(result_card, text="等待检测", bg=CARD, fg=MUTED,
                                  font=("Microsoft YaHei", 11, "bold"))
        self.lbl_status.pack(pady=5)

        self.result_text = tk.Text(result_card, height=8, bg="#0a0f1c", fg=TEXT,
                                  font=("Consolas", 9), relief="flat", state="disabled",
                                  highlightthickness=1, highlightbackground=BORDER)
        self.result_text.pack(fill="x", padx=10, pady=(0, 5))

        # Agent 智能解释
        self.agent_text = tk.Text(result_card, height=3, bg="#0a0f1c", fg=ACCENT,
                                  font=("Microsoft YaHei", 9), relief="flat", state="disabled",
                                  highlightthickness=1, highlightbackground=BORDER)
        self.agent_text.pack(fill="x", padx=10, pady=(0, 10))

    def load_images(self, folder=None):
        if folder is None:
            folder = IMAGE_BASE
        self.img_list = []
        if os.path.exists(folder):
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                self.img_list.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
        self.img_list = sorted(set(self.img_list))
        self.img_idx = 0
        self.update_file_label()
        if self.img_list:
            self.after(100, self.show_original)

    def update_file_label(self):
        if self.img_list:
            self.lbl_filename.config(text=os.path.basename(self.img_list[self.img_idx]))
            self.lbl_file_idx.config(text=f"{self.img_idx + 1} / {len(self.img_list)}")
        else:
            self.lbl_filename.config(text="(无可用图像)")
            self.lbl_file_idx.config(text="0 / 0")

    def show_original(self):
        if not self.img_list:
            return
        img = imread_chinese(self.img_list[self.img_idx])
        if img is not None:
            display_bgr(self.canvas_orig, img, zoom_title="原始图像")

    def next_image(self):
        if self.img_list:
            self.img_idx = (self.img_idx + 1) % len(self.img_list)
            self.update_file_label()
            self.show_original()

    def prev_image(self):
        if self.img_list:
            self.img_idx = (self.img_idx - 1) % len(self.img_list)
            self.update_file_label()
            self.show_original()

    def open_folder(self):
        folder = filedialog.askdirectory(title="选择图像文件夹")
        if folder:
            self.load_images(folder)

    def do_detect(self):
        if not self.img_list or self.is_detecting:
            return
        self.is_detecting = True
        self.btn_detect.config(state="disabled", text="检测中...")
        self.show_original()
        path = self.img_list[self.img_idx]

        def detect_thread():
            try:
                t0 = time.time()
                result_img, info = self.detect_func(path)
                elapsed = int((time.time() - t0) * 1000)
                self.after(0, lambda: self.on_detect_complete(result_img, info, elapsed))
            except Exception as e:
                self.after(0, lambda: self.on_detect_error(str(e)))

        threading.Thread(target=detect_thread, daemon=True).start()

    def on_detect_complete(self, result_img, info, elapsed):
        self.is_detecting = False
        self.btn_detect.config(state="normal", text="开始检测")

        if result_img is not None:
            display_bgr(self.canvas_res, result_img, zoom_title="检测结果")

        status = info.get("status", "未知")
        if status == "OK":
            self.lbl_status.config(text="OK", fg=GREEN)
            self.stats["ok"] += 1
        else:
            self.lbl_status.config(text="NG", fg=RED)
            self.stats["ng"] += 1
        self.stats["total"] += 1

        if self.on_stats_update:
            self.on_stats_update(self.stats["total"], self.stats["ok"], self.stats["ng"])

        logger.info(f"检测 {os.path.basename(self.img_list[self.img_idx])} 状态={status} 缺陷={info.get('defects', info.get('reason', ''))}")
        self._write_history(self.img_list[self.img_idx], status, info, elapsed)

        # ---- SmartAfter NG告警推送 ----
        if SMARTAFTER_AVAILABLE and status == "NG":
            defect = info.get("defects", info.get("reason", "未知缺陷"))
            detect_type = self.material_var.get() if hasattr(self, "material_var") else "视觉检测"
            push_ng_alarm(detect_type=detect_type, reason=defect)

        # 自动更新物料类型下拉框（AI 识别结果）
        if "material_auto" in info and info["material_auto"]:
            auto_name = info["material_auto"]
            current = self.material_var.get()
            # 只有当识别结果与当前选择不同时才更新，避免闪烁
            if current != auto_name:
                # 检查是否在有效选项中
                valid_names = [v[1] for v in self.MATERIAL_TYPES]
                if auto_name in valid_names:
                    self.material_var.set(auto_name)
                    # 同步刷新图片过滤（让后续翻页按新类型过滤）
                    self.filter_images()

        self.result_text.config(state="normal")
        self.result_text.delete("1.0", "end")
        lines = [f"状态: {status}"]
        if "error" in info:
            lines.append(f"错误: {info['error']}")
        else:
            if "material_auto" in info and info["material_auto"]:
                conf = info.get("material_confidence", 0)
                lines.append(f"AI识别: {info['material_auto']} (置信度{conf:.0%})")
            if "dx_mm" in info:
                lines.append(f"X偏移: {info['dx_mm']:+.3f} mm")
            if "dy_mm" in info:
                lines.append(f"Y偏移: {info['dy_mm']:+.3f} mm")
            if "offset_mm" in info:
                lines.append(f"综合偏移: {info['offset_mm']:.3f} mm")
            if "is_double" in info:
                lines.append(f"双份: {'是' if info['is_double'] else '否'}")
            if "film_present" in info:
                lines.append(f"隔膜: {'存在' if info['film_present'] else '丢失'}")
            if "has_film" in info:
                lines.append(f"隔膜: {'存在' if info['has_film'] else '丢失'}")
            if "defects" in info and info["defects"]:
                lines.append(f"缺陷: {', '.join(info['defects'])}")
            if "qrcode_data" in info:
                if info["qrcode_data"]:
                    lines.append(f"二维码: {info['qrcode_data']}")
                else:
                    lines.append("二维码: 未识别")
        lines.append(f"耗时: {elapsed} ms")
        self.result_text.insert("end", "\n".join(lines))
        self.result_text.config(state="disabled")

        # --- BatteryAgent NG解释 ---
        if status == "NG":
            app = self.winfo_toplevel()
            if getattr(app, "agent", None):
                material = self.material_var.get()
                defects = info.get("defects", [])
                raw_defect = defects[0] if defects else info.get("reason", "未知缺陷")
                
                # 缺陷名归一化：把检测系统的描述映射为标准缺陷名
                def _normalize_defect(raw):
                    r = str(raw)
                    if "偏移" in r:
                        return "对位偏移"
                    if "模糊" in r:
                        return "二维码模糊"
                    if "凹陷" in r:
                        return "壳体凹陷"
                    if "双份" in r or "double" in r.lower():
                        return "双份隔膜"
                    if "正极片不规整" in r:
                        return "正极片不规整"
                    if "正极片缺损" in r:
                        return "正极片缺损"
                    if "正极片缺失" in r:
                        return "正极片缺失"
                    if "丢失" in r or "缺失" in r:
                        return "缺失"
                    return r
                
                defect = _normalize_defect(raw_defect)
                
                # 统计最近一周该缺陷出现次数
                try:
                    from battery_agent import _count_recent_defects
                    history_count = _count_recent_defects(defect, days=7)
                except Exception:
                    history_count = 0
                facts = {
                    "material": material,
                    "defect": defect,
                    "history_count": history_count,
                }
                try:
                    explanation = app.agent.explain_ng(facts)
                    self._set_agent_text(f"Agent: {explanation}")
                except Exception as e:
                    self._set_agent_text(f"Agent: [解释失败 {e}]")
            else:
                self._set_agent_text("Agent: 未加载")
        else:
            self._set_agent_text("Agent: OK")

    def _set_agent_text(self, text):
        self.agent_text.config(state="normal")
        self.agent_text.delete("1.0", "end")
        self.agent_text.insert("end", text)
        self.agent_text.config(state="disabled")

    def _write_history(self, path, status, info, elapsed):
        try:
            file_exists = os.path.exists(HISTORY_FILE)
            with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["时间", "文件名", "状态", "缺陷", "耗时(ms)"])
                defects = info.get("defects", [])
                if not isinstance(defects, list):
                    defects = [str(defects)]
                writer.writerow([
                    datetime.now().isoformat(),
                    os.path.basename(path),
                    status,
                    "; ".join(defects) if defects else "",
                    elapsed
                ])
        except Exception as e:
            print(f"写入历史记录失败: {e}")

    def on_detect_error(self, error_msg):
        self.is_detecting = False
        self.btn_detect.config(state="normal", text="开始检测")
        messagebox.showerror("检测错误", error_msg)


class AssemblyPanel(DetectionPanel):
    # 物料类型 → 文件名关键词映射（用于图片过滤）
    MATERIAL_KEYWORDS = {
        "正极壳": ["PositiveElectrodeShell", "正极壳"],
        "正极壳垫片": ["PositiveShim", "正极壳垫片"],
        "负极壳": ["NegativeElectrodeShell", "负极壳"],
        "正极片": ["PositivePlate", "正极片"],
        "锂片": ["NegativePlate", "锂片"],
        "隔膜": ["Film", "隔膜"],
        "垫片": ["Shim", "垫片"],
        "弹片": ["Shrapnel", "弹片"],
    }

    def __init__(self, parent, **kw):
        super().__init__(parent, "对位检测", detect_alignment, **kw)
        # 包装检测函数：二维码启用由 detect_alignment 根据 AI 识别结果决定
        self._base_detect = self.detect_func
        self.detect_func = self._wrapped_detect
        # 绑定下拉框变化事件 → 自动过滤图片
        if self.material_combo:
            self.material_combo.bind("<<ComboboxSelected>>", self.on_material_changed)
        # 添加 AI 修正按钮（放在物料类型卡片中下拉框下方）
        self._add_correction_button()
        # 记录最后一次 AI 识别结果（用于修正）
        self._last_ai_material = None

    def _find_combobox(self):
        def walk(w):
            for child in w.winfo_children():
                if isinstance(child, ttk.Combobox):
                    return child
                result = walk(child)
                if result:
                    return result
            return None
        return walk(self)

    def _add_correction_button(self):
        """在物料类型卡片中添加 AI 修正按钮"""
        if self.material_combo is None:
            return
        type_card = self.material_combo.master
        self.btn_correct = tk.Button(
            type_card, text="⚠ AI 识别错误？点击修正", bg="#c2410c", fg="white",
            font=("Microsoft YaHei", 9), relief="flat", cursor="hand2",
            command=self.on_correction_click
        )
        self.btn_correct.pack(fill="x", padx=10, pady=(0, 10))
        self.btn_correct.config(state="disabled")  # 检测前禁用

    def on_correction_click(self):
        """弹出对话框让用户修正 AI 识别结果"""
        from tkinter import simpledialog
        current = self.material_var.get()
        options = [v[1] for v in self.MATERIAL_TYPES]
        # 创建自定义选择对话框
        dlg = tk.Toplevel(self)
        dlg.title("修正 AI 识别结果")
        dlg.geometry("300x380")
        dlg.configure(bg=BG)
        dlg.transient(self)
        dlg.grab_set()

        tk.Label(dlg, text="AI 识别为：", bg=BG, fg=MUTED,
                font=("Microsoft YaHei", 10)).pack(anchor="w", padx=15, pady=(15, 2))
        tk.Label(dlg, text=current, bg=BG, fg=RED,
                font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", padx=15)

        tk.Label(dlg, text="请选择正确类型：", bg=BG, fg=TEXT,
                font=("Microsoft YaHei", 10)).pack(anchor="w", padx=15, pady=(15, 5))

        selected = tk.StringVar(value=current)
        for name in options:
            tk.Radiobutton(dlg, text=name, variable=selected, value=name,
                          bg=BG, fg=TEXT, selectcolor=CARD,
                          font=("Microsoft YaHei", 10),
                          activebackground=BG, activeforeground=TEXT).pack(anchor="w", padx=15)

        def do_correct():
            correct_name = selected.get()
            if correct_name and correct_name != current:
                self.material_var.set(correct_name)
                self.filter_images()
                self._save_correction(current, correct_name)
            dlg.destroy()

        btn_frame = tk.Frame(dlg, bg=BG)
        btn_frame.pack(fill="x", padx=15, pady=15)
        tk.Button(btn_frame, text="确认修正", bg=GREEN, fg="white",
                 font=("Microsoft YaHei", 9, "bold"), relief="flat",
                 command=do_correct).pack(side="left", expand=True, fill="x", padx=(0, 5))
        tk.Button(btn_frame, text="取消", bg=BORDER, fg=TEXT,
                 font=("Microsoft YaHei", 10), relief="flat",
                 command=dlg.destroy).pack(side="left", expand=True, fill="x")

        self.wait_window(dlg)

    def _save_correction(self, ai_result, correct_result):
        """保存用户修正记录到 CSV，用于后续增量训练"""
        try:
            import csv
            log_path = os.path.join(os.path.expanduser("~"), "Desktop", "agent生成", "ai_correction_log.csv")
            file_exists = os.path.exists(log_path)
            with open(log_path, "a", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["时间", "图片路径", "AI识别结果", "用户修正结果"])
                img_path = self.img_list[self.img_idx] if self.img_list else ""
                writer.writerow([
                    datetime.now().isoformat(),
                    img_path,
                    ai_result,
                    correct_result
                ])
            print(f"[AI修正] 已记录: {ai_result} → {correct_result}")
        except Exception as e:
            print(f"[AI修正] 记录失败: {e}")

    def on_material_changed(self, event=None):
        self.filter_images()

    def load_images(self, folder=None):
        if folder is None:
            folder = IMAGE_BASE
        self.all_img_list = []
        if os.path.exists(folder):
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                self.all_img_list.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
        self.all_img_list = sorted(set(self.all_img_list))
        self.filter_images()

    def on_detect_complete(self, result_img, info, elapsed):
        """重写：检测完成后记录 AI 结果并启用修正按钮"""
        super().on_detect_complete(result_img, info, elapsed)
        # 记录最后一次 AI 识别结果
        if "material_auto" in info:
            self._last_ai_material = info["material_auto"]
        # 启用修正按钮
        if hasattr(self, "btn_correct"):
            self.btn_correct.config(state="normal")

    def do_detect(self):
        """重写：检测前禁用修正按钮"""
        if hasattr(self, "btn_correct"):
            self.btn_correct.config(state="disabled")
        super().do_detect()

    def filter_images(self):
        mode_text = self.material_var.get()
        keywords = self.MATERIAL_KEYWORDS.get(mode_text, [])
        if keywords:
            self.img_list = [p for p in self.all_img_list if any(k in os.path.basename(p) for k in keywords)]
        else:
            self.img_list = self.all_img_list[:]
        self.img_idx = 0
        self.update_file_label()
        if self.img_list:
            self.after(100, self.show_original)
        else:
            self.canvas_orig.delete("all")
            cw = max(self.canvas_orig.winfo_width(), 200)
            ch = max(self.canvas_orig.winfo_height(), 150)
            self.canvas_orig.create_text(cw // 2, ch // 2, text="无匹配图像", fill=MUTED,
                                        font=("Microsoft YaHei", 9))

    def _wrapped_detect(self, path):
        # 自动识别物料类型，二维码启用由 detect_alignment 根据识别结果决定
        return self._base_detect(path, enable_qr=True)


class RecheckPanel(DetectionPanel):
    MATERIAL_TYPES = [
        ("film_recheck", "隔膜存在检测"),
        ("battery_recheck", "成品检测"),
    ]

    def __init__(self, parent, **kw):
        super().__init__(parent, "复检检测", detect_recheck, **kw)
        self.detect_func = self._dispatch_detect
        combo = self._find_combobox()
        if combo:
            combo.bind("<<ComboboxSelected>>", self.on_type_changed)
        self.load_images()

    def _find_combobox(self):
        def walk(w):
            for child in w.winfo_children():
                if isinstance(child, ttk.Combobox):
                    return child
                result = walk(child)
                if result:
                    return result
            return None
        return walk(self)

    def on_type_changed(self, event=None):
        self.filter_images()

    def load_images(self, folder=None):
        if folder is None:
            folder = IMAGE_BASE
        self.all_img_list = []
        if os.path.exists(folder):
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                self.all_img_list.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
        self.all_img_list = sorted(set(self.all_img_list))
        self.filter_images()

    def filter_images(self):
        mode_text = self.material_var.get()
        if mode_text == "隔膜存在检测":
            keywords = ["Recheck_S_Film", "复检-隔膜"]
        else:
            keywords = ["Recheck_S_FinishProduct", "复检-锂电池"]
        self.img_list = [p for p in self.all_img_list if any(k in os.path.basename(p) for k in keywords)]
        self.img_idx = 0
        self.update_file_label()
        if self.img_list:
            self.after(100, self.show_original)
        else:
            self.canvas_orig.delete("all")
            cw = max(self.canvas_orig.winfo_width(), 200)
            ch = max(self.canvas_orig.winfo_height(), 150)
            self.canvas_orig.create_text(cw // 2, ch // 2, text="无匹配图像", fill=MUTED,
                                        font=("Microsoft YaHei", 9))

    def _dispatch_detect(self, path):
        mode_text = self.material_var.get()
        if mode_text == "隔膜存在检测":
            return detect_film_recheck(path)
        else:
            return detect_battery_recheck(path)



class CalibrationPanel(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.points = []  # [[px, py, mx, my], ...]
        self.calib_matrix = None
        self.current_image = None
        self.scale_factors = (1.0, 1.0)
        self.img_offset = (0, 0)
        self._build_ui()

    def _build_ui(self):
        tk.Label(self, text="九点标定", bg=BG, fg=ACCENT,
                font=("Microsoft YaHei", 11, "bold")).pack(anchor="w", padx=10, pady=(10, 5))

        content = tk.Frame(self, bg=BG)
        content.pack(fill="both", expand=True, padx=10, pady=5)

        # 左侧图像
        left = tk.Frame(content, bg=BG, width=950)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        img_card = tk.Frame(left, bg=CARD, bd=1, relief="solid",
                            highlightbackground=BORDER, highlightthickness=1)
        img_card.pack(fill="both", expand=True, pady=3)
        tk.Label(img_card, text="标定图像（点击图像采集点）", bg=CARD, fg=MUTED,
                font=("Microsoft YaHei", 9)).pack(anchor="w", padx=10, pady=(8, 4))

        self.canvas_img = tk.Canvas(img_card, bg="#0a0f1c", height=700, width=900,
                                   highlightthickness=0)
        self.canvas_img.pack(padx=10, pady=(0, 10), fill="both", expand=True)
        self.canvas_img.create_text(450, 350, text="请先加载标定图像", fill=MUTED,
                                   font=("Microsoft YaHei", 9))
        self.canvas_img.bind("<Button-1>", self.on_image_click)

        # 右侧控制
        right = tk.Frame(content, bg=BG, width=730)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)

        # 操作按钮
        btn_card = tk.Frame(right, bg=CARD, bd=1, relief="solid",
                            highlightbackground=BORDER, highlightthickness=1)
        btn_card.pack(fill="x", pady=3)
        tk.Label(btn_card, text="标定操作", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", padx=10, pady=(10, 5))

        tk.Button(btn_card, text="加载标定图像", bg=BLUE, fg="white",
                 font=("Microsoft YaHei", 9, "bold"), relief="flat",
                 command=self.load_image).pack(fill="x", padx=10, pady=(0, 3))
        tk.Button(btn_card, text="清除所有点", bg=BORDER, fg=TEXT,
                 font=("Microsoft YaHei", 9), relief="flat",
                 command=self.clear_points).pack(fill="x", padx=10, pady=2)
        tk.Button(btn_card, text="计算标定矩阵", bg=GREEN, fg="white",
                 font=("Microsoft YaHei", 9, "bold"), relief="flat",
                 command=self.compute_calibration).pack(fill="x", padx=10, pady=2)
        tk.Button(btn_card, text="保存标定", bg=BLUE, fg="white",
                 font=("Microsoft YaHei", 9, "bold"), relief="flat",
                 command=self.save_calibration).pack(fill="x", padx=10, pady=2)
        tk.Button(btn_card, text="加载标定", bg=BORDER, fg=TEXT,
                 font=("Microsoft YaHei", 9), relief="flat",
                 command=self.load_calibration).pack(fill="x", padx=10, pady=(2, 10))

        # 点列表
        point_card = tk.Frame(right, bg=CARD, bd=1, relief="solid",
                              highlightbackground=BORDER, highlightthickness=1)
        point_card.pack(fill="both", expand=True, pady=3)
        tk.Label(point_card, text="采集点列表", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 12, "bold")).pack(anchor="w", padx=10, pady=(10, 5))

        self.list_points = tk.Listbox(point_card, bg="#0a0f1c", fg=TEXT,
                                      font=("Consolas", 9), relief="flat",
                                      highlightthickness=1, highlightbackground=BORDER,
                                      selectbackground=ACCENT)
        self.list_points.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # 当前输入
        input_card = tk.Frame(right, bg=CARD, bd=1, relief="solid",
                              highlightbackground=BORDER, highlightthickness=1)
        input_card.pack(fill="x", pady=3)
        tk.Label(input_card, text="物理坐标 (mm)", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 9)).pack(anchor="w", padx=10, pady=(8, 4))

        coord_row = tk.Frame(input_card, bg=CARD)
        coord_row.pack(fill="x", padx=10)
        tk.Label(coord_row, text="X:", bg=CARD, fg=MUTED).pack(side="left")
        self.entry_phys_x = tk.Entry(coord_row, width=8, bg="#0a0f1c", fg=TEXT,
                                     insertbackground=TEXT, font=("Consolas", 10),
                                     highlightbackground=BORDER, highlightthickness=1, bd=0)
        self.entry_phys_x.pack(side="left", padx=(2, 8))
        tk.Label(coord_row, text="Y:", bg=CARD, fg=MUTED).pack(side="left")
        self.entry_phys_y = tk.Entry(coord_row, width=8, bg="#0a0f1c", fg=TEXT,
                                     insertbackground=TEXT, font=("Consolas", 10),
                                     highlightbackground=BORDER, highlightthickness=1, bd=0)
        self.entry_phys_y.pack(side="left", padx=2)

        self.lbl_point_hint = tk.Label(input_card, text="点击图像添加点，然后输入物理坐标",
                                      bg=CARD, fg=MUTED, font=("Microsoft YaHei", 9))
        self.lbl_point_hint.pack(anchor="w", padx=10, pady=(4, 10))

        # 状态
        self.lbl_calib_status = tk.Label(right, text="未标定", bg=BG, fg=MUTED,
                                        font=("Microsoft YaHei", 8))
        self.lbl_calib_status.pack(anchor="w", pady=5)

    def load_image(self):
        path = filedialog.askopenfilename(
            title="选择标定图像",
            filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )
        if not path:
            return
        img = imread_chinese(path)
        if img is None:
            messagebox.showerror("错误", "无法读取图像")
            return
        self.current_image = img
        self._show_image()

    def _get_display_geometry(self):
        cw = max(self.canvas_img.winfo_width(), 100)
        ch = max(self.canvas_img.winfo_height(), 100)
        return cw, ch

    def _show_image(self):
        if self.current_image is None:
            return
        img = self.current_image.copy()
        h, w = img.shape[:2]
        cw, ch = self._get_display_geometry()

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail((cw - 20, ch - 20), Image.LANCZOS)
        self.scale_factors = (pil.width / w, pil.height / h)
        self.img_offset = (cw // 2 - pil.width // 2, ch // 2 - pil.height // 2)
        photo = ImageTk.PhotoImage(pil)

        self.canvas_img.delete("all")
        self.canvas_img._photo = photo
        self.canvas_img.create_image(cw // 2, ch // 2, anchor="center", image=photo)

        # 绑定双击放大（仅绑定一次）
        if not getattr(self.canvas_img, '_viewer_bound', False):
            self.canvas_img._bgr_img = self.current_image
            self.canvas_img._zoom_title = "标定图像"
            self.canvas_img.bind("<Double-Button-1>", lambda e, c=self.canvas_img: _open_image_viewer(c))
            self.canvas_img._viewer_bound = True
        else:
            self.canvas_img._bgr_img = self.current_image

        for i, (px, py, mx, my) in enumerate(self.points):
            sx = int(px * self.scale_factors[0]) + self.img_offset[0]
            sy = int(py * self.scale_factors[1]) + self.img_offset[1]
            self.canvas_img.create_oval(sx-4, sy-4, sx+4, sy+4, fill=RED, outline="")
            self.canvas_img.create_text(sx+8, sy-8, text=str(i+1), fill=RED,
                                       font=("Consolas", 10, "bold"))

    def on_image_click(self, event):
        if self.current_image is None:
            return
        h, w = self.current_image.shape[:2]
        px = int((event.x - self.img_offset[0]) / self.scale_factors[0])
        py = int((event.y - self.img_offset[1]) / self.scale_factors[1])
        px = max(0, min(w-1, px))
        py = max(0, min(h-1, py))

        self.points.append([px, py, None, None])
        self._show_image()
        self._update_list()
        self.lbl_point_hint.config(text=f"点 #{len(self.points)}: 像素({px}, {py}) — 请输入物理坐标")

    def _update_list(self):
        self.list_points.delete(0, "end")
        for i, (px, py, mx, my) in enumerate(self.points):
            coord = f"{mx:.2f}, {my:.2f}" if mx is not None and my is not None else "待输入"
            self.list_points.insert("end", f"{i+1}. 像素({px}, {py}) -> 物理({coord})")

    def clear_points(self):
        self.points = []
        self.calib_matrix = None
        self._show_image()
        self._update_list()
        self.lbl_calib_status.config(text="未标定", fg=MUTED)
        self.lbl_point_hint.config(text="点击图像添加点，然后输入物理坐标")

    def compute_calibration(self):
        try:
            mx = float(self.entry_phys_x.get())
            my = float(self.entry_phys_y.get())
        except ValueError:
            messagebox.showwarning("提示", "请先输入物理坐标X和Y")
            return

        sel = self.list_points.curselection()
        if sel:
            idx = sel[0]
            self.points[idx][2] = mx
            self.points[idx][3] = my
            self._update_list()

        valid = [p for p in self.points if p[2] is not None and p[3] is not None]
        if len(valid) < 4:
            messagebox.showwarning("提示", f"至少需要4个完整点（当前{len(valid)}个）")
            return

        pixel_pts = np.array([[p[0], p[1]] for p in valid], dtype=np.float32)
        physical_pts = np.array([[p[2], p[3]] for p in valid], dtype=np.float32)

        H, mask = cv2.findHomography(pixel_pts, physical_pts, cv2.RANSAC, 5.0)
        if H is None:
            messagebox.showerror("错误", "无法计算标定矩阵")
            return

        self.calib_matrix = H.tolist()
        inliers = int(np.sum(mask)) if mask is not None else len(valid)
        self.lbl_calib_status.config(
            text=f"标定完成 ({inliers}/{len(valid)} 内点)",
            fg=GREEN
        )
        logger.info(f"九点标定完成，内点数: {inliers}/{len(valid)}")
        messagebox.showinfo("成功", f"标定矩阵计算完成！\n内点数: {inliers}/{len(valid)}")

    def save_calibration(self):
        if self.calib_matrix is None:
            messagebox.showwarning("提示", "请先计算标定矩阵")
            return
        try:
            with open("calibration.json", "w", encoding="utf-8") as f:
                json.dump({
                    "matrix": self.calib_matrix,
                    "points": self.points
                }, f, ensure_ascii=False, indent=2)
            messagebox.showinfo("成功", "标定数据已保存到 calibration.json")
            logger.info("标定数据已保存")
        except Exception as e:
            messagebox.showerror("错误", f"保存失败: {e}")

    def load_calibration(self):
        try:
            with open("calibration.json", "r", encoding="utf-8") as f:
                data = json.load(f)
            self.calib_matrix = data.get("matrix")
            self.points = data.get("points", [])
            self._update_list()
            self.lbl_calib_status.config(text="已加载标定数据", fg=GREEN)
            if self.current_image is not None:
                self._show_image()
            messagebox.showinfo("成功", "标定数据已加载")
            logger.info("标定数据已加载")
        except FileNotFoundError:
            messagebox.showwarning("提示", "未找到 calibration.json")
        except Exception as e:
            messagebox.showerror("错误", f"加载失败: {e}")


class HistoryPanel(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self._build_ui()
        self.load_history()

    def _build_ui(self):
        tk.Label(self, text="检测日志", bg=BG, fg=ACCENT,
                font=("Microsoft YaHei", 11, "bold")).pack(anchor="w", padx=10, pady=(10, 5))

        toolbar = tk.Frame(self, bg=BG)
        toolbar.pack(fill="x", padx=10, pady=5)

        tk.Button(toolbar, text="刷新", bg=BLUE, fg="white",
                 font=("Microsoft YaHei", 9, "bold"), relief="flat",
                 command=self.load_history).pack(side="left", padx=(0, 5))
        tk.Button(toolbar, text="清空记录", bg=BORDER, fg=TEXT,
                 font=("Microsoft YaHei", 9), relief="flat",
                 command=self.clear_history).pack(side="left")

        self.lbl_count = tk.Label(toolbar, text="共 0 条记录", bg=BG, fg=MUTED,
                                  font=("Microsoft YaHei", 10))
        self.lbl_count.pack(side="right")

        card = tk.Frame(self, bg=CARD, bd=1, relief="solid",
                        highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="both", expand=True, padx=10, pady=5)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#0a0f1c", fieldbackground="#0a0f1c",
                        foreground=TEXT, rowheight=20, font=("Consolas", 9))
        style.configure("Treeview.Heading", background=CARD, foreground=TEXT,
                        font=("Microsoft YaHei", 9, "bold"))
        style.map("Treeview", background=[("selected", ACCENT)])

        columns = ("time", "file", "status", "defects", "elapsed")
        self.tree = ttk.Treeview(card, columns=columns, show="headings",
                                 selectmode="browse", style="Treeview")

        self.tree.heading("time", text="时间")
        self.tree.heading("file", text="文件名")
        self.tree.heading("status", text="状态")
        self.tree.heading("defects", text="缺陷")
        self.tree.heading("elapsed", text="耗时(ms)")

        self.tree.column("time", width=180, anchor="center")
        self.tree.column("file", width=280, anchor="w")
        self.tree.column("status", width=100, anchor="center")
        self.tree.column("defects", width=350, anchor="w")
        self.tree.column("elapsed", width=100, anchor="center")

        vsb = ttk.Scrollbar(card, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)

        self.tree.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        vsb.pack(side="right", fill="y", pady=10)

    def load_history(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        if not os.path.exists(HISTORY_FILE):
            self.lbl_count.config(text="共 0 条记录")
            return

        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                rows = list(reader)

            if rows and rows[0][0] == "时间":
                data_rows = rows[1:]
            else:
                data_rows = rows

            for row in reversed(data_rows):
                if len(row) >= 5:
                    status = row[2]
                    tag = "ok" if status == "OK" else "ng"
                    self.tree.insert("", "end", values=row[:5], tags=(tag,))

            self.tree.tag_configure("ok", foreground=GREEN)
            self.tree.tag_configure("ng", foreground=RED)
            self.lbl_count.config(text=f"共 {len(data_rows)} 条记录")
        except Exception as e:
            print(f"加载历史记录失败: {e}")

    def clear_history(self):
        if messagebox.askyesno("确认", "确定要清空所有检测记录吗？"):
            try:
                if os.path.exists(HISTORY_FILE):
                    os.remove(HISTORY_FILE)
                self.load_history()
                logger.info("历史记录已清空")
            except Exception as e:
                messagebox.showerror("错误", f"清空失败: {e}")



class HardwarePanel(tk.Frame):
    DEVICES = [
        ("camera1", "相机一（辅材）"),
        ("camera2", "相机二（壳体）"),
        ("recheck_camera", "复检相机"),
        ("light", "光源控制器"),
    ]

    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.device_states = {k: False for k, _ in self.DEVICES}
        self.light_brightness = 128
        self._build_ui()

    def _build_ui(self):
        tk.Label(self, text="硬件控制", bg=BG, fg=ACCENT,
                font=("Microsoft YaHei", 11, "bold")).pack(anchor="w", padx=10, pady=(10, 5))

        content = tk.Frame(self, bg=BG)
        content.pack(fill="both", expand=True, padx=10, pady=5)

        # 相机控制
        cam_card = tk.Frame(content, bg=CARD, bd=1, relief="solid",
                            highlightbackground=BORDER, highlightthickness=1)
        cam_card.pack(fill="x", pady=3)
        tk.Label(cam_card, text="工业相机", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 11, "bold")).pack(anchor="w", padx=12, pady=(10, 8))

        self.device_widgets = {}
        for key, name in self.DEVICES[:3]:
            row = tk.Frame(cam_card, bg=CARD)
            row.pack(fill="x", padx=12, pady=3)
            tk.Label(row, text=name, bg=CARD, fg=TEXT,
                    font=("Microsoft YaHei", 10)).pack(side="left")

            lbl = tk.Label(row, text="离线", bg="#7f1d1d", fg="white",
                          font=("Microsoft YaHei", 9), padx=6, pady=1)
            lbl.pack(side="right", padx=(0, 5))

            btn = tk.Button(row, text="连接", bg=BLUE, fg="white",
                           font=("Microsoft YaHei", 9), relief="flat",
                           command=lambda k=key: self.toggle_device(k))
            btn.pack(side="right")

            self.device_widgets[key] = (lbl, btn)

        # 光源控制
        light_card = tk.Frame(content, bg=CARD, bd=1, relief="solid",
                              highlightbackground=BORDER, highlightthickness=1)
        light_card.pack(fill="x", pady=3)
        tk.Label(light_card, text="光源控制器", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 11, "bold")).pack(anchor="w", padx=12, pady=(10, 8))

        light_row = tk.Frame(light_card, bg=CARD)
        light_row.pack(fill="x", padx=12, pady=3)
        tk.Label(light_row, text="光源控制器", bg=CARD, fg=TEXT,
                font=("Microsoft YaHei", 10)).pack(side="left")
        self.lbl_light = tk.Label(light_row, text="离线", bg="#7f1d1d", fg="white",
                                  font=("Microsoft YaHei", 9), padx=6, pady=1)
        self.lbl_light.pack(side="right", padx=(0, 5))
        self.btn_light = tk.Button(light_row, text="连接", bg=BLUE, fg="white",
                                   font=("Microsoft YaHei", 9), relief="flat",
                                   command=lambda: self.toggle_device("light"))
        self.btn_light.pack(side="right")
        self.device_widgets["light"] = (self.lbl_light, self.btn_light)

        slider_frame = tk.Frame(light_card, bg=CARD)
        slider_frame.pack(fill="x", padx=12, pady=(5, 5))
        tk.Label(slider_frame, text="亮度", bg=CARD, fg=MUTED,
                font=("Microsoft YaHei", 10)).pack(side="left")
        self.lbl_brightness = tk.Label(slider_frame, text="128", bg=CARD, fg=TEXT,
                                       font=("Consolas", 10))
        self.lbl_brightness.pack(side="right")

        self.scale_brightness = tk.Scale(light_card, from_=0, to=255, orient="horizontal",
                                         bg=CARD, fg=TEXT, highlightthickness=0,
                                         troughcolor=BORDER, activebackground=ACCENT,
                                         command=self.on_brightness_change)
        self.scale_brightness.set(128)
        self.scale_brightness.pack(fill="x", padx=12, pady=(0, 5))

        preset_frame = tk.Frame(light_card, bg=CARD)
        preset_frame.pack(fill="x", padx=12, pady=(0, 10))
        for label, val in [("相机一光源", 180), ("相机二光源", 180), ("复检光源", 200), ("全部关闭", 0)]:
            tk.Button(preset_frame, text=label, bg=BORDER, fg=TEXT,
                     font=("Microsoft YaHei", 9), relief="flat",
                     command=lambda v=val: self.set_brightness(v)).pack(
                         side="left", expand=True, fill="x", padx=2)

    def toggle_device(self, key):
        self.device_states[key] = not self.device_states[key]
        state = self.device_states[key]
        lbl, btn = self.device_widgets[key]
        if state:
            lbl.config(text="在线", bg=GREEN)
            btn.config(text="断开", bg=RED)
        else:
            lbl.config(text="离线", bg="#7f1d1d")
            btn.config(text="连接", bg=BLUE)
        logger.info(f"{key} {'已连接' if state else '已断开'}")

    def on_brightness_change(self, val):
        self.light_brightness = int(val)
        self.lbl_brightness.config(text=str(self.light_brightness))

    def set_brightness(self, val):
        self.scale_brightness.set(val)
        self.light_brightness = val
        self.lbl_brightness.config(text=str(val))
        logger.info(f"光源亮度设置为 {val}")


class MainApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("扣式电池视觉检测系统 v4.4")
        self.geometry("2560x1600")
        self.minsize(1200, 700)
        self.configure(bg=BG)

        self.agent = None
        self._init_battery_agent()

        # ---- SmartAfter 客户端初始化 ----
        self.smartafter_client = None
        if SMARTAFTER_AVAILABLE:
            try:
                self.smartafter_client = SmartAfterClient(base_url="http://localhost:5000")
                print(f"[SmartAfter] 客户端初始化成功: {self.smartafter_client.base_url}")
            except Exception as e:
                print(f"[SmartAfter] 客户端初始化失败: {e}")

        self._build_header()
        self._build_body()
        self._build_footer()
        self._check_calibration()

    def _init_battery_agent(self):
        """后台加载本地LLM Agent，不阻塞UI启动"""
        import sys
        print(f"[Agent] 当前Python解释器: {sys.executable}")
        if not BATTERY_AGENT_AVAILABLE:
            print("[Agent] battery_agent.py 导入失败，跳过加载")
            return
        # 预检查 gpt4all 是否在当Python环境中
        try:
            import gpt4all
            print(f"[Agent] gpt4all 已导入")
        except Exception as e:
            print(f"[Agent] gpt4all 未安装在此Python中: {sys.executable}")
            print(f"[Agent] 错误: {e}")
            print("[Agent] 解决方法: 在终端执行以下命令安装")
            print(f"   {sys.executable} -m pip install gpt4all==2.8.2")
            return
        # 模型放在用户主目录下的 agent生成\models\qwen\ 中
        model_path = os.path.join(
            os.path.expanduser("~"),
            "agent生成", "models", "qwen",
            "Qwen2___5-0___5B-Instruct-GGUF",
            "qwen2.5-0.5b-instruct-q4_k_m.gguf"
        )
        if not os.path.exists(model_path):
            print(f"[Agent] 模型文件不存在: {model_path}")
            return
        create_agent_background(model_path, self._on_agent_ready)

    def _on_agent_ready(self, agent):
        """Agent加载完成回调"""
        self.agent = agent
        if agent and agent.llm_ready:
            print("[Agent] 本地模型加载成功，已就绪")
        else:
            err = agent.load_error if agent else "unknown"
            print(f"[Agent] LLM加载失败: {err}")
            print("[Agent] 问答功能仍可用（仅知识库检索）")

    def _build_header(self):
        hdr = tk.Frame(self, bg=HEADER_BG, height=55)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")

        logo = tk.Frame(hdr, bg=ACCENT, width=36, height=36)
        logo.place(x=15, y=10)
        tk.Label(logo, text="B", bg=ACCENT, fg="white",
                font=("Arial", 18, "bold")).place(relx=0.5, rely=0.5, anchor="center")

        title_frame = tk.Frame(hdr, bg=HEADER_BG)
        title_frame.place(x=62, y=8)
        tk.Label(title_frame, text="扣式电池视觉检测系统", bg=HEADER_BG, fg=TEXT,
                font=("Microsoft YaHei", 11, "bold")).pack(anchor="w")
        tk.Label(title_frame, text="Coin Cell Battery Vision Inspection System",
                bg=HEADER_BG, fg=MUTED,
                font=("Microsoft YaHei", 10)).pack(anchor="w")

        status_frame = tk.Frame(hdr, bg=HEADER_BG)
        status_frame.place(relx=1.0, y=15, anchor="ne", x=-20)

        self.badge_plc = tk.Label(status_frame, text="PLC: 未连接", bg="#7f1d1d",
                                  fg="white", font=("Microsoft YaHei", 10),
                                  padx=8, pady=2)
        self.badge_plc.pack(side="right", padx=(5, 0))

        self.badge_calib = tk.Label(status_frame, text="标定: 未完成", bg="#334155",
                                    fg="white", font=("Microsoft YaHei", 10),
                                    padx=8, pady=2)
        self.badge_calib.pack(side="right")

    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=12)

        # 左侧状态面板
        left = tk.Frame(body, bg=BG, width=475)
        left.pack(side="left", fill="y", padx=(0, 12))
        left.pack_propagate(False)

        self.status_panel = SystemStatusPanel(left)
        self.status_panel.pack(fill="x", pady=(0, 8))

        self.plc_panel = PLCControlPanel(left)
        self.plc_panel.pack(fill="x")

        # 右侧主面板
        right = tk.Frame(body, bg=CARD, bd=1, relief="solid",
                         highlightbackground=BORDER, highlightthickness=1)
        right.pack(side="left", fill="both", expand=True)

        # Tab 按钮
        tab_bar = tk.Frame(right, bg=CARD, height=42)
        tab_bar.pack(fill="x")
        tab_bar.pack_propagate(False)

        self.tab_buttons = {}
        tab_defs = [
            ("assembly", "对位检测"),
            ("recheck", "复检检测"),
            ("calibration", "九点标定"),
            ("history", "日志记录"),
            ("hardware", "硬件控制"),
            ("smartafter", "AI运维"),
        ]
        for i, (key, label) in enumerate(tab_defs):
            btn = tk.Button(tab_bar, text=label, bg=CARD, fg=ACCENT if i==0 else MUTED,
                           font=("Microsoft YaHei", 10, "bold" if i==0 else ""),
                           relief="flat", bd=0,
                           command=lambda k=key: self.switch_tab(k))
            btn.pack(side="left", padx=(12 if i==0 else 4, 4), pady=8)
            self.tab_buttons[key] = btn

        tk.Frame(right, bg=BORDER, height=1).pack(fill="x")

        # Tab 内容区
        self.tab_content = tk.Frame(right, bg=BG)
        self.tab_content.pack(fill="both", expand=True, padx=10, pady=10)

        self.panels = {}
        self.panels["assembly"] = AssemblyPanel(self.tab_content)
        self.panels["recheck"] = RecheckPanel(self.tab_content)
        self.panels["calibration"] = CalibrationPanel(self.tab_content)
        self.panels["history"] = HistoryPanel(self.tab_content)
        self.panels["hardware"] = HardwarePanel(self.tab_content)
        # ---- SmartAfter AI运维助手面板 ----
        if SMARTAFTER_AVAILABLE:
            self.panels["smartafter"] = SmartAfterChatPanel(self.tab_content, bg=BG)
        else:
            # 占位面板
            placeholder = tk.Frame(self.tab_content, bg=BG)
            tk.Label(placeholder, text="SmartAfter 未启用", bg=BG, fg=MUTED,
                    font=("Microsoft YaHei", 14)).pack(expand=True)
            self.panels["smartafter"] = placeholder

        for p in [self.panels["assembly"], self.panels["recheck"]]:
            p.on_stats_update = self._update_global_stats

        self.current_tab = "assembly"
        self.panels["assembly"].pack(fill="both", expand=True)
        self.status_panel.set_running(True)

    def _build_footer(self):
        foot = tk.Frame(self, bg=HEADER_BG, height=32)
        foot.pack(fill="x", side="bottom")
        foot.pack_propagate(False)
        tk.Label(foot, text="扣式电池视觉检测系统 v4.4 | Industrial Vision Inspection",
                bg=HEADER_BG, fg=MUTED, font=("Microsoft YaHei", 9)).pack(pady=6)

    def switch_tab(self, key):
        for p in self.panels.values():
            p.pack_forget()
        self.panels[key].pack(fill="both", expand=True)
        self.current_tab = key

        for k, btn in self.tab_buttons.items():
            if k == key:
                btn.config(fg=ACCENT, font=("Microsoft YaHei", 12, "bold"))
            else:
                btn.config(fg=MUTED, font=("Microsoft YaHei", 10, ""))

        self.status_panel.set_running(key in ("assembly", "recheck", "smartafter"))

    def _update_global_stats(self, total, ok, ng):
        self.status_panel.update_stats(total, ok, ng)

    def _check_calibration(self):
        if os.path.exists("calibration.json"):
            self.badge_calib.config(text="标定: 已完成", bg=BLUE)
            self.status_panel.set_calibration_status(True)


if __name__ == "__main__":
    app = MainApp()
    app.mainloop()
