# -*- coding: utf-8 -*-
"""ДЗ: шаблон. Заполните TODO; команды и контракт — в README.md."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    points = np.asarray(points, dtype=np.float64)
    c = np.mean(points, axis=0)
    shifted = points - c
    dists = np.linalg.norm(shifted, axis=1)
    mean_dist = np.mean(dists)
    s = np.sqrt(2) / mean_dist if mean_dist > 1e-12 else 1.0
    T = np.array([
        [s, 0.0, -s * c[0]],
        [0.0, s, -s * c[1]],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)
    q = shifted * s
    return q, T


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 4:
        raise ValueError("Для DLT требуется не менее 4 точек")
    src_norm, T_src = normalize_points(src)
    dst_norm, T_dst = normalize_points(dst)
    A = []
    for (x, y), (xp, yp) in zip(src_norm, dst_norm):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, xp * x, xp * y, xp])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, yp * x, yp * y, yp])
    A = np.asarray(A, dtype=np.float64)
    U, S, Vt = np.linalg.svd(A)
    if len(S) < 8 or S[7] < 1e-8:
        raise ValueError("Вырожденная конфигурация точек (ранг < 8)")
    H_norm = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    if abs(H[2, 2]) < 1e-12:
        raise ValueError("Вырожденная матрица: H[2, 2] близко к нулю")
    return H / H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    if n < 4:
        raise ValueError("Требуется как минимум 4 точки")
    rng = np.random.default_rng(seed)
    best_mask = np.zeros(n, dtype=bool)
    best_count = 0
    for _ in range(iterations):
        idx = rng.choice(n, 4, replace=False)
        try:
            H_cand = dlt(src[idx], dst[idx])
        except ValueError:
            continue
        proj = project(src, H_cand)
        errors = np.linalg.norm(proj - dst, axis=1)
        mask = errors < threshold
        count = int(np.sum(mask))
        if count > best_count:
            best_count = count
            best_mask = mask
    if best_count < 4:
        raise ValueError("RANSAC не нашел достаточного числа инлаеров")
    H = dlt(src[best_mask], dst[best_mask])
    return H, best_mask


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    if detector.lower() == 'sift':
        det = cv2.SIFT_create()
        norm = cv2.NORM_L2
    elif detector.lower() == 'orb':
        det = cv2.ORB_create(nfeatures=2000)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError(f"Неизвестный детектор: {detector}")

    kp1, desc1 = det.detectAndCompute(image1, None)
    kp2, desc2 = det.detectAndCompute(image2, None)

    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        raise ValueError("Недостаточно ключевых точек")

    matcher = cv2.BFMatcher(norm, crossCheck=False)
    matches = matcher.knnMatch(desc1, desc2, k=2)

    pts1, pts2 = [], []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio * n.distance:
                pts1.append(kp1[m.queryIdx].pt)
                pts2.append(kp2[m.trainIdx].pt)

    if len(pts1) < 4:
        raise ValueError("Недостаточно совпадений после ratio test")

    return np.asarray(pts1, dtype=np.float64), np.asarray(pts2, dtype=np.float64)


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms):
    """H_i: кадр i → система первого кадра; чёрный цвет не означает пустоту."""
    all_corners = []
    for img, H in zip(images, transforms):
        h, w = img.shape[:2]
        corners = np.float64([[0, 0], [w, 0], [w, h], [0, h]])
        q = np.column_stack([corners, np.ones(4)]) @ H.T
        proj = q[:, :2] / q[:, 2:3]
        all_corners.append(proj)
    all_corners = np.vstack(all_corners)
    xmin, ymin = np.min(all_corners, axis=0)
    xmax, ymax = np.max(all_corners, axis=0)

    canvas_w = int(np.round(xmax - xmin))
    canvas_h = int(np.round(ymax - ymin))
    shift = np.array([[1.0, 0.0, -xmin], [0.0, 1.0, -ymin], [0.0, 0.0, 1.0]], dtype=np.float64)

    accumulator = np.zeros((canvas_h, canvas_w, 3), dtype=np.float64)
    weights_sum = np.zeros((canvas_h, canvas_w, 1), dtype=np.float64)

    for img, H in zip(images, transforms):
        h, w = img.shape[:2]
        T = shift @ H
        pad_m = np.zeros((h + 2, w + 2), np.uint8)
        pad_m[1:-1, 1:-1] = 1
        dt = cv2.distanceTransform(pad_m, cv2.DIST_L2, 3)[1:-1, 1:-1].astype(np.float64)

        warped_img = cv2.warpPerspective(img.astype(np.float64), T, (canvas_w, canvas_h))
        warped_weight = cv2.warpPerspective(dt, T, (canvas_w, canvas_h))[:, :, None]

        accumulator += warped_img * warped_weight
        weights_sum += warped_weight

    valid = (weights_sum > 1e-6)
    out = np.zeros_like(accumulator)
    out[valid[:, :, 0]] = accumulator[valid[:, :, 0]] / weights_sum[valid[:, :, 0]]
    result = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return result, shift


def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    if previous is None or alpha >= 1.0:
        return current
    pts_prev = project(corners, previous)
    pts_curr = project(corners, current)
    pts_smooth = (1.0 - alpha) * pts_prev + alpha * pts_curr
    return dlt(corners, pts_smooth)


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    th, tw = texture.shape[:2]
    fh, fw = frame.shape[:2]
    mask = np.ones((th, tw), dtype=np.float32)
    warped_tex = cv2.warpPerspective(texture, H, (fw, fh))
    warped_mask = cv2.warpPerspective(mask, H, (fw, fh))[:, :, None]

    out = frame.astype(np.float64).copy()
    valid = warped_mask > 0.5
    blend = out * (1.0 - opacity) + warped_tex.astype(np.float64) * opacity
    out = np.where(valid, blend, out)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def stitch(images, detector='sift', ratio=0.75, seed=0):
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    panorama, _ = feather_blend(images, transforms)
    return panorama, reports


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4, display=False):
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Не удалось открыть видео/камеру')
    writer, previous, count, tracked = None, None, 0, 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            try:
                a, b = match_points(reference, frame, detector)
                H, _ = ransac_homography(a, b, iterations=150)
                previous = smooth_homography(previous, H, image_corners(reference), alpha)
                # Текстура масштабируется в размер опорного изображения.
                tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
                frame = overlay(frame, tex, previous)
                tracked += 1
            except ValueError:
                previous = None  # При потере цели старую H не рисуем.
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 15
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = выход', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Видео не содержит кадров')
    return dict(frames=count, tracked=tracked, fps=count / elapsed)


def main():
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--display', action='store_true')
    args = parser.parse_args()
    if args.command == 'panorama':
        image, report = stitch([read_image(p) for p in args.images], args.detector, seed=args.seed)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, alpha=args.alpha, display=args.display)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
