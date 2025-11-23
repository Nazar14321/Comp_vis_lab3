import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

def hsv_masking(image, target_hsv=(0, 255, 255), h_range=20, sv_range=210):
    rgb_to_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.int32)
    H, S, V = cv2.split(rgb_to_hsv)

    th, ts, tv = target_hsv

    hue_delta = np.minimum(np.abs(H - th), 180 - np.abs(H - th))
    distance = np.sqrt(
        (hue_delta / h_range) ** 2 +
        ((S - ts) / sv_range) ** 2 +
        ((V - tv) / sv_range) ** 2
    )

    mask = (distance >= 1).astype(np.uint8) * 255
    filtered = cv2.bitwise_and(image, image, mask=mask)

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Вхідне зображення")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Створена маска")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(filtered)
    plt.title("Після фільтрації")
    plt.axis("off")

    plt.show()

    return filtered

def apply_kmeans(img, k=2):
    flattened = img.reshape((-1, 3)).astype(np.float32)
    rule = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)

    _, lbls, ctrs = cv2.kmeans(
        flattened, k, None, rule, 12, cv2.KMEANS_PP_CENTERS
    )

    ctrs = np.uint8(ctrs)
    segmented = ctrs[lbls.flatten()].reshape(img.shape)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Перед сегментацією")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(segmented)
    plt.title(f"Сегментація K-Means: {k} кластер(и)")
    plt.axis("off")

    plt.show()

    return segmented
def find_objects_in_area(process_img, display_img, poly_points, min_area=2, directory="результати"):
    gray_img = cv2.cvtColor(process_img, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    local_mask = np.zeros_like(binary)
    cv2.fillPoly(local_mask, [poly_points], 255)

    masked_binary = cv2.bitwise_and(binary, binary, mask=local_mask)

    labels_count, labels_map, stats, centroids = cv2.connectedComponentsWithStats(
        masked_binary, connectivity=8
    )

    regions_area = stats[1:, cv2.CC_STAT_AREA]
    valid = np.where(regions_area > min_area)[0] + 1
    total_objects = len(valid)

    vis_gray = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
    vis_color = display_img.copy()

    for label in valid:
        x, y, w, h, area = stats[label]
        cv2.rectangle(vis_gray, (x, y), (x + w, y + h), (255, 0, 0), 1)
        cv2.rectangle(vis_color, (x, y), (x + w, y + h), (255, 0, 0), 1)

    cv2.polylines(vis_color, [poly_points], True, (0, 255, 255), 1)

    plt.figure(figsize=(13, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(vis_gray)
    plt.title(f"Знайдено об’єктів: {total_objects}")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(vis_color)
    plt.title("Окреслені об’єкти у полігоні")
    plt.axis("off")

    plt.show()

    os.makedirs(directory, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    cv2.imwrite(os.path.join(directory, f"обробка_{timestamp}.png"),
                cv2.cvtColor(vis_gray, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(directory, f"рамки_{timestamp}.png"),
                cv2.cvtColor(vis_color, cv2.COLOR_RGB2BGR))

    return total_objects, vis_gray, vis_color

polygon = np.array([
    [163, 77],
    [177, 74],
    [246, 117],
    [321, 147],
    [351, 191],
    [350, 210],
    [200, 306],
    [186, 303]
], dtype=np.int32)
path = "image.png"

raw = cv2.imread(path)
rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

stepA = hsv_masking(rgb,h_range = 25, sv_range=230)
stepB = apply_kmeans(stepA, k=2)

result, img_a, img_b = find_objects_in_area(stepB, rgb, polygon)

print("Кількість будівель у полігоні:", result)