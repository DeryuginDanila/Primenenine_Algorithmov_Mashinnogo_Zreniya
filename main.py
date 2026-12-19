from pathlib import Path
import cv2
import ezdxf
import numpy as np
file = "picture.dxf"
contrast = 35
minarea = 100
corners = []
split = True


def render(solids):
    shapes = [np.array([(v.x, v.y) for v in s.vertices()]) for s in solids]
    points = np.vstack(shapes)
    left, bottom = points.min(axis=0)
    right, top = points.max(axis=0)
    scale = 999 / (right - left)
    height = round((top - bottom) * scale)
    image = np.full((height + 1, 1000), 255, np.uint8)
    for solid, shape in zip(solids, shapes):
        polygon = (shape - [left, top]) * [scale, -scale]
        color = solid.rgb or (0, 0, 0)
        gray = round(np.dot(color, [0.299, 0.587, 0.114]))
        cv2.fillConvexPoly(image, np.rint(polygon).astype(np.int32), gray)
    return image


def loadimage(file):
    path = Path(file)
    if path.suffix.lower() == ".dxf":
        doc = ezdxf.readfile(path)
        space = doc.modelspace()
        solids = list(space.query("SOLID"))
        if solids:
            return render(solids)
        image, = space.query("IMAGE")
        definition = doc.entitydb[image.dxf.image_def_handle]
        path = path.parent / definition.dxf.filename
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)



def getcorners(image):
    bright = cv2.inRange(image, 190, 255)
    lines = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = np.subtract(image.shape, 1)
    frame = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    if not lines[0]:
        return frame
    edge = max(lines[0], key=cv2.contourArea)
    quad = cv2.approxPolyDP(edge, cv2.arcLength(edge, True) * 0.02, True)
    if len(quad) != 4 or not cv2.isContourConvex(quad):
        return frame
    points = quad.reshape(4, 2)
    if cv2.contourArea(quad, oriented=True) < 0:
        points = points[::-1]
    start = points.sum(axis=1).argmin()
    return np.roll(points, -start, axis=0).astype(np.float32)


def getmask(image):
    blur = cv2.medianBlur(image, 5)
    mask = (blur < np.median(blur) - contrast).astype(np.uint8)
    mask[:3] = mask[-3:] = 0
    mask[:, :3] = mask[:, -3:] = 0
    return mask


def divide(spot):
    distance = cv2.distanceTransform(spot, cv2.DIST_L2, 5)
    cores = (distance > distance.max() * 0.65).astype(np.uint8)
    count = cv2.connectedComponents(cores)[0]
    if count <= 2:
        return [spot]
    nearest = cv2.distanceTransformWithLabels(
        1 - cores, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
    )[1]
    return [spot * (nearest == i) for i in range(1, count)]


def getboxes(mask, matrix):
    count, labels = cv2.connectedComponents(mask)
    boxes = []
    for i in range(1, count):
        spot = (labels == i).astype(np.uint8)
        if spot.sum() < minarea:
            continue
        for part in divide(spot) if split else [spot]:
            x, y, w, h = cv2.boundingRect(part)
            r, b = x + w - 1, y + h - 1
            rect = np.float32([[(x, y), (r, y), (r, b), (x, b)]])
            points = cv2.perspectiveTransform(rect, matrix)[0]
            boxes.append(np.rint(points).astype(np.int32).tolist())
    return boxes


image = loadimage(file)
surface = np.float32(corners) if corners else getcorners(image)
plane = np.float32([(0, 0), (680, 0), (680, 400), (0, 400)])
matrix = cv2.getPerspectiveTransform(surface, plane)
flat = cv2.warpPerspective(image, matrix, (681, 401))
mask = getmask(flat)
boxes = getboxes(mask, np.linalg.inv(matrix))
result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
for box in boxes:
    cv2.polylines(result, [np.int32(box)], True, (0, 0, 220), 2, cv2.LINE_AA)
cv2.imwrite("result.png", result)
print(boxes)

