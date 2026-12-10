import numpy as np
import matplotlib.pyplot as plt


def load_obj_grouped(filename, default_group="Default"):
    """Загружает OBJ, разбивает многоугольники на треугольники и сохраняет группы."""
    vertices = []
    triangles = []
    groups = []
    current_group = default_group

    with open(filename, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] in ("g", "o") and len(parts) > 1:
                current_group = parts[1]
            elif parts[0] == "f" and len(parts) >= 4:
                ids = [int(item.split("/")[0]) for item in parts[1:]]
                ids = [i - 1 if i > 0 else len(vertices) + i for i in ids]
                for i in range(1, len(ids) - 1):
                    triangles.append([vertices[ids[0]], vertices[ids[i]], vertices[ids[i + 1]]])
                    groups.append(current_group)

    if not triangles:
        raise ValueError(f"В файле {filename} не найдены грани.")
    return np.asarray(triangles, dtype=float), groups


def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v, dtype=float)


def rotation_x(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rotation_y(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rotation_z(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def transform(triangles, scale=1.0, angles=(0, 0, 0), position=(0, 0, 0)):
    rot = rotation_z(angles[2]) @ rotation_y(angles[1]) @ rotation_x(angles[0])
    return (triangles * scale) @ rot.T + np.asarray(position, dtype=float)


def camera_coordinates(points, camera_position, target, world_up=(0, 1, 0)):
    cp = np.asarray(camera_position, dtype=float)
    forward = normalize(np.asarray(target, dtype=float) - cp)
    right = normalize(np.cross(forward, np.asarray(world_up, dtype=float)))
    if np.linalg.norm(right) < 1e-12:
        right = np.array([1.0, 0.0, 0.0])
    up = normalize(np.cross(right, forward))
    rel = points - cp
    return np.stack((rel @ right, rel @ up, rel @ forward), axis=-1)


def rasterize(triangles_camera, triangle_colors, width, height, light_camera,
              ambient=0.28, light_intensity=0.72, pixels_per_unit=20):
    """Z-буфер и плоское освещение I = Iист * cos(alpha) с фоновым светом."""
    z_buffer = np.full((height, width), np.inf)
    image = np.ones((height, width, 3), dtype=float)

    for tri, base_color in zip(triangles_camera, triangle_colors):
        p1, p2, p3 = tri
        if min(p1[2], p2[2], p3[2]) <= 0:
            continue

        screen = np.array([
            [width / 2 + p1[0] * pixels_per_unit, height / 2 - p1[1] * pixels_per_unit],
            [width / 2 + p2[0] * pixels_per_unit, height / 2 - p2[1] * pixels_per_unit],
            [width / 2 + p3[0] * pixels_per_unit, height / 2 - p3[1] * pixels_per_unit],
        ])
        q1, q2, q3 = screen
        x0 = max(0, int(np.floor(screen[:, 0].min())))
        x1 = min(width - 1, int(np.ceil(screen[:, 0].max())))
        y0 = max(0, int(np.floor(screen[:, 1].min())))
        y1 = min(height - 1, int(np.ceil(screen[:, 1].max())))
        if x0 > x1 or y0 > y1:
            continue

        e1, e2 = q2 - q1, q3 - q1
        den = e1[0] * e2[1] - e2[0] * e1[1]
        if abs(den) < 1e-12:
            continue

        normal = normalize(np.cross(p2 - p1, p3 - p1))
        center = (p1 + p2 + p3) / 3.0
        to_light = normalize(light_camera - center)
        cos_alpha = abs(float(np.dot(normal, to_light)))
        intensity = np.clip(ambient + light_intensity * cos_alpha, 0.0, 1.0)
        color = np.clip(np.asarray(base_color) * intensity, 0.0, 1.0)

        xs = np.arange(x0, x1 + 1) + 0.5
        ys = np.arange(y0, y1 + 1) + 0.5
        xx, yy = np.meshgrid(xs, ys)
        dx, dy = xx - q1[0], yy - q1[1]
        a = (dx * e2[1] - e2[0] * dy) / den
        b = (e1[0] * dy - dx * e1[1]) / den
        c = 1.0 - a - b
        inside = (a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9)
        depth = c * p1[2] + a * p2[2] + b * p3[2]
        region = z_buffer[y0:y1 + 1, x0:x1 + 1]
        update = inside & (depth < region)
        if np.any(update):
            region[update] = depth[update]
            image_region = image[y0:y1 + 1, x0:x1 + 1]
            image_region[update] = color

    return image


def main():
    # Аэролодку центрируем и приводим к габариту около 10 единиц.
    boat, _ = load_obj_grouped("airboat.obj", "Airboat")
    points = boat.reshape(-1, 3)
    mins, maxs = points.min(axis=0), points.max(axis=0)
    center = (mins + maxs) / 2.0
    scale = 10.0 / float(np.max(maxs - mins))
    boat = (boat - center) * scale
    boat = transform(boat, angles=(0, 0, 0), position=(0, 0, 0))

    # Ландшафт уже создан в тех же мировых координатах — повторно не масштабируем.
    land, land_groups = load_obj_grouped("landscape.obj")

    colors = {
        "Airboat": (0.82, 0.62, 0.20),
        "Water": (0.20, 0.48, 0.68),
        "LeftBank": (0.30, 0.48, 0.22),
        "RightBank": (0.30, 0.48, 0.22),
        "Bush_1": (0.16, 0.36, 0.13),
        "Bush_2": (0.16, 0.36, 0.13),
        "Bush_3": (0.16, 0.36, 0.13),
        "Bush_4": (0.16, 0.36, 0.13),
    }

    world_triangles = np.concatenate((boat, land), axis=0)
    group_names = ["Airboat"] * len(boat) + land_groups
    triangle_colors = np.asarray([colors.get(g, (0.55, 0.55, 0.55)) for g in group_names])

    camera_position = np.array([22.0, 18.0, 27.0])
    camera_target = np.array([0.0, -0.5, 0.0])
    camera_triangles = camera_coordinates(world_triangles.reshape(-1, 3), camera_position, camera_target).reshape(-1, 3, 3)
    light_world = np.array([-7.0, 15.0, 9.0])
    light_camera = camera_coordinates(light_world.reshape(1, 3), camera_position, camera_target)[0]

    img = rasterize(camera_triangles, triangle_colors, 900, 650, light_camera,
                    pixels_per_unit=19)
    plt.figure(figsize=(11, 8))
    plt.imshow(img, origin="upper")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig("scene_preview.png", dpi=140, bbox_inches="tight", pad_inches=0)
    plt.show()

    print(f"Треугольников аэролодки: {len(boat)}")
    print(f"Треугольников ландшафта: {len(land)}")
    print("Сохранено изображение: scene_preview.png")


if __name__ == "__main__":
    main()
