
"""Покадровая отрисовка OBJ-сцены по данным trajectory.json и сборка GIF."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from PIL import Image

from scene_renderer import load_obj_grouped, transform, camera_coordinates, rasterize


def load_scene():
    boat, _ = load_obj_grouped("airboat.obj", "Airboat")
    points = boat.reshape(-1, 3)
    mins, maxs = points.min(axis=0), points.max(axis=0)
    center = (mins + maxs) / 2.0
    scale = 10.0 / float(np.max(maxs - mins))
    boat = (boat - center) * scale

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
    world_static = land
    land_colors = np.asarray([colors.get(g, (0.55, 0.55, 0.55)) for g in land_groups])
    boat_colors = np.tile(np.asarray(colors["Airboat"]), (len(boat), 1))
    return boat, world_static, boat_colors, land_colors


def render_frame(sample, boat_base, land, boat_colors, land_colors, width=720, height=520):
    boat_info = sample["boat"]
    boat_world = transform(
        boat_base,
        angles=tuple(boat_info["rotation_deg_xyz"]),
        position=tuple(boat_info["center"]),
    )
    world_triangles = np.concatenate((boat_world, land), axis=0)
    triangle_colors = np.concatenate((boat_colors, land_colors), axis=0)

    observer = sample["observer"]
    camera_position = np.asarray(observer["position"], dtype=float)
    camera_target = np.asarray(observer["target"], dtype=float)
    camera_triangles = camera_coordinates(
        world_triangles.reshape(-1, 3), camera_position, camera_target
    ).reshape(-1, 3, 3)

    light_world = np.asarray(sample["light"]["position"], dtype=float)
    light_camera = camera_coordinates(
        light_world.reshape(1, 3), camera_position, camera_target
    )[0]

    # Слегка уменьшаем масштаб, чтобы берега оставались в кадре при движении камеры.
    img = rasterize(
        camera_triangles, triangle_colors, width, height, light_camera,
        ambient=0.30, light_intensity=0.70, pixels_per_unit=15.0,
    )
    return Image.fromarray(np.uint8(np.clip(img, 0, 1) * 255), mode="RGB")


def main():
    trajectory = json.loads(Path("trajectory.json").read_text(encoding="utf-8"))
    boat, land, boat_colors, land_colors = load_scene()
    frames = []
    for i, sample in enumerate(trajectory["samples"]):
        frame = render_frame(sample, boat, land, boat_colors, land_colors)
        frames.append(frame)
        print(f"Кадр {i + 1}/{len(trajectory['samples'])}")

    frames[0].save(
        "airboat_animation.gif",
        save_all=True,
        append_images=frames[1:],
        duration=480,
        loop=0,
        optimize=False,
    )
    frames[len(frames) // 2].save("animation_preview.png")
    print("Сохранено: airboat_animation.gif и animation_preview.png")


if __name__ == "__main__":
    main()
