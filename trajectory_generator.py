"""Генерация временной сетки движения аэролодки, камеры и источника света."""
import json
import math
from pathlib import Path


def normalize(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v) if n else (0.0, 0.0, 0.0)


def make_sample(t, duration=12.0):
    u = t / duration

    # Траектория центра аэролодки: движение вдоль X с небольшим отклонением по Z.
    x = -7.0 + 14.0 * u
    z = 1.5 * math.sin(2.0 * math.pi * u)
    boat_position = (x, 0.0, z)

    # Направление движения и поворот вокруг вертикальной оси Y.
    dz_dx = (1.5 * 2.0 * math.pi / 14.0) * math.cos(2.0 * math.pi * u)
    boat_yaw = math.degrees(math.atan2(-dz_dx, 1.0))
    boat_angles = (0.0, boat_yaw, 0.0)  # X, Y, Z

    # Камера слегка обходит сцену, одновременно удерживая лодку в кадре.
    orbit = math.radians(-8.0 + 16.0 * u)
    offset = (24.0 * math.cos(orbit), 17.0, 29.0 * math.sin(orbit) + 22.0)
    camera_position = tuple(boat_position[i] + offset[i] for i in range(3))
    camera_target = (x * 0.55, -0.35, z * 0.55)
    view_direction = normalize(tuple(camera_target[i] - camera_position[i] for i in range(3)))

    # Углы направления взгляда: азимут (Y), угол места (X), крен (Z).
    view_yaw = math.degrees(math.atan2(view_direction[0], view_direction[2]))
    view_pitch = math.degrees(math.atan2(
        view_direction[1], math.sqrt(view_direction[0] ** 2 + view_direction[2] ** 2)
    ))
    view_angles = (view_pitch, view_yaw, 0.0)

    # Источник света движется по плавной дуге над водоёмом.
    light_position = (
        2.0 + 8.0 * math.cos(2.0 * math.pi * u),
        12.0 + 1.5 * math.sin(2.0 * math.pi * u),
        7.0 * math.sin(2.0 * math.pi * u),
    )

    return {
        "time": round(t, 3),
        "boat": {
            "center": [round(v, 4) for v in boat_position],
            "rotation_deg_xyz": [round(v, 4) for v in boat_angles],
        },
        "light": {"position": [round(v, 4) for v in light_position]},
        "observer": {
            "position": [round(v, 4) for v in camera_position],
            "view_direction": [round(v, 6) for v in view_direction],
            "view_angles_deg_pitch_yaw_roll": [round(v, 4) for v in view_angles],
            "target": [round(v, 4) for v in camera_target],
        },
    }


def main():
    duration = 12.0
    step = 0.5
    samples = [make_sample(i * step, duration) for i in range(round(duration / step) + 1)]
    data = {
        "title": "Движение аэролодки по водоёму",
        "duration_seconds": duration,
        "time_step_seconds": step,
        "sample_count": len(samples),
        "coordinate_system": "right-handed; X and Z — горизонтальная плоскость, Y — vertical",
        "angle_order": "rotation_deg_xyz = X, Y, Z; observer angles = pitch, yaw, roll",
        "samples": samples,
    }
    Path("trajectory.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранено trajectory.json: {len(samples)} отсчётов, шаг {step} с.")


if __name__ == "__main__":
    main()
