#!/usr/bin/env python3
"""Generate worlds/arena.world (Gazebo SDF) from config/arena.yaml.

Usage: python3 scripts/gen_world.py [config.yaml] [output.world]
"""
import os
import sys
import yaml

COLORS = {
    "red": (0.9, 0.1, 0.1),
    "blue": (0.1, 0.2, 0.9),
    "green": (0.1, 0.7, 0.2),
    "yellow": (0.95, 0.85, 0.1),
}


def material(rgb):
    r, g, b = rgb
    return (f"<material><ambient>{r} {g} {b} 1</ambient>"
            f"<diffuse>{r} {g} {b} 1</diffuse></material>")


def static_model(name, x, y, z, geometry, rgb, mass=None, size_for_inertia=None):
    """Static model, or a dynamic one when mass is given (cubes must be liftable)."""
    static = "false" if mass else "true"
    inertial = ""
    if mass:
        i = mass * size_for_inertia ** 2 / 6.0
        inertial = (f"<inertial><mass>{mass}</mass><inertia><ixx>{i}</ixx><iyy>{i}</iyy>"
                    f"<izz>{i}</izz></inertia></inertial>")
    friction = ("<surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>"
                if mass else "")
    return f"""
    <model name="{name}">
      <static>{static}</static>
      <pose>{x} {y} {z} 0 0 0</pose>
      <link name="link">
        {inertial}
        <collision name="c"><geometry>{geometry}</geometry>{friction}</collision>
        <visual name="v"><geometry>{geometry}</geometry>{material(rgb)}</visual>
      </link>
    </model>"""


def box(sx, sy, sz):
    return f"<box><size>{sx} {sy} {sz}</size></box>"


def cyl(r, h):
    return f"<cylinder><radius>{r}</radius><length>{h}</length></cylinder>"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "config", "arena.yaml")
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "worlds", "arena.world")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    a = cfg["arena"]
    hx, d = a["half_width_x"], a["depth_per_side"]
    wy, wh, wt = a["wall_y"], a["wall_height"], a["wall_thickness"]
    cs = cfg["cube_size"]

    parts = []
    # Wall: continuous, no opening.
    parts.append(static_model("center_wall", 0, wy, wh / 2, box(2 * hx, wt, wh), (0.6, 0.6, 0.6)))
    # Outer boundary walls (taller so robots/cubes stay inside, same thickness as center wall).
    bh, bt = 0.25, wt
    parts.append(static_model("bound_n", 0, wy + d, bh / 2, box(2 * hx, bt, bh), (0.3, 0.3, 0.3)))
    parts.append(static_model("bound_s", 0, wy - d, bh / 2, box(2 * hx, bt, bh), (0.3, 0.3, 0.3)))
    parts.append(static_model("bound_e", hx, wy, bh / 2, box(bt, 2 * d, bh), (0.3, 0.3, 0.3)))
    parts.append(static_model("bound_w", -hx, wy, bh / 2, box(bt, 2 * d, bh), (0.3, 0.3, 0.3)))

    for o in cfg["obstacles"]:
        h = o["height"]
        if o["shape"] == "box":
            g = box(o["size"][0], o["size"][1], h)
        else:
            g = cyl(o["size"][0], h)
        parts.append(static_model(o["name"], o["x"], o["y"], h / 2, g, (0.5, 0.35, 0.2)))

    for c in cfg["cubes"]:
        parts.append(static_model(c["name"], c["x"], c["y"], cs / 2, box(cs, cs, cs),
                                  COLORS[c["color"]], mass=0.015, size_for_inertia=cs))

    world = f"""<?xml version="1.0"?>
<sdf version="1.6">
  <world name="limo_cup_arena">
    <include><uri>model://sun</uri></include>
    <include><uri>model://ground_plane</uri></include>
    <physics type="ode"><max_step_size>0.002</max_step_size><real_time_update_rate>500</real_time_update_rate></physics>
{''.join(parts)}
  </world>
</sdf>
"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(world)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
