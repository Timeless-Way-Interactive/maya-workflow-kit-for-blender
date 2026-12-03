"""The Maya grid in a Wireframe view (ui/maya_grid_wire.py): seen through a mesh's faces, and behind its wires, so an
edge lying on a grid line stays visible. A front view of a 4-unit cube whose edges lie on grid lines; pixels are read
from screenshots."""

import os
import sys
from importlib import import_module

import bpy
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import MODULE, check, load_maya_layout, run, screenshot, setup, step, view3d, win  # noqa: E402

SHOTS = os.environ.get("ALLSET_GUI_SHOTS", "")
C = {"n": 0}


def mod(name):
    return import_module(f"{MODULE}.{name}")


def redraw():
    for a in win().screen.areas:
        a.tag_redraw()
    bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=2)


def grab():
    C["n"] += 1
    path = os.path.join(SHOTS or bpy.app.tempdir, f"gui_wireframe_grid_{C['n']}.png")
    redraw()
    screenshot(path)
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return (a.reshape(h, w, 4)[:, :, :3] * 255).round().astype(int)


def strip(img, x, z, across):
    """The 5 pixels across the line at world (x, z) grid units of the front view."""
    area, region = view3d()
    u = C["unit"]
    p = location_3d_to_region_2d(region, area.spaces.active.region_3d, (x * u, 0.0, z * u))
    px, py = region.x + int(p.x), region.y + int(p.y)
    return img[py, px - 2:px + 3] if across == "x" else img[py - 2:py + 3, px]


def samples(img):
    return {
        "outside": strip(img, 5, 0.5, "x"),         # a grid line, no mesh
        "inside": strip(img, 1, 0.5, "x"),          # a grid line behind the cube's face
        "crossing_lines": strip(img, 1, 1.0, "x"),  # where two grid lines cross, behind the face
        "edge": strip(img, 2, 0.5, "x"),            # a cube edge lying along a grid line
        "edge_crossed": strip(img, 1, 2, "z"),      # a cube edge a grid line runs under
    }


def grid_pixels(pixels, colour):
    return int((np.abs(pixels - colour).max(axis=1) <= 2).sum())


def wire_pixels(pixels):
    """Selected wires: clearly coloured, unlike the grey grid and background."""
    return int(((pixels.max(axis=1) - pixels.min(axis=1)) > 40).sum())


@step
def s_setup():
    setup()
    load_maya_layout()
    bpy.context.preferences.view.smooth_view = 0


@step
def s_scene():
    C["unit"] = mod("operators.units").cm_unit(bpy.context.scene)
    area, region = view3d()
    with bpy.context.temp_override(window=win(), area=area, region=region):
        for ob in list(bpy.data.objects):
            if ob.type == 'MESH':
                bpy.data.objects.remove(ob)
        bpy.ops.mesh.primitive_cube_add(size=4 * C["unit"])
        bpy.ops.view3d.view_axis(type='FRONT')
    space = area.spaces.active
    space.region_3d.view_location = (0, 0, 0)
    space.region_3d.view_distance = 14 * C["unit"] * space.lens / 36.0
    space.shading.type = 'WIREFRAME'
    C["line"] = np.array([round(c * 255) for c in mod("ui.maya_grid").settings()["line_color"]])


@step
def s_wireframe():
    s = samples(grab())
    line = C["line"]
    check("a grid line shows outside the mesh", grid_pixels(s["outside"], line) >= 1)
    check(f"the grid shows through the faces ({s['inside'].tolist()})", grid_pixels(s["inside"], line) >= 1)
    check(f"crossing lines are not darker ({s['crossing_lines'].min()} >= {line.min()})",
          s["crossing_lines"].min() >= line.min() - 2)
    check(f"an edge on a grid line stays visible ({s['edge'].tolist()})", wire_pixels(s["edge"]) >= 1)
    check(f"an edge crossing a grid line stays visible ({s['edge_crossed'].tolist()})",
          wire_pixels(s["edge_crossed"]) >= 1)


@step
def s_black_background():
    shading = view3d()[0].spaces.active.shading
    shading.background_type = 'VIEWPORT'
    shading.background_color = (0.0, 0.0, 0.0)


@step
def s_black_background_check():
    s = samples(grab())
    check(f"lines lighter than the background show through too ({s['inside'].tolist()})",
          grid_pixels(s["inside"], C["line"]) >= 1)


@step
def s_solid():
    shading = view3d()[0].spaces.active.shading
    shading.background_color = (0.1, 0.1, 0.1)
    shading.type = 'SOLID'


@step
def s_solid_check():
    s = samples(grab())
    check("in a shaded view the mesh still hides the grid", grid_pixels(s["inside"], C["line"]) == 0)


run(interval=0.5)
