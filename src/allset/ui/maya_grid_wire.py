# SPDX-License-Identifier: GPL-3.0-or-later
"""The Maya grid in Wireframe views: behind the wires, seen through the faces (Maya's wireframe has no faces).

A wireframe view draws no face colour but still fills their depth, so a depth-tested grid is hidden behind every
mesh. Drawing it without the depth test would paint it over the wires instead (an edge lying on a grid line would
vanish), and the depth can't tell a face from its wire. So the lines go into an off-screen buffer first and that is
subtracted from the view once: where nothing is drawn the pixel gets exactly the line colour, a wire keeps its colour
(a shade darker where a line runs under it), and crossing lines don't darken twice. Lines lighter than the background
(black background) are added the same way.
"""

_buffers = {}           # (width, height) -> GPUOffScreen
MAX_BUFFERS = 8         # a four view layout has four sizes; resizing leaves old ones behind


def _srgb(c):
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def background_rgb(context):
    """The view's background in display values (a gradient: its upper colour)."""
    shading = context.space_data.shading
    if shading.background_type == 'VIEWPORT':
        return tuple(_srgb(c) for c in shading.background_color)
    if shading.background_type == 'WORLD' and context.scene.world is not None:
        return tuple(_srgb(c) for c in context.scene.world.color)
    return tuple(context.preferences.themes[0].view_3d.space.gradients.high_gradient)[:3]


def differences(background, colour):
    """(what to subtract, what to add) to turn ``background`` into ``colour``, both without negative parts.

    The view blends in linear light and its builtin shaders convert what they are given, so the amounts are taken
    between the linear values and handed over in display values again."""
    pairs = [(_linear(b), _linear(c)) for b, c in zip(background, colour)]
    return (tuple(_srgb(max(0.0, b - c)) for b, c in pairs),
            tuple(_srgb(max(0.0, c - b)) for b, c in pairs))


def _buffer(width, height):
    """(texture, framebuffer) of a region's size. Not a GPUOffScreen: creating one inside a draw leaves another
    framebuffer bound, and the rest of that redraw (the manipulator, other overlays) is lost."""
    buffer = _buffers.get((width, height))
    if buffer is None:
        import gpu
        if len(_buffers) >= MAX_BUFFERS:
            free()
        texture = gpu.types.GPUTexture((width, height), format='RGBA8')
        buffer = _buffers[(width, height)] = (texture, gpu.types.GPUFrameBuffer(color_slots=texture))
    return buffer


def free():
    _buffers.clear()


def draw_behind_wires(context, lines, draw_lines):
    """Blend the grid into a wireframe view. ``lines``: {kind: (width px, display rgb)} as ``maya_grid.styles``;
    ``draw_lines`` draws such a dict with the view's matrices."""
    import gpu
    from gpu_extras.batch import batch_for_shader
    from mathutils import Matrix

    region = context.region
    width, height = region.width, region.height
    background = background_rgb(context)
    split = {kind: differences(background, colour) for kind, (_w, colour) in lines.items()}
    texture, framebuffer = _buffer(width, height)
    shader = gpu.shader.from_builtin('IMAGE')
    quad = batch_for_shader(shader, 'TRI_FAN', {"pos": ((0, 0), (width, 0), (width, height), (0, height)),
                                                "texCoord": ((0, 0), (1, 0), (1, 1), (0, 1))})
    pixels = Matrix(((2 / width, 0, 0, -1), (0, 2 / height, 0, -1), (0, 0, -1, 0), (0, 0, 0, 1)))
    gpu.state.depth_test_set('NONE')
    for part, blend in ((0, 'SUBTRACT'), (1, 'ADDITIVE_PREMULT')):
        wanted = {kind: (lines[kind][0], split[kind][part]) for kind in lines if any(split[kind][part])}
        if not wanted:
            continue
        with framebuffer.bind():
            framebuffer.clear(color=(0.0, 0.0, 0.0, 0.0))
            gpu.state.blend_set('NONE')
            draw_lines(wanted, 0.0)             # alpha 0: the view's own alpha (the wires) stays as it is
        with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            gpu.matrix.load_matrix(Matrix.Identity(4))
            gpu.matrix.load_projection_matrix(pixels)
            gpu.state.blend_set(blend)
            shader.bind()
            shader.uniform_sampler("image", texture)
            quad.draw(shader)
    gpu.state.blend_set('NONE')
