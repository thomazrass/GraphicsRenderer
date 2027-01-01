import taichi as ti

@ti.data_oriented
class RenderSettings:

    def __init__(self):

        self.shadows = ti.field(dtype=ti.i32, shape=())
        self.reflections = ti.field(dtype=ti.i32, shape=())
        self.refraction = ti.field(dtype=ti.i32, shape=())

        self.shadows[None] = 1
        self.reflections[None] = 1
        self.refraction[None] = 1