# Thomaz Rassier, 261108988

import taichi as ti
import taichi.math as tm
from dataclasses import dataclass

@ti.dataclass
class Ray:
    origin: tm.vec3
    direction: tm.vec3
    time: float
    
@dataclass
class InspectionData:
    object_type: str
    object_id: int
    material_name: str
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    distance: float
    reflectivity: float
    transparency: float
    ior: float

@ti.func
def getRayDistance(ray: Ray, point: tm.vec3) -> float:
    return tm.length(point - ray.origin)

@ti.func
def getRayPoint(ray: Ray, t: float) -> tm.vec3:
    return ray.origin + ray.direction * t

@ti.func
def changeRayFrame(ray: Ray, M: tm.mat4) -> Ray:
    
    origin = tm.vec4(
        ray.origin.x,
        ray.origin.y,
        ray.origin.z,
        1.0
    )

    direction = tm.vec4(
        ray.direction.x,
        ray.direction.y,
        ray.direction.z,
        0.0
    )

    origin = M @ origin
    direction = M @ direction

    return Ray(origin.xyz, direction.xyz, ray.time)

@ti.dataclass
class Material:
    texture_id: int     # texture ID, -1 if no texture
    diffuse: tm.vec3    # kd diffuse coefficient, modulates texture if texture present
    specular: tm.vec3    # ks specular coefficient
    shininess: float    # specular exponent
    reflectivity: float
    
    transparency: float
    ior: float

@ti.dataclass
class Light:
    ltype: int       # type is either 0 for "directional" or 1 for "point"
    colour: tm.vec3   # colour and intensity of the light
    vector: tm.vec3    # position, or normalized direction towards light, depending on the light type
    attenuation: tm.vec3   # attenuation coeffs [quadratic, linear, constant] for point lights

    edge_u: tm.vec3
    edge_v: tm.vec3 

@ti.dataclass 
class Intersection: # All fields will be set to zero on creation, otherwise specified in this order on construction
    is_hit: bool
    t: float
    normal: tm.vec3
    position: tm.vec3
    mat: int
    texture_coords: tm.vec3  # could be 2D (first 2 coords) or 3d texture coordinates 
    object_type: int
    object_id: int

@ti.func
def changeIntersectFrame(intersect: Intersection, M: tm.mat4, M_inv: tm.mat4) -> Intersection:

    position = tm.vec4(
        intersect.position.x,
        intersect.position.y,
        intersect.position.z,
        1.0
    )

    position = M @ position

    normal = tm.vec4(
        intersect.normal.x,
        intersect.normal.y,
        intersect.normal.z,
        0.0
    )

    normal = M_inv.transpose() @ normal

    intersect.position = position.xyz
    intersect.normal = tm.normalize(normal.xyz)

    return intersect


@ti.func
def refractRay(D: tm.vec3, N: tm.vec3, ior: float) -> tm.vec3:

    normal = N
    eta = 1.0 / ior

    cos_theta = -D.dot(normal)

    # ray is exiting the material
    if cos_theta < 0.0:
        normal = -normal
        cos_theta = -cos_theta
        eta = ior

    cos_theta = min(1.0, max(0.0, cos_theta))

    # Snell's law discriminant
    k = 1.0 - eta**2 * (1.0 - cos_theta**2)

    direction = tm.vec3(0, 0, 0)

    if k < 0.0:
        # total internal reflection
        direction = D - 2.0 * D.dot(normal) * normal

    else:
        # refracted direction
        direction = (eta * D + (eta * cos_theta - tm.sqrt(k)) * normal)

    return tm.normalize(direction)