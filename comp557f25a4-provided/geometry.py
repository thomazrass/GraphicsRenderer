# Thomaz Rassier, 261108988

from helperclasses import Ray, Intersection, Material, changeRayFrame, getRayPoint, changeIntersectFrame

import taichi as ti
import taichi.math as tm

EPSILON = 10 ** (-5)

#
######### SPHERE #########
#

@ti.dataclass
class Sphere:
    material_id: int
    radius: float
    M: tm.mat4
    M_inv: tm.mat4
    velocity: tm.vec3

@ti.func
def intersectSphere(sphere: Sphere, ray: Ray, t_min: float, t_max: float) -> Intersection:
    ''' Ray-sphere intersection  
    Args:
        sphere (Sphere): sphere to intersect with
        ray (Ray): ray in world space
        t_min (float): minimum t value for valid intersection
        t_max (float): maximum t value for valid intersection
    Returns:
        Intersection: intersection data (is_hit, t, normal, point, material)
        
        Note, nominally the intersection will be computed with the sphere
        at the origin with the specified radius.  For a sphere away from 
        the origin, the M and M_inv members of the Sphere class must be used to 
        transform the ray into the sphere's local frame for intersection, and
        likewise used to transform the resulting intersection data back to world space.
    '''

    hit = Intersection() # creates an intersection object. default is no intersection (is_hit = False)
    
    # calculate sphere DISPLACEMENT at the rays exposure time. Only useful if sphere is moving in scene
    displacement = sphere.velocity * ray.time

    # move ray in the opposite direction
    shifted_ray = Ray(
        ray.origin - displacement,
        ray.direction,
        ray.time
    )

    # local coordinates
    local_ray = changeRayFrame(shifted_ray, sphere.M_inv)
    origin = local_ray.origin
    direction = local_ray.direction

    # quadratic equation coefficients
    a = direction.dot(direction)
    b = 2.0 * origin.dot(direction)
    c = origin.dot(origin) - sphere.radius ** 2
    discriminant = b * b - 4.0 * a * c

    # check ray intersection
    if discriminant >= 0.0: # if discriminant is negative, no hit

        sqrt_discriminant = tm.sqrt(discriminant)
        t1 = (-b - sqrt_discriminant) / (2.0 * a)
        t2 = (-b + sqrt_discriminant) / (2.0 * a)

        t = t1

        if t <= t_min or t >= t_max:
            t = t2

        if t > t_min and t < t_max:

            hit.is_hit = True
            hit.t = t

            hit.position = getRayPoint(local_ray, t)
            hit.normal = tm.normalize(hit.position)
            hit.mat = sphere.material_id

            # world space
            hit = changeIntersectFrame(hit, sphere.M, sphere.M_inv)
            hit.position = getRayPoint(ray, t)

    return hit

#
######### PLANE #########
#

@ti.dataclass
class Plane:
    material_id: int    
    normal: tm.vec3         # only plane normal (goes through origin in local space)
    M: tm.mat4              # transformation matrix to world space  
    M_inv: tm.mat4          # inverse transformation matrix to local space  

@ti.func
def intersectPlane(plane: Plane, ray: Ray, t_min: float, t_max: float) -> Intersection:
    ''' Ray-plane intersection
    Args:
        plane (Plane): plane to intersect with
        ray (Ray): ray in world space
        t_min (float): minimum t value for valid intersection
        t_max (float): maximum t value for valid intersection
    Returns:
        Intersection: intersection data (is_hit, t, normal, point, material)
        
        Note, nominally the intersection will be computed with the plane
        at the origin with the specified normal.  For a plane away from 
        the origin, the M and M_inv members of the Plane class must be used to 
        transform the ray into the plane's local frame for intersection, and
        likewise used to transform the resulting intersection data back to world space.

        Note, the plane can have two materials (when two_materials is true) which
        are applied in a checkerboard pattern in the plane's local XZ plane.
    '''

    hit = Intersection() # default is no intersection (is_hit = False) (same as with sphere)

    local_ray = changeRayFrame(ray, plane.M_inv)
    denominator = plane.normal.dot(local_ray.direction)

    # check if ray is parallel. If parallel, no hit
    if abs(denominator) > EPSILON:

        # intersection parameter
        t = -plane.normal.dot(local_ray.origin) / denominator
        
        if t > t_min and t < t_max:

            hit.is_hit = True
            hit.t = t

            hit.position = getRayPoint(local_ray, t)
            hit.normal = tm.normalize(plane.normal)

            hit.mat = plane.material_id

            # local X and Z
            hit.texture_coords = tm.vec3(
                hit.position.x,
                hit.position.z,
                0.0
            )

            # world space
            hit = changeIntersectFrame(hit, plane.M, plane.M_inv)

    return hit

#
######### AABox #########
#

@ti.dataclass
class AABox:
    material_id: int
    minpos: tm.vec3     # lower left corner
    maxpos: tm.vec3     # upper right corner
    M: tm.mat4
    M_inv: tm.mat4

@ti.func
def intersectAABox(aabox: AABox, ray: Ray, t_min: float, t_max: float) -> Intersection:
    
    hit = Intersection() # default is no intersection (is_hit = False)

    # local space
    local_ray = changeRayFrame(ray, aabox.M_inv)
    origin = local_ray.origin
    direction = local_ray.direction

    # intersection interval
    t_enter = -float('inf')
    t_exit = float('inf')
    enter_normal = tm.vec3(0, 0, 0)
    exit_normal = tm.vec3(0, 0, 0)

    valid = True

    # loop through axes
    for axis in ti.static(range(3)):

        if direction[axis] == 0.0:
            if (origin[axis] < aabox.minpos[axis] or origin[axis] > aabox.maxpos[axis]):
                valid = False

        else:

            # calculate intersection
            t1 = (aabox.minpos[axis] - origin[axis]) / direction[axis]
            t2 = (aabox.maxpos[axis] - origin[axis]) / direction[axis]

            # Normals of the two faces
            normal1 = tm.vec3(0, 0, 0)
            normal2 = tm.vec3(0, 0, 0)

            normal1[axis] = -1.0
            normal2[axis] = 1.0

            # ensure t1 is near and t2 is far
            if t1 > t2:

                temp = t1
                t1 = t2
                t2 = temp

                temp_normal = normal1
                normal1 = normal2
                normal2 = temp_normal

            if t1 > t_enter:
                t_enter = t1
                enter_normal = normal1

            if t2 < t_exit:
                t_exit = t2
                exit_normal = normal2

    # check if all slabs overlap
    if valid and t_enter <= t_exit:

        t = t_enter
        normal = enter_normal

        if t <= t_min:
            t = t_exit
            normal = exit_normal

        if t > t_min and t < t_max:

            hit.is_hit = True
            hit.t = t
            hit.position = getRayPoint(local_ray, t)
            hit.normal = normal
            hit.mat = aabox.material_id

            # world space
            hit = changeIntersectFrame(hit, aabox.M, aabox.M_inv)

    return hit

#
######### MESH #########
#

@ti.dataclass
class Mesh:
    material_id: int
    faces_ids_start: ti.i32  # index of the first face in the global face array
    faces_ids_count: ti.i32  # number of faces in this mesh
    M: tm.mat4
    M_inv: tm.mat4
    
    minpos: tm.vec3
    maxpos: tm.vec3

# helper used in intersectMesh
@ti.func
def intersectsBounds(ray: Ray, minpos: tm.vec3, maxpos: tm.vec3, t_min: float, t_max: float) -> bool:

    t_enter = t_min
    t_exit = t_max
    valid = True

    for axis in ti.static(range(3)):

        origin = ray.origin[axis]
        direction = ray.direction[axis]

        # handle parallel rays
        if direction == 0.0:

            if origin < minpos[axis] or origin > maxpos[axis]:
                valid = False

        else:

            # calculate intersections with slab boundaries
            t1 = (minpos[axis] - origin) / direction
            t2 = (maxpos[axis] - origin) / direction

            t_near = min(t1, t2)
            t_far = max(t1, t2)
            t_enter = max(t_enter, t_near)
            t_exit = min(t_exit, t_far)

    return valid and t_enter <= t_exit

@ti.func
def intersectMesh(mesh: Mesh,                  # data for this mesh (start face and number of faces, etc.)
                  meshes_verts: ti.template(), # all vertices (for all meshes)
                  meshes_faces: ti.template(), # all faces (for all meshes)
                  ray: Ray,
                  t_min: float,
                  t_max: float
                    ) -> Intersection:
    
    out_intersect = Intersection() # default is no intersection (is_hit = False)

    # local space
    local_ray = changeRayFrame(ray, mesh.M_inv)
    origin = local_ray.origin
    direction = local_ray.direction
    closest_t = t_max

    # bounding box acceleration
    if intersectsBounds(local_ray, mesh.minpos, mesh.maxpos, t_min, t_max):

        # only test triangles if bounding box is hit
        ti.loop_config(serialize=True)
        for i in range(mesh.faces_ids_start, mesh.faces_ids_start + mesh.faces_ids_count):

            face = meshes_faces[i]

            v0 = meshes_verts[face[0]]
            v1 = meshes_verts[face[1]]
            v2 = meshes_verts[face[2]]

            edge1 = v1 - v0
            edge2 = v2 - v0

            pvec = direction.cross(edge2)
            det = edge1.dot(pvec)

            # det == 0: the ray is parallel to the triangle
            if abs(det) > EPSILON:

                inv_det = 1.0 / det

                tvec = origin - v0
                u = tvec.dot(pvec) * inv_det

                if u >= 0.0 and u <= 1.0:

                    qvec = tvec.cross(edge1)
                    v = direction.dot(qvec) * inv_det

                    if v >= 0.0 and u + v <= 1.0:

                        t = edge2.dot(qvec) * inv_det

                        if t > t_min and t < closest_t:

                            closest_t = t

                            out_intersect.is_hit = True
                            out_intersect.t = t

                            out_intersect.position = getRayPoint(
                                local_ray, t
                            )

                            out_intersect.normal = tm.normalize(
                                edge1.cross(edge2)
                            )

                            out_intersect.mat = mesh.material_id

    # world space
    if out_intersect.is_hit:
        out_intersect = changeIntersectFrame( out_intersect, mesh.M, mesh.M_inv)

    return out_intersect
