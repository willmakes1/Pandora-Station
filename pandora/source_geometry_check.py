"""Fixed, read-only evidence of supplied STL geometry in a saved Blender scene.

Names/custom properties are never accepted as proof. The matcher measures actual
triangles in millimetres, permitting rigid placement but no scaling or deformation.
It deliberately does not certify a complete fabric, connectivity or printability.
"""
from collections import defaultdict
import hashlib
from itertools import permutations, product
import math
from pathlib import Path, PurePosixPath
import re

import numpy as np

TOLERANCE_MM = 0.0001
LIMITS = (
    'Measured unchanged STL triangle geometry under rigid placement only, at the saved scene frame. '
    'A real cell used decoratively on a solid panel does not prove the panel is made from that cell. '
    'Coverage counts triangles, not functional fabric area. Edited, scaled, fused, remeshed or '
    'differently triangulated cells are not verified by this exact-reuse check. '
    'No proof of joints, spacing, overlap, strength, complete design fidelity or printability.'
)


def _ordered_faces(indices):
    rows = np.sort(indices, axis=1)
    return rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]


class RigidTriangleMatcher:
    """Permutation-independent triangle equality after a proper rigid alignment."""
    def __init__(self, triangles, tolerance=TOLERANCE_MM):
        self.source = np.asarray(triangles, dtype=np.float64)
        if (self.source.ndim != 3 or self.source.shape[1:] != (3, 3)
                or not len(self.source) or not np.isfinite(self.source).all()):
            raise ValueError('Source STL must contain finite triangles.')
        self.tolerance = tolerance
        self.source = self.source - self.source.mean(axis=(0, 1))
        self.points, inverse = np.unique(self.source.reshape(-1, 3), axis=0, return_inverse=True)
        self.faces = _ordered_faces(inverse.reshape(-1, 3))
        self.buckets = defaultdict(list)
        for index, point in enumerate(self.points):
            self.buckets[tuple(np.floor(point / tolerance).astype(np.int64))].append(index)
        area = np.linalg.norm(np.cross(self.source[:, 1]-self.source[:, 0],
                                       self.source[:, 2]-self.source[:, 0]), axis=1)
        self.anchor = self.source[int(np.argmax(area))]
        self.frame = self._frame(self.anchor)
        self.lengths = self._lengths(self.anchor[None])[0]
        self.radius = np.linalg.norm(self.anchor.mean(axis=0))

    @staticmethod
    def _lengths(triangles):
        return np.sort(np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2), axis=1)

    @staticmethod
    def _frame(triangle):
        first = triangle[1]-triangle[0]
        normal = np.cross(first, triangle[2]-triangle[0])
        if np.linalg.norm(first) <= 1e-12 or np.linalg.norm(normal) <= 1e-12:
            raise ValueError('Source STL needs a nondegenerate triangle.')
        first /= np.linalg.norm(first)
        normal /= np.linalg.norm(normal)
        return np.column_stack((first, np.cross(normal, first), normal))

    def matches(self, triangles):
        candidate = np.asarray(triangles, dtype=np.float64)
        if candidate.shape != self.source.shape or not np.isfinite(candidate).all():
            return False
        candidate = candidate - candidate.mean(axis=(0, 1))
        eligible = np.flatnonzero(
            np.all(np.abs(self._lengths(candidate)-self.lengths) <= self.tolerance*3, axis=1)
            & (np.abs(np.linalg.norm(candidate.mean(axis=1), axis=1)-self.radius) <= self.tolerance*3))
        points, inverse = np.unique(candidate.reshape(-1, 3), axis=0, return_inverse=True)
        # Duplicate STL corners are harmless; every face must still map exactly.
        for anchor_index in eligible:
            for order in permutations(range(3)):
                try:
                    rotation = self.frame @ self._frame(candidate[anchor_index, list(order)]).T
                except ValueError:
                    continue
                aligned = points @ rotation.T
                mapping = []
                for point in aligned:
                    bucket = np.floor(point/self.tolerance).astype(np.int64)
                    found = None
                    for shift in product((-1, 0, 1), repeat=3):
                        for index in self.buckets.get(tuple(bucket+shift), ()):
                            if np.linalg.norm(self.points[index]-point) <= self.tolerance:
                                found = index
                                break
                        if found is not None:
                            break
                    if found is None:
                        break
                    mapping.append(found)
                if len(mapping) == len(points):
                    faces = _ordered_faces(np.asarray(mapping)[inverse].reshape(-1, 3))
                    if np.array_equal(faces, self.faces):
                        return True
        return False


def _mesh_parts(obj, unit_mm):
    """Actual evaluated triangles and index-connected components; no authored metadata."""
    import bpy
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        points = np.asarray([list(evaluated.matrix_world @ v.co) for v in mesh.vertices], dtype=np.float64)
        triangles = np.asarray([list(face.vertices) for face in mesh.loop_triangles], dtype=np.int64)
        if not len(triangles):
            return np.empty((0, 3, 3)), []
        parent = list(range(len(points)))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for triangle in triangles:
            a, b, c = (find(int(i)) for i in triangle)
            parent[b] = a
            parent[c] = a
        groups = defaultdict(list)
        for i, triangle in enumerate(triangles):
            groups[find(int(triangle[0]))].append(i)
        actual = points[triangles] * unit_mm
        return actual, list(groups.values())
    finally:
        evaluated.to_mesh_clear()


def inspect_source_geometry(request, objects, scene_sha256, data_root):
    import bpy
    value = request['source_path']
    expected = request['source_sha256']
    if (not isinstance(value, str) or PurePosixPath(value).is_absolute() or '\\' in value or ':' in value
            or any(part in {'', '.', '..'} for part in value.split('/')) or not value.lower().endswith('.stl')
            or re.fullmatch('[0-9a-f]{64}', expected or '') is None):
        raise ValueError('Source geometry requires a relative /data STL path and its SHA256.')
    root = Path(data_root).resolve()
    source = (root/value).resolve()
    if not source.is_relative_to(root) or not source.is_file():
        raise ValueError('Source STL is missing or escapes /data.')
    def digest():
        with source.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest() != expected:
        raise ValueError('Source STL hash changed; inspect the supplied asset before checking reuse.')
    scene_objects = [obj for obj in objects if obj.type == 'MESH']
    unit_mm = float(bpy.context.scene.unit_settings.scale_length)*1000.0
    if not math.isfinite(unit_mm) or unit_mm <= 0:
        raise ValueError('Scene units must define a finite positive physical scale.')
    before = set(bpy.data.objects)
    try:
        bpy.ops.wm.stl_import(filepath=str(source), global_scale=1.0, use_scene_unit=False)
        imported = [obj for obj in bpy.data.objects if obj not in before and obj.type == 'MESH']
        source_triangles = np.concatenate([_mesh_parts(obj, 1.0)[0] for obj in imported])
        matcher = RigidTriangleMatcher(source_triangles)
    finally:
        for obj in list(bpy.data.objects):
            if obj not in before:
                bpy.data.objects.remove(obj, do_unlink=True)
    matched, unmatched = [], []
    total_triangles = matched_triangles = matched_cells = visible_matches = 0
    for obj in scene_objects:
        actual, groups = _mesh_parts(obj, unit_mm)
        total_triangles += len(actual)
        count = covered = 0
        if matcher.matches(actual):
            count, covered = 1, len(actual)
        elif len(groups) > 1:
            for indices in groups:
                if matcher.matches(actual[indices]):
                    count += 1
                    covered += len(indices)
        visible = not obj.hide_render and obj.visible_get()
        if count:
            matched.append({'name': obj.name, 'matched_cells': count, 'matched_triangles': covered,
                            'visible': visible, 'total_triangles': len(actual)})
            matched_cells += count
            matched_triangles += covered
            visible_matches += count if visible else 0
        if covered != len(actual) or not len(actual):
            unmatched.append({'name': obj.name, 'unmatched_triangles': len(actual)-covered,
                              'reason': 'No unchanged rigid source match; added/modified/scaled/remeshed geometry is not verified.'})
    if digest() != expected:
        raise ValueError('Source STL changed during the check.')
    return {'source': 'pandora.source_geometry_check', 'source_path': value, 'source_sha256': expected,
        'scene_path': request['path'], 'scene_sha256': scene_sha256, 'passed': visible_matches > 0,
        'status': 'source_reuse_observed' if visible_matches else 'source_reuse_not_verified',
        'matched_cells': matched_cells, 'visible_matched_cells': visible_matches,
        'total_mesh_objects': len(scene_objects), 'checked_all_mesh_objects': True,
        'matched_objects': matched[:100], 'matched_objects_omitted': max(0, len(matched)-100),
        'unmatched_geometry': unmatched[:100], 'unmatched_objects_omitted': max(0, len(unmatched)-100),
        'coverage': {'matched_triangle_count': matched_triangles, 'total_triangle_count': total_triangles,
                     'triangle_fraction': matched_triangles/total_triangles if total_triangles else 0},
        'source_triangles': len(source_triangles), 'tolerance_mm': TOLERANCE_MM,
        'scene_unit_scale_meters': unit_mm/1000, 'metadata_used_as_proof': False,
        'complete_design_fidelity_verified': False, 'physical_print_verified': False, 'limits': LIMITS}
