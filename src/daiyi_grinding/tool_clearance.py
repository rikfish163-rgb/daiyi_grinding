"""Swept clearance for rigid proxy assemblies against a fixed scene.

Positions and clearances use millimetres. The optional python-fcl binding
supplies narrow-phase queries without loading a robot or a MuJoCo model.
"""

from dataclasses import dataclass
from itertools import product
from math import ceil, isfinite

import numpy as np
from scipy.spatial.transform import Rotation

MOTION_GAP_MM = 8.0
EC06_PRECONTACT_MM = 40.0
SURFACE_STEP_MM = 0.5
DISTANCE_TOL_MM = 1e-5
DISTANCE_ALLOWANCE_MM = 0.001
AXIS_X = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


@dataclass(frozen=True)
class Pose:
    """A rigid assembly origin and a rotation vector in scene axes."""

    xyz_mm: tuple[float, float, float]
    rotvec_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        for name in ("xyz_mm", "rotvec_rad"):
            values = tuple(map(float, getattr(self, name)))
            if len(values) != 3 or not all(map(isfinite, values)):
                raise ValueError(f"Pose {name} needs three finite components")
            object.__setattr__(self, name, values)


@dataclass(frozen=True)
class Solid:
    """One box or cylinder with sizes and centre in millimetres."""

    name: str
    kind: str
    centre_mm: tuple[float, float, float]
    half_size_mm: tuple[float, ...]
    axis_x: bool = False

    def __post_init__(self):
        centre = tuple(map(float, self.centre_mm))
        size = tuple(map(float, self.half_size_mm))
        if len(centre) != 3 or not all(map(isfinite, centre)):
            raise ValueError("Solid centre needs three finite coordinates")
        if len(size) != {"box": 3, "cylinder": 2}.get(self.kind) or any(
            not isfinite(v) or v <= 0 for v in size
        ):
            raise ValueError(
                "A box or cylinder needs finite, positive half sizes"
            )
        object.__setattr__(self, "centre_mm", centre)
        object.__setattr__(self, "half_size_mm", size)

    @classmethod
    def box(cls, name, lower, upper):
        lower, upper = np.asarray(lower), np.asarray(upper)
        return cls(
            name, "box", tuple((upper + lower) / 2), tuple((upper - lower) / 2)
        )

    @classmethod
    def cylinder(cls, name, centre, radius, length, *, axis_x=True):
        return cls(name, "cylinder", centre, (radius, length / 2), axis_x)

    @property
    def orientation(self):
        return AXIS_X if self.axis_x else np.eye(3)

    def collision_object(self, fcl):
        if self.kind == "box":
            primitive = fcl.Box(*(2 * v for v in self.half_size_mm))
        else:
            radius, half_length = self.half_size_mm
            primitive = fcl.Cylinder(radius, 2 * half_length)
        return fcl.CollisionObject(
            primitive,
            fcl.Transform(self.orientation, np.asarray(self.centre_mm)),
        )

    def axis_extent_mm(self, orientation):
        if self.kind == "box":
            return np.abs(orientation) @ self.half_size_mm
        radius, half_length = self.half_size_mm
        axis = np.abs(orientation[:, 2])
        return radius * np.sqrt(np.maximum(0, 1 - axis**2)) + half_length * axis


class ClearanceScene:
    """All moving-versus-fixed solid pairs with one rigid moving assembly."""

    def __init__(self, moving, fixed):
        import fcl

        self.moving, self.fixed = tuple(moving), tuple(fixed)
        solids = self.moving + self.fixed
        self.solids = {solid.name: solid for solid in solids}
        if not self.moving or not self.fixed or len(self.solids) != len(solids):
            raise ValueError(
                "A scene needs moving and fixed solids with unique names"
            )
        self.fcl = fcl
        self.distance_request = fcl.DistanceRequest()
        self.collision_request = fcl.CollisionRequest(
            num_max_contacts=32, enable_contact=True
        )
        self.objects = {
            solid.name: solid.collision_object(fcl) for solid in solids
        }
        self.moving_objects = [
            self.objects[solid.name] for solid in self.moving
        ]
        self.local_centres = np.asarray([s.centre_mm for s in self.moving])
        self.local_rotations = np.asarray([s.orientation for s in self.moving])
        self.pair_names = tuple(
            product(
                (solid.name for solid in self.moving),
                (solid.name for solid in self.fixed),
            )
        )
        self.pairs = tuple(
            (self.objects[first], self.objects[second])
            for first, second in self.pair_names
        )
        self.radius_mm = np.array(
            [
                np.linalg.norm(self.solids[first].centre_mm)
                + np.linalg.norm(self.solids[first].half_size_mm)
                for first, _ in self.pair_names
            ]
        )

    def _place(self, xyz_mm, rotation):
        centres = self.local_centres @ rotation.T + xyz_mm
        orientations = rotation @ self.local_rotations
        for body, centre, axes in zip(
            self.moving_objects, centres, orientations
        ):
            body.setTransform(self.fcl.Transform(axes, centre))

    def _distances_mm(self):
        fcl = self.fcl
        distances = np.empty(len(self.pairs))
        for index, (first, second) in enumerate(self.pairs):
            distance = fcl.distance(
                first, second, self.distance_request, fcl.DistanceResult()
            )
            if distance < 0:
                collision = fcl.CollisionResult()
                fcl.collide(first, second, self.collision_request, collision)
                # FCL can report no positive separation at exact tangency
                # without generating a penetrating contact point.
                distance = -max(
                    (c.penetration_depth for c in collision.contacts),
                    default=0.0,
                )
            distances[index] = distance
        if not np.isfinite(distances).all():
            raise ValueError(
                "The geometry query returned a non-finite distance"
            )
        return distances

    def _axis_gaps_mm(self):
        """Signed separation of the six axis-aligned support planes per pair."""
        extents = {
            name: solid.axis_extent_mm(self.objects[name].getRotation())
            for name, solid in self.solids.items()
        }
        delta = np.asarray(
            [b.getTranslation() - a.getTranslation() for a, b in self.pairs]
        )
        widths = np.asarray(
            [extents[a] + extents[b] for a, b in self.pair_names]
        )
        return np.c_[delta - widths, -delta - widths]

    def audit(self, poses, *, precontact_pairs=(), keep_samples=False):
        """Audit linear translation and shortest-arc rotation between poses.

        The nearest endpoint is at most half an interval away. The distance
        between separated solids is 1-Lipschitz in the maximum displacement
        of the moving solid. This yields a conservative interval bound. With
        fixed orientation, a common axial support plane gives a tighter bound
        and can prove a tangential path exactly at the clearance requirement.
        """
        if len(poses) < 2:
            raise ValueError("A sweep needs at least its start and end poses")
        precontact_pairs = set(precontact_pairs)
        if precontact_pairs.difference(self.pair_names):
            raise ValueError(
                "A required precontact pair is absent from the scene"
            )
        gates = np.asarray(
            [
                EC06_PRECONTACT_MM
                if pair in precontact_pairs
                else MOTION_GAP_MM
                for pair in self.pair_names
            ]
        )
        positions = np.asarray([p.xyz_mm for p in poses], dtype=float)
        vectors = np.asarray([p.rotvec_rad for p in poses], dtype=float)
        rotations = Rotation.from_rotvec(vectors)
        distance_chunks, bound_chunks, position_chunks = [], [], []
        quat_chunks, progress_chunks = [], []
        length = 0.0
        max_surface_step = 0.0
        for index, (start, end) in enumerate(zip(positions, positions[1:])):
            delta = end - start
            translation = float(np.linalg.norm(delta))
            rotvec = (rotations[index].inv() * rotations[index + 1]).as_rotvec()
            angle = float(np.linalg.norm(rotvec))
            displacement = translation + self.radius_mm * angle
            divisions = max(1, ceil(float(max(displacement)) / SURFACE_STEP_MM))
            step = displacement / divisions
            max_surface_step = max(max_surface_step, float(max(step)))
            fraction = np.linspace(0, 1, divisions + 1)
            xyz = start + fraction[:, None] * delta
            orientations = rotations[index] * Rotation.from_rotvec(
                fraction[:, None] * rotvec
            )
            quat = orientations.as_quat()
            distances, initial_axis_gaps = [], None
            for sample, (point, orientation) in enumerate(
                zip(xyz, orientations.as_matrix())
            ):
                self._place(point, orientation)
                distances.append(self._distances_mm())
                if sample == 0 and angle == 0:
                    initial_axis_gaps = self._axis_gaps_mm()
            distances = np.asarray(distances)
            # This bounds unsigned separation, even if a pair intersects.
            bounds = (
                np.minimum(
                    np.maximum(distances[:-1], 0), np.maximum(distances[1:], 0)
                )
                - step / 2
                - DISTANCE_ALLOWANCE_MM
            )
            if initial_axis_gaps is not None:
                axis_delta = np.r_[-delta, delta]
                axis_gaps = (
                    initial_axis_gaps + fraction[:, None, None] * axis_delta
                )
                axial = np.minimum(axis_gaps[:-1], axis_gaps[1:]).max(axis=2)
                bounds = np.maximum(bounds, axial)
            first = int(index != 0)
            distance_chunks.append(distances[first:])
            bound_chunks.append(np.maximum(bounds, 0))
            position_chunks.append(xyz[first:])
            quat_chunks.append(quat[first:])
            progress_chunks.append(length + translation * fraction[first:])
            length += translation
        return self._summarize(
            np.concatenate(distance_chunks),
            np.concatenate(bound_chunks),
            np.concatenate(position_chunks),
            np.concatenate(quat_chunks),
            np.concatenate(progress_chunks),
            gates,
            length,
            max_surface_step,
            keep_samples,
        )

    def _summarize(
        self,
        distances,
        bounds,
        xyz,
        quat,
        progress,
        gates,
        length,
        max_surface_step,
        keep_samples,
    ):
        collision = distances <= DISTANCE_TOL_MM
        margin = distances - gates
        warnings = margin < -DISTANCE_TOL_MM
        unproven_gate = bounds < gates - DISTANCE_TOL_MM
        unproven_separation = bounds <= DISTANCE_TOL_MM

        def sample_detail(index, pair):
            return {
                "sample": int(index),
                "progress_mm": float(progress[index]),
                "moving_xyz_mm": xyz[index].tolist(),
                "moving_quat_xyzw": quat[index].tolist(),
                "pair": self.pair_names[pair],
                "signed_gap_mm": float(distances[index, pair]),
                "required_gap_mm": float(gates[pair]),
            }

        first_warnings = np.flatnonzero(warnings.any(axis=1))
        first_collisions = np.flatnonzero(collision.any(axis=1))
        pairs = [
            {
                "pair": names,
                "minimum_signed_gap_mm": float(distances[:, pair].min()),
                "required_gap_mm": float(gates[pair]),
                "under_gate_samples": int(warnings[:, pair].sum()),
                "collision_samples": int(collision[:, pair].sum()),
            }
            for pair, names in enumerate(self.pair_names)
        ]
        result = {
            "sample_count": len(distances),
            "interval_count": len(bounds),
            "max_surface_step_bound_mm": max_surface_step,
            "translation_length_mm": length,
            "minimum_signed_gap_mm": float(distances.min()),
            "continuous_unsigned_gap_lower_bound_mm": float(bounds.min()),
            "collision_samples": len(first_collisions),
            "under_gate_samples": len(first_warnings),
            "intervals_without_separation_proof": int(
                unproven_separation.any(axis=1).sum()
            ),
            "intervals_without_gate_proof": int(
                unproven_gate.any(axis=1).sum()
            ),
            "separation_status": "contact_sampled"
            if first_collisions.size
            else (
                "unresolved"
                if unproven_separation.any()
                else "continuous_clear"
            ),
            "gate_passed": bool(not warnings.any() and not unproven_gate.any()),
            "closest": sample_detail(
                *np.unravel_index(distances.argmin(), distances.shape)
            ),
            "least_margin": sample_detail(
                *np.unravel_index(margin.argmin(), margin.shape)
            ),
            "first_under_gate": (
                sample_detail(
                    first_warnings[0], margin[first_warnings[0]].argmin()
                )
                if first_warnings.size
                else None
            ),
            "first_collision": (
                sample_detail(
                    first_collisions[0], distances[first_collisions[0]].argmin()
                )
                if first_collisions.size
                else None
            ),
            "pairs": pairs,
        }
        if keep_samples:
            result["samples"] = []
            for index, pair in enumerate(distances.argmin(axis=1)):
                sample = sample_detail(index, pair)
                sample["collision"] = bool(collision[index].any())
                sample["under_gate"] = bool(warnings[index].any())
                sample["least_margin_pair"] = self.pair_names[
                    margin[index].argmin()
                ]
                sample["least_margin_mm"] = float(margin[index].min())
                sample["violations"] = [
                    (self.pair_names[pair], float(distances[index, pair]))
                    for pair in np.flatnonzero(warnings[index])
                ]
                result["samples"].append(sample)
        return result
