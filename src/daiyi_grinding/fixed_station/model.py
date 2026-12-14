"""ESTUN fixture-held casting with a flange-mounted simulated spindle."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np

from ..cad_defects import camera_axes
from ..workstation_model import Workstation, _numbers
from ..workstation_motion import GeometricRemoval, transform


@dataclass(frozen=True)
class MountedHead:
    """Flat abrasive end face in a tip frame with local +Z toward the stock."""

    key: str = "mounted_head"
    geom: str = "head_abrasive"
    footprint_radius: float = 0.005
    length: float = 0.32

    @property
    def half_size(self):
        return np.array([0.004, self.footprint_radius, self.footprint_radius])

    def summary(self):
        return {
            "key": self.key,
            "diameter_mm": 2000 * self.footprint_radius,
            "flange_to_tcp_m": self.length,
            "geometry_source": "simulation proxy pending supplier CAD",
            "real_process_calibrated": False,
        }

    def stock_intersection(self, points):
        """Use tip-local coordinates reordered as axial X, transverse Y/Z."""
        inside = (
            np.linalg.norm(points[:, 1:], axis=1) <= self.footprint_radius
        ) & ((points[:, 0] < 0) & (points[:, 0] >= -0.008))
        return 0.0, inside


class HeadRemoval(GeometricRemoval):
    """Use measured tip, spindle velocity and casting pose for each sweep."""

    def depth_limit(self, part, pose, depth, duration_s):
        """Scale by local sliding speed and a bounded elastic engagement proxy."""
        limit = super().depth_limit(part, pose, depth, duration_s)
        if not getattr(self.sim, "precision", False):
            return limit
        radial = part["vertices"] @ pose[1:3, :3].T + pose[1:3, 3]
        radius_ratio = (
            np.linalg.norm(radial, axis=1) / self.sim.tool.footprint_radius
        )
        pressure_ratio = np.clip(depth / 0.00015, 0, 1)
        return limit * 1.5 * radius_ratio * pressure_ratio

    def summary(self):
        result = super().summary()
        if getattr(self.sim, "precision", False):
            result["local_removal"] = {
                "reference_rad_s": 180,
                "reference_radius_mm": 2000
                * self.sim.tool.footprint_radius
                / 3,
                "saturation_depth_mm": 0.15,
                "model": "rotational sliding speed times capped normal overlap, no measured force or substrate erosion",
                "calibrated": False,
            }
        return result

    def tool_pose(self):
        tip = self.sim.body_transform(self.sim.gripper)
        part = self.sim.body_transform(self.sim.workpiece)
        return (np.linalg.inv(tip) @ part)[[2, 0, 1, 3]]

    def cut(self, duration_s=0.0):
        speed = float(self.sim.data.joint("head_rotation").qvel[0])
        return super().cut(duration_s * max(0.0, speed) / 180)


class TurntableStation(Workstation):
    """The table alone holds the part. The robot's controlled frame is the tip."""

    mounted_tool = True

    def configure_scene(self):
        self.tool = MountedHead()
        root = ET.parse(self.scene_file).getroot()
        root.set("model", "ESTUN_iER220_turntable_mounted_head")
        mount = root.find(".//body[@name='grinding_gripper']")
        for child in list(mount):
            mount.remove(child)
        mount.set("name", "mounted_spindle")
        contact = root.find("contact")
        contact.remove(contact.find("exclude[@body1='grinding_gripper']"))
        contact.find("exclude[@body2='grinding_gripper']").set(
            "body2", "mounted_spindle"
        )
        equality = root.find("equality")
        equality.remove(equality.find("weld[@name='gripper_hold']"))
        for name, radius, start, end in (
            ("head_motor", 0.046, 0, 0.225),
            ("head_shaft", 0.009, 0.225, self.tool.length - 0.008),
        ):
            ET.SubElement(
                mount,
                "geom",
                name=name,
                type="cylinder",
                size=_numbers([radius, (end - start) / 2]),
                pos=_numbers([0, 0, (start + end) / 2]),
                rgba="0.14 0.31 0.38 1",
                contype="2",
                conaffinity="11",
            )
        tip = ET.SubElement(
            mount,
            "body",
            name="tool_tip",
            pos=_numbers([0, 0, self.tool.length]),
        )
        ET.SubElement(tip, "site", name="tool_tcp", size="0.001")
        rotor = ET.SubElement(tip, "body", name="head_rotor")
        ET.SubElement(
            rotor,
            "joint",
            name="head_rotation",
            axis="0 0 1",
            damping="0.0001",
            frictionloss="0",
            armature="0.0001",
            limited="false",
        )
        ET.SubElement(
            root.find("actuator"),
            "velocity",
            name="head_speed",
            joint="head_rotation",
            kv="0.05",
            ctrlrange="0 250",
            forcerange="-5 5",
        )
        ET.SubElement(
            rotor,
            "geom",
            name=self.tool.geom,
            type="cylinder",
            size=_numbers([self.tool.footprint_radius, 0.004]),
            pos="0 0 -0.004",
            rgba="0.89 0.55 0.18 1",
            contype="2",
            conaffinity="11",
            mass="0.02",
        )
        world = root.find("worldbody")
        table = world.find("body[@name='inspection_turntable']")
        fixture = world.find(
            f"body[@name='{self.workpiece_package.fixture_body_name}']"
        )
        world.remove(fixture)
        fixture.set("pos", "0 0 0")
        ET.SubElement(
            fixture,
            "inertial",
            pos="0 0 0.02",
            mass="20",
            diaginertia="0.82 1.06 1.88",
        )
        table.append(fixture)
        for geom in [
            *fixture.findall("geom[@group='3']"),
            table.find("geom[@name='turntable_disk']"),
        ]:
            geom.set("contype", "0")
            geom.set("conaffinity", "2")
        housing = world.find(".//geom[@name='camera_housing']")
        housing.set("conaffinity", "2")
        camera = world.find("camera[@name='process_closeup']")
        position = [0.18, -2.10, 1.40]
        camera.set("pos", _numbers(position))
        camera.set("xyaxes", camera_axes(position, [-0.39, -1.80, 0.91]))
        ET.indent(root, space="  ")
        self.scene_file.write_text(ET.tostring(root, encoding="unicode") + "\n")

    def initial_pose(self):
        return transform(
            np.diag([1, -1, -1]), self.loading_position + [0, 0, 0.65]
        )

    def set_scratch_pose(self, q, attached=False):
        if attached:
            raise ValueError("工件始终由转台夹具固定")
        self.scratch.qpos[:] = self.data.qpos
        self.scratch.qpos[self.q_index] = q
        mujoco.mj_forward(self.model, self.scratch)

    def state(self, phase="inspection", **extra):
        state = super().state(phase, **extra)
        state["tcp_transform_world"] = state.pop("gripper_transform")
        state["spindle_rad_s"] = float(self.data.joint("head_rotation").qvel[0])
        return state
