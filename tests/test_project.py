"""Integration checks for editable imports, resources and planning state."""

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.request import Request, urlopen

from daiyi_grinding import project, serve, turntable, workstation_run


class ProjectIntegrationTests(unittest.TestCase):
    def test_standalone_workpieces_load_with_just_their_mesh(self):
        import mujoco

        folder = project.ROOT / "assets/ier220_workstation/meshes/workpiece"
        for part in ("097", "021", "s01", "s02", "s03"):
            with self.subTest(part=part), tempfile.TemporaryDirectory() as temp:
                scene = shutil.copy(folder / f"wp_{part}.xml", temp)
                mesh = f"wp_{part}_c0.stl"
                shutil.copy(folder / mesh, temp)
                self.assertEqual(
                    ET.parse(scene).find("./asset/mesh").attrib["file"], mesh
                )
                model = mujoco.MjModel.from_xml_path(scene)
                self.assertEqual(model.nmesh, 1)
                self.assertGreater(
                    model.body(f"workpiece_{part}").geomnum[0], 0
                )

    def test_published_workstations_load_with_local_meshes(self):
        import mujoco

        station = project.ROOT / "assets/ier220_workstation"
        for mode in ("turntable", "grasp"):
            with self.subTest(mode=mode):
                scene = station / f"scene_{mode}_097.xml"
                for mesh in ET.parse(scene).findall("./asset/mesh"):
                    path = Path(mesh.attrib["file"])
                    self.assertFalse(path.is_absolute())
                    self.assertTrue(
                        (station / path).resolve().is_relative_to(station)
                    )
                model = mujoco.MjModel.from_xml_path(str(scene))
                data = mujoco.MjData(model)
                mujoco.mj_resetDataKeyframe(
                    model, data, model.key("scan_start").id
                )
                mujoco.mj_forward(model, data)
                self.assertEqual(model.camera("inspection").bodyid[0], 0)
                self.assertTrue(
                    data.eq_active[model.equality("fixture_hold").id]
                )
                self.assertEqual(
                    model.joint("turntable_angle").type[0],
                    mujoco.mjtJoint.mjJNT_HINGE,
                )
                self.assertEqual(
                    model.body("workpiece_097").name, "workpiece_097"
                )
                if mode == "turntable":
                    self.assertEqual(data.actuator("head_speed").ctrl[0], 0)
                    self.assertEqual(model.site("tool_tcp").name, "tool_tcp")
                else:
                    self.assertFalse(
                        data.eq_active[model.equality("gripper_hold").id]
                    )

    def test_nested_sources_and_meshes_are_portable(self):
        from daiyi_grinding.fixed_station import SOURCE_FILES
        from daiyi_grinding.learned_defects import registered_checkpoint

        self.assertTrue(
            registered_checkpoint().is_relative_to(project.ROOT / "assets")
        )
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory)
            project.snapshot_sources(snapshot)
            for name in (*SOURCE_FILES, "taught_scan/capture.py"):
                self.assertEqual(
                    (snapshot / name).read_bytes(),
                    (project.SOURCE / name).read_bytes(),
                )
        station = project.ROOT / "assets/ier220_workstation"
        manifest = json.loads((station / "manifest.json").read_text())
        for group in manifest.values():
            for items in group.values() if isinstance(group, dict) else [group]:
                for name, mesh, *_ in items:
                    self.assertFalse(Path(mesh).is_absolute())
                    self.assertEqual(Path(mesh).name, name)
                    self.assertTrue((station / mesh).is_file(), mesh)

    def test_imports_and_resources_from_outside_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from daiyi_grinding import calibration, turntable, workstation_model; "
                    "import sys; assert 'torch' not in sys.modules; "
                    "assert workstation_model.SOURCE_SCENE.is_file(); "
                    "assert workstation_model.WORKPIECE_MESH.is_file()",
                ],
                cwd=directory,
                check=True,
                capture_output=True,
                text=True,
            )

    def test_installed_cli_entry_points_from_outside_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in (
                "daiyi-serve",
                "daiyi-workstation",
                "daiyi-turntable",
                "daiyi-workstation-benchmark",
                "daiyi-defect-study",
                "daiyi-cad-defects",
                "daiyi-casting-synthesis",
                "daiyi-cad-resolution",
                "daiyi-cad-refinement",
            ):
                with self.subTest(command=name):
                    result = subprocess.run(
                        [str(Path(sys.executable).parent / name), "--help"],
                        cwd=directory,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    self.assertIn("usage:", result.stdout)

    def test_turntable_defaults_to_clearance(self):
        arguments = turntable.parser().parse_args(["--output", "sample"])
        self.assertEqual(arguments.mode, "clearance")
        self.assertEqual(arguments.workpiece_id, "097")

    def test_existing_outputs_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            evidence = out / "result.json"
            evidence.write_text('{"previous": true}')
            with self.assertRaises(FileExistsError):
                workstation_run.run(SimpleNamespace(output=out))
            with mock.patch.object(turntable, "RUN_ROOT", out.parent):
                with self.assertRaises(FileExistsError):
                    turntable.main(["--output", str(out)])
            self.assertEqual(evidence.read_text(), '{"previous": true}')
            self.assertEqual([p.name for p in out.iterdir()], ["result.json"])

    def test_http_workstation_resources_and_video_seek(self):
        server = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        address = f"http://127.0.0.1:{server.server_port}"
        try:
            for path in (
                "/",
                "/workstation-app.js",
                "/style.css",
                "/docs/workstation_simulation.md",
                "/api/workpiece-profiles",
            ):
                with self.subTest(path=path):
                    with urlopen(address + path, timeout=10) as response:
                        self.assertEqual(response.status, 200)
                        self.assertTrue(response.read())
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                runs = root / "runs"
                runs.mkdir()
                (runs / "clip.mp4").write_bytes(bytes(range(256)) * 8)
                request = Request(
                    address + "/artifacts/runs/clip.mp4",
                    headers={"Range": "bytes=0-1023"},
                )
                with (
                    mock.patch.object(serve, "ROOT", root),
                    mock.patch.object(project, "RUNS", runs),
                    urlopen(request, timeout=10) as response,
                ):
                    self.assertEqual(response.status, 206)
                    self.assertEqual(len(response.read()), 1024)
        finally:
            server.shutdown()
            worker.join(timeout=10)
            server.server_close()

    def test_robot_parameters_invalidate_prior_planning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current = root / "current"
            shutil.copytree(
                project.SOURCE,
                current,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            run_id = "1" * 32
            out = root / "runs/interactive" / run_id
            shutil.copytree(current, out / "source_snapshot")
            (out / "status.json").write_text('{"stage": "complete"}')
            (out / "result.json").write_text(
                '{"scene":"workstation", "seed":7, "case":"mixed", '
                '"mode":"removal", "tool":{"key":"belt"}, "roi":null}'
            )
            (out / "source_hashes.json").write_text(
                json.dumps(serve.source_hashes())
            )
            (out / "detections.json").write_text('[{"id": 1, "kind": "seam"}]')
            request = {
                "seed": 7,
                "case": "mixed",
                "roi": None,
                "ids": [1],
                "execute": True,
                "source_id": run_id,
            }
            with (
                mock.patch.object(project, "SOURCE", current),
                mock.patch.object(project, "RUNS", root / "runs"),
                mock.patch.object(serve, "ROOT", root),
            ):
                self.assertTrue(serve.validate(request)["execute"])
                model = current / "workstation_model.py"
                model.write_text(model.read_text() + "\n")
                with self.assertRaisesRegex(ValueError, "计算模型已更新"):
                    serve.validate(request)


if __name__ == "__main__":
    unittest.main()
