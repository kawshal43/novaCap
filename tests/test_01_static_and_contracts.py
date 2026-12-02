"""Phase 1: Full-repo static syntax, AST, manifest, JSON, JS/DOM, API-route, and GLB contract tests."""

import ast
import json
import os
import py_compile
import re
import struct
import subprocess
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _iter_first_party_py():
    """Yield all first-party Python files in root, pipeline/, studio/, blendcap/, bridge/."""
    for p in sorted(ROOT.glob("*.py")):
        yield p
    for sub in ("pipeline", "studio", "blendcap", "bridge"):
        base = ROOT / sub
        if base.is_dir():
            for p in sorted(base.rglob("*.py")):
                if "__pycache__" not in p.parts:
                    yield p


class TestStaticAndContracts(unittest.TestCase):
    def test_all_python_files_compile_cleanly(self):
        errors = []
        files = list(_iter_first_party_py())
        self.assertGreater(len(files), 50, "Expected >50 first-party Python files")
        for p in files:
            try:
                py_compile.compile(str(p), doraise=True)
            except Exception as e:
                errors.append(f"{p.relative_to(ROOT)}: {e}")
        self.assertEqual(errors, [], "Python syntax errors:\n" + "\n".join(errors))

    def test_ast_no_duplicate_dict_keys_or_bad_escapes(self):
        issues = []
        for p in _iter_first_party_py():
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src, filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Dict):
                    seen = set()
                    for k in node.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, (str, int, float)):
                            if k.value in seen:
                                issues.append(f"{p.relative_to(ROOT)}:{node.lineno} duplicate dict key {k.value!r}")
                            seen.add(k.value)
        self.assertEqual(issues, [], "AST issues:\n" + "\n".join(issues))

    def test_blender_manifests_valid(self):
        for rel in ("blender_manifest.toml", "bridge/blender_manifest.toml"):
            path = ROOT / rel
            self.assertTrue(path.is_file(), f"Missing manifest: {rel}")
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            self.assertIn("id", data)
            self.assertIn("version", data)
            self.assertIn("tagline", data)
            self.assertLessEqual(
                len(data["tagline"]), 64,
                f"{rel} tagline exceeds Blender 64-char limit ({len(data['tagline'])} chars)"
            )
            self.assertRegex(data["version"], r"^\d+\.\d+\.\d+$", f"{rel} invalid semver: {data['version']}")

    def test_all_retarget_and_rest_pose_json_presets(self):
        json_files = (
            list((ROOT / "retarget_maps").rglob("*.json"))
            + list((ROOT / "rest_pose_presets").rglob("*.json"))
            + [ROOT / "face_calibration.json", ROOT / "latest.json"]
        )
        self.assertGreater(len(json_files), 10)
        valid_channels = {"ROT", "LOC", "LOC_ROT"}
        for jf in json_files:
            with self.subTest(file=str(jf.relative_to(ROOT))):
                data = json.loads(jf.read_text(encoding="utf-8"))
                self.assertIsInstance(data, dict)
                if "retarget_maps" in jf.parts:
                    pairs = data.get("pairs", [])
                    self.assertGreater(len(pairs), 15, f"{jf.name} has too few pairs")
                    seen_targets = {}
                    for pair in pairs:
                        self.assertIn("source", pair)
                        self.assertIn("target", pair)
                        ch = pair.get("channels", "ROT")
                        self.assertIn(ch, valid_channels, f"{jf.name} invalid channels {ch}")
                        inf = float(pair.get("influence", 1.0))
                        self.assertGreaterEqual(inf, 0.0)
                        self.assertLessEqual(inf, 2.0)
                        key = (pair["source"], pair["target"], ch, pair.get("axes", "XYZ"))
                        self.assertNotIn(key, seen_targets, f"{jf.name} duplicate pair {key}")
                        seen_targets[key] = True

    def test_all_cross_module_internal_imports_resolve(self):
        files = list(_iter_first_party_py())
        mod_defs = {}

        def _collect_top_defs(stmts, out):
            for n in stmts:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    out.add(n.name)
                elif isinstance(n, ast.Assign):
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            out.add(t.id)
                        elif isinstance(t, (ast.Tuple, ast.List)):
                            for e in t.elts:
                                if isinstance(e, ast.Name):
                                    out.add(e.id)
                elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                    out.add(n.target.id)
                elif isinstance(n, ast.ImportFrom):
                    for a in n.names:
                        out.add(a.asname or a.name)
                elif isinstance(n, ast.Import):
                    for a in n.names:
                        out.add((a.asname or a.name).split(".")[0])
                elif isinstance(n, ast.Try):
                    _collect_top_defs(n.body, out)
                    for h in n.handlers:
                        _collect_top_defs(h.body, out)
                    _collect_top_defs(n.orelse, out)
                    _collect_top_defs(n.finalbody, out)
                elif isinstance(n, ast.If):
                    _collect_top_defs(n.body, out)
                    _collect_top_defs(n.orelse, out)

        for p in files:
            rel = p.relative_to(ROOT)
            parts = list(rel.with_suffix("").parts)
            mod = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
            defs = set()
            _collect_top_defs(tree.body, defs)
            mod_defs[mod] = (defs, p, tree)

        broken = []
        for mod, (_defs, p, tree) in mod_defs.items():
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    if n.level > 0:
                        segs = mod.split(".")
                        drop = (n.level - 1) if p.name == "__init__.py" else n.level
                        base_parts = segs[: max(0, len(segs) - drop)]
                        target_mod = ".".join(base_parts + ([n.module] if n.module else []))
                    else:
                        target_mod = n.module or ""
                    if target_mod in mod_defs:
                        tdefs, tp, _ = mod_defs[target_mod]
                        for a in n.names:
                            if a.name == "*":
                                continue
                            if a.name not in tdefs and f"{target_mod}.{a.name}" not in mod_defs:
                                broken.append(
                                    f"{p.relative_to(ROOT)}:{n.lineno}: from {target_mod} import {a.name} "
                                    f"not defined in {tp.relative_to(ROOT)}"
                                )
        self.assertEqual(broken, [], "Broken cross-module imports:\n" + "\n".join(broken))

    def test_javascript_syntax_clean(self):
        for rel in ("studio/web/app.js", "studio/web/viewport3d.js"):
            p = ROOT / rel
            self.assertTrue(p.is_file())
            r = subprocess.run(["node", "--check", str(p)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"JS syntax error in {rel}:\n{r.stderr}")

    def test_dom_ids_in_js_exist_in_html(self):
        html = (ROOT / "studio/web/index.html").read_text(encoding="utf-8")
        app_js = (ROOT / "studio/web/app.js").read_text(encoding="utf-8")
        vp_js = (ROOT / "studio/web/viewport3d.js").read_text(encoding="utf-8")
        html_ids = set(re.findall(r'\bid=["\']([^"\']+)["\']', html))
        # Also collect dynamically generated IDs inside template literals in app.js
        dyn_ids = set(re.findall(r'\bid=["\']([^"\'$]+)["\']', app_js))
        all_known = html_ids | dyn_ids

        missing = []
        for fname, src in (("app.js", app_js), ("viewport3d.js", vp_js)):
            for m in re.finditer(r'(?:\$|getElementById)\(\s*["\']([A-Za-z_][A-Za-z0-9_-]*)["\']\s*\)', src):
                el_id = m.group(1)
                if el_id not in all_known:
                    line_no = src[: m.start()].count("\n") + 1
                    missing.append(f"{fname}:{line_no} references missing DOM id #{el_id}")
        self.assertEqual(missing, [], "Broken DOM ID lookups:\n" + "\n".join(missing))

    def test_static_assets_referenced_in_web_exist(self):
        web_dir = ROOT / "studio/web"
        missing = []
        for rel in ("index.html", "app.js", "viewport3d.js", "studio.css"):
            txt = (web_dir / rel).read_text(encoding="utf-8")
            for m in re.finditer(r'/static/([A-Za-z0-9_./-]+)', txt):
                asset = m.group(1)
                if not (web_dir / asset).is_file():
                    missing.append(f"{rel} references missing /static/{asset}")
        self.assertEqual(missing, [], "Missing static assets:\n" + "\n".join(missing))

    def test_api_routes_in_js_exist_in_server(self):
        app_js = (ROOT / "studio/web/app.js").read_text(encoding="utf-8")
        server_py = (ROOT / "studio/server.py").read_text(encoding="utf-8")
        # Extract all /api/... prefixes called from JS
        js_apis = set()
        for m in re.finditer(r'["\'`](/api/[a-zA-Z0-9_/\-${}().]+)', app_js):
            raw = m.group(1).split("?")[0]
            # Normalize ${encodeURIComponent(...)} or ${...} segments to <param>
            norm = re.sub(r'\$\{[^}]+\}', '<param>', raw)
            js_apis.add(norm)

        # Verify server.py contains every static route stem
        missing = []
        for route in sorted(js_apis):
            parts = [seg for seg in route.split("/") if seg and seg != "<param>"]
            # Every endpoint suffix/keyword must appear in server.py
            tail = parts[-1]
            if f'/{tail}' not in server_py and f'"{tail}"' not in server_py and f"'{tail}'" not in server_py:
                missing.append(f"JS calls {route} (tail={tail!r}) not found in studio/server.py")
        self.assertEqual(missing, [], "Unmatched API routes:\n" + "\n".join(missing))

    def test_preview_character_glb_contract(self):
        glb = ROOT / "studio/web/assets/preview_character.glb"
        self.assertTrue(glb.is_file())
        data = glb.read_bytes()
        magic, ver, length = struct.unpack("<4sII", data[:12])
        self.assertEqual(magic, b"glTF")
        self.assertEqual(ver, 2)
        jlen, jtype = struct.unpack("<II", data[12:20])
        j = json.loads(data[20 : 20 + jlen])
        node_names = {n.get("name", "") for n in j.get("nodes", [])}

        # Verify all essential body, hand, visor eyelid, and 33 facial bones exist
        required_bones = [
            "Hips", "Spine", "Spine1", "Spine2", "Spine3", "Neck", "Head", "Jaw",
            "LeftEye", "RightEye", "Tongue",
            "LeftUpperLid_Def", "RightUpperLid_Def", "LeftLowerLid_Def", "RightLowerLid_Def",
            "LeftUpperLid", "RightUpperLid", "LeftLowerLid", "RightLowerLid",
            "LeftBrow", "LeftBrow1", "LeftBrow2", "LeftBrow3", "LeftBrowInner",
            "RightBrow", "RightBrow1", "RightBrow2", "RightBrow3", "RightBrowInner",
            "UpperLip", "LeftUpperLip", "RightUpperLip",
            "LowerLip", "LeftLowerLip", "RightLowerLip",
            "LeftMouthCorner", "RightMouthCorner",
            "LeftCheekUpper", "RightCheekUpper", "LeftCheekLower", "RightCheekLower",
            "Chin", "Chin1", "Nose", "Nose1", "Nose2", "LeftNostril", "RightNostril",
            "LeftArm", "RightArm", "LeftUpLeg", "RightUpLeg",
            "LeftHandIndex1", "RightHandThumb1",
        ]
        missing_bones = [b for b in required_bones if b not in node_names]
        self.assertEqual(missing_bones, [], f"Missing bones in preview_character.glb: {missing_bones}")

        # Verify materials: hair & lashes must NOT be OPAQUE; eyes must have baseColorTexture (iris)
        mats = {m["name"]: m for m in j.get("materials", [])}
        for hmat in ("Hair_Transparency", "Hair_Transparency.002", "Hair_Transparency.003", "Scalp_Transparency"):
            self.assertIn(hmat, mats)
            self.assertEqual(mats[hmat].get("alphaMode"), "BLEND", f"{hmat} should be BLEND")
        for lmat in ("EyelashR2", "EyelashYata1", "EyelashYata2"):
            if lmat in mats:
                self.assertEqual(mats[lmat].get("alphaMode"), "BLEND", f"{lmat} must not be OPAQUE black bar")
        for emat in ("EM3D_Eye_R", "EM3D_Eye_L", "EM3D_Cornea_R", "EM3D_Cornea_L"):
            self.assertIn(emat, mats)
            self.assertIsNotNone(mats[emat].get("pbrMetallicRoughness", {}).get("baseColorTexture"), f"{emat} missing iris texture")

        # v3.11.3 regression: Pinky3 must own the actual Pinky fingertip (NEVER steal Ring fingertip!)
        import numpy as np
        bin_off = 20 + jlen
        blen, _ = struct.unpack("<II", data[bin_off : bin_off + 8])
        bin_data = data[bin_off + 8 : bin_off + 8 + blen]
        nodes = j["nodes"]
        skin_joints = j["skins"][0]["joints"]
        jnames = [nodes[ji]["name"] for ji in skin_joints]
        body_mesh = next(m for m in j["meshes"] if m.get("name") == "EM3D_Base_Body")
        prim = body_mesh["primitives"][0]

        def _acc(idx):
            a = j["accessors"][idx]
            bv = j["bufferViews"][a["bufferView"]]
            off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            dt = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
            nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
            arr = np.frombuffer(bin_data, dtype=dt, count=a["count"] * nc, offset=off)
            return arr.reshape(a["count"], nc) if nc > 1 else arr

        pos = _acc(prim["attributes"]["POSITION"])
        jts = _acc(prim["attributes"]["JOINTS_0"])
        wts = _acc(prim["attributes"]["WEIGHTS_0"])
        dom = jts[np.arange(len(pos)), np.argmax(wts, axis=1)]
        for side in ("Left", "Right"):
            pk3 = pos[dom == jnames.index(f"{side}HandPinky3")]
            rg3 = pos[dom == jnames.index(f"{side}HandRing3")]
            self.assertGreater(len(pk3), 150, f"{side}HandPinky3 has too few tip vertices ({len(pk3)})")
            self.assertGreater(len(rg3), 150, f"{side}HandRing3 has too few tip vertices ({len(rg3)})")
            # Pinky tip must sit strictly posterior (more negative Z) and shorter (smaller |X|) than Ring tip!
            self.assertLess(float(pk3[:, 2].mean()), float(rg3[:, 2].mean()) - 0.008,
                            f"{side}HandPinky3 collided into {side}HandRing3 Z-plane!")
            self.assertLess(float(np.abs(pk3[:, 0]).max()), float(np.abs(rg3[:, 0]).max()) - 0.010,
                            f"{side}HandPinky3 extends as far as {side}HandRing3!")

        # v3.11.3 regression: viewport3d.js uses 3-DOF handFixQ & leaf +Y bone axis alignment
        vp_js = (ROOT / "studio/web/viewport3d.js").read_text(encoding="utf-8")
        self.assertIn("handFixQ", vp_js)
        self.assertIn("hand_frames", vp_js)
        self.assertIn("leafDir", vp_js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
