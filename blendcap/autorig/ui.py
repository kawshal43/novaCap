"""Nova Cap Smart Auto-Rig UI Panel (Auto-Rig Pro style workflow inside the Nova Cap sidebar tab)."""
from __future__ import annotations

import bpy

from .markers import count_markers, get_marker_pos


def _marker_btn(layout, key: str, label: str):
    placed = get_marker_pos(key) is not None
    op = layout.operator(
        "novacap.autorig_click_marker",
        text=label,
        icon="CHECKMARK" if placed else "PIVOT_CURSOR",
        depress=placed,
    )
    op.marker_key = key
    op.guided = False


class VIEW3D_PT_novacap_autorig(bpy.types.Panel):
    bl_label = "Smart Auto-Rig (Native Skeleton)"
    bl_idname = "VIEW3D_PT_novacap_autorig"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Nova Cap"
    bl_order = 1
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.novacap_autorig

        # --- STEP 1: CHARACTER MESHES ---
        box1 = layout.box()
        hdr1 = box1.row(align=True)
        hdr1.label(text="1. Character Meshes", icon="OUTLINER_OB_MESH")
        hdr1.operator("novacap.autorig_detect_meshes", text="Auto-Detect", icon="VIEWZOOM")

        box1.prop(props, "body_mesh")

        # Eyes: Combined (1 mesh) OR Separate (L/R)
        col_eye = box1.column(align=True)
        col_eye.prop(props, "eye_mode", text="Eyes")
        if props.eye_mode == "COMBINED":
            col_eye.prop(props, "eye_combined_mesh", text="Eyes Mesh")
        elif props.eye_mode == "SEPARATE":
            col_eye.prop(props, "eye_left_mesh", text="Eye Left (+X)")
            col_eye.prop(props, "eye_right_mesh", text="Eye Right (-X)")

        # Teeth: Combined (1 mesh) OR Separate (Upper/Lower)
        col_teeth = box1.column(align=True)
        col_teeth.prop(props, "teeth_mode", text="Teeth")
        if props.teeth_mode == "COMBINED":
            col_teeth.prop(props, "teeth_combined_mesh", text="Teeth Mesh")
        elif props.teeth_mode == "SEPARATE":
            col_teeth.prop(props, "teeth_upper_mesh", text="Upper Teeth")
            col_teeth.prop(props, "teeth_lower_mesh", text="Lower Teeth")

        box1.prop(props, "tongue_mesh", text="Tongue Mesh")

        row_opt1 = box1.row(align=True)
        row_opt1.prop(props, "bind_extra_meshes", text="Clothes / Hair / Brows")
        row_opt1.prop(props, "clean_old_armatures", text="Clean Old Rigs")

        # --- STEP 2: SMART MARKERS (CURSOR CLICK LIKE AUTO-RIG PRO) ---
        box2 = layout.box()
        n_mkr = count_markers()
        hdr2 = box2.row(align=True)
        hdr2.label(text=f"2. Smart Markers ({n_mkr})", icon="EMPTY_AXIS")
        if n_mkr > 0:
            hdr2.operator("novacap.autorig_clear_markers", text="", icon="TRASH")

        row_quick = box2.row(align=True)
        row_quick.scale_y = 1.15
        op_g = row_quick.operator("novacap.autorig_click_marker", text="Guided Click (6 pts)", icon="RESTRICT_SELECT_OFF")
        op_g.guided = True
        row_quick.operator("novacap.autorig_auto_markers", text="Auto-Place All", icon="SHADERFX")

        row_sym = box2.row(align=True)
        row_sym.prop(props, "use_symmetry", text="X-Mirror")
        row_sym.prop(props, "snap_to_volume", text="Center in Limb")

        # Body cursor placement grid
        grid_b = box2.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        _marker_btn(grid_b, "neck", "Neck")
        _marker_btn(grid_b, "chin", "Chin")
        _marker_btn(grid_b, "shoulder_l", "Shoulders")
        _marker_btn(grid_b, "elbow_l", "Elbows")
        _marker_btn(grid_b, "wrist_l", "Wrists")
        _marker_btn(grid_b, "spine_root", "Spine Root")
        _marker_btn(grid_b, "hip_l", "Hips")
        _marker_btn(grid_b, "knee_l", "Knees")
        _marker_btn(grid_b, "ankle_l", "Ankles")
        _marker_btn(grid_b, "toe_l", "Toes")

        # Collapsible Face Markers
        box2.prop(
            props, "show_face_markers",
            icon="TRIA_DOWN" if props.show_face_markers else "TRIA_RIGHT",
            emboss=False,
        )
        if props.show_face_markers:
            grid_f = box2.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            _marker_btn(grid_f, "eye_l", "Eyes")
            _marker_btn(grid_f, "brow_l", "Brows")
            _marker_btn(grid_f, "nose_tip", "Nose Tip")
            _marker_btn(grid_f, "mouth_center", "Mouth Line")
            _marker_btn(grid_f, "mouth_corner_l", "Mouth Corners")
            _marker_btn(grid_f, "jaw_pivot", "Jaw Hinge")
            _marker_btn(grid_f, "tongue_root", "Tongue Root")
            _marker_btn(grid_f, "tongue_tip", "Tongue Tip")

        # Collapsible Finger Markers
        box2.prop(
            props, "show_finger_markers",
            icon="TRIA_DOWN" if props.show_finger_markers else "TRIA_RIGHT",
            emboss=False,
        )
        if props.show_finger_markers:
            grid_h = box2.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            for fname, lbl in (
                ("thumb", "Thumb"),
                ("index", "Index"),
                ("middle", "Middle"),
                ("ring", "Ring"),
                ("pinky", "Pinky"),
            ):
                _marker_btn(grid_h, f"{fname}_base_l", f"{lbl} Base")
                _marker_btn(grid_h, f"{fname}_tip_l", f"{lbl} Tip")

        # --- STEP 3: GENERATE RIG & AUTO-WEIGHT ---
        box3 = layout.box()
        box3.label(text="3. Generate Native Rig & Skin", icon="ARMATURE_DATA")
        box3.prop(props, "rig_name", text="Name")

        row_rig_opts = box3.row(align=True)
        row_rig_opts.prop(props, "include_fingers", text="30 Fingers")
        row_rig_opts.prop(props, "include_face_rig", text="Face / Mouth")

        col_act = box3.column(align=True)
        col_act.scale_y = 1.25
        col_act.operator("novacap.autorig_generate", text="Generate Nova Cap Rig", icon="OUTLINER_OB_ARMATURE")
        col_act.operator("novacap.autorig_bind", text="Bind & Auto-Weight All", icon="MOD_SKIN")

        box3.prop(props, "generated_rig", text="Active Rig")
        box3.prop(props, "auto_link_retarget")
        box3.operator("novacap.autorig_link_retarget", text="Link 1:1 to Nova Cap Retargeter", icon="LINKED")

        if props.status_message:
            st = layout.box()
            # Wrap long status cleanly across lines
            msg = props.status_message
            for part in msg.split(" | "):
                st.label(text=part, icon="INFO")
