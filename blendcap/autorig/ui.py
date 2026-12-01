"""Nova Cap Smart Auto-Rig UI Panel (Auto-Rig Pro style workflow inside the Nova Cap sidebar tab)."""
from __future__ import annotations

import bpy

from .hair_physics import discover_hair_chains
from .hair_rig import count_hair_marker_chains, get_assigned_hair_objects, get_selected_hair_objects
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


class NOVACAP_UL_hair_meshes(bpy.types.UIList):
    """UIList showing assigned hair meshes (scalp, ponytail, pigtails, bangs) and Blender Curves hair."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        obj = item.mesh
        if obj is not None:
            ic = "CURVES_DATA" if obj.type == "CURVES" else "STRANDS"
            row = layout.row(align=True)
            row.prop(item, "mesh", text="", icon=ic, emboss=False)
            if obj.type == "MESH":
                row.label(text=f"{len(obj.data.vertices)}v")
            else:
                row.label(text="Curves")
        else:
            layout.prop(item, "mesh", text="", icon="STRANDS")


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

        # Hair Meshes & Curves List right inside Step 1!
        hair_count = len(get_assigned_hair_objects(props))
        hdr_h = box1.row(align=True)
        hdr_h.label(text=f"Hair Meshes / Curves ({hair_count})", icon="STRANDS")
        hdr_h.operator("novacap.autorig_detect_hair", text="Detect", icon="VIEWZOOM")
        row_hl = box1.row()
        row_hl.template_list(
            "NOVACAP_UL_hair_meshes", "",
            props, "hair_meshes",
            props, "hair_meshes_index",
            rows=2,
            maxrows=4,
        )
        col_hb = row_hl.column(align=True)
        col_hb.operator("novacap.autorig_hair_add_selected", text="", icon="ADD")
        col_hb.operator("novacap.autorig_hair_remove", text="", icon="REMOVE")

        row_opt1 = box1.row(align=True)
        row_opt1.prop(props, "bind_extra_meshes", text="Clothes / Brows")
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
        row_rig_opts.prop(props, "include_fingers", text="Fingers")
        row_rig_opts.prop(props, "include_face_rig", text="Face")
        row_rig_opts.prop(props, "include_hair_rig", text="Hair")

        col_act = box3.column(align=True)
        col_act.scale_y = 1.25
        col_act.operator("novacap.autorig_generate", text="Generate Nova Cap Rig", icon="OUTLINER_OB_ARMATURE")
        col_act.operator("novacap.autorig_bind", text="Bind & Auto-Weight All", icon="MOD_SKIN")

        box3.prop(props, "generated_rig", text="Active Rig")
        box3.prop(props, "auto_link_retarget")
        box3.operator("novacap.autorig_link_retarget", text="Link 1:1 to Nova Cap Retargeter", icon="LINKED")

        # --- STEP 4: WOMEN'S / LONG HAIR RIGGING & BUILT-IN PHYSICS ---
        box4 = layout.box()
        active_rig = props.generated_rig if (props.generated_rig and props.generated_rig.name in context.scene.objects) else None
        n_chains = len(discover_hair_chains(active_rig)) if active_rig else 0
        n_guides = count_hair_marker_chains(context.scene)
        n_sel_hair = len(get_selected_hair_objects(context, props))
        hdr4 = box4.row(align=True)
        hdr4_txt = f"4. Hair Chains & Physics ({n_chains} chains"
        if n_guides:
            hdr4_txt += f" | {n_guides} marked"
        hdr4_txt += ")"
        hdr4.prop(
            props, "show_hair_section",
            text=hdr4_txt,
            icon="TRIA_DOWN" if props.show_hair_section else "TRIA_RIGHT",
            emboss=False,
        )
        if props.show_hair_section:
            box4.prop(props, "hair_style", text="Style")
            row_hc = box4.row(align=True)
            row_hc.prop(props, "hair_chain_segments")
            row_hc.prop(props, "hair_mirror_draw", text="X-Mirror")

            # Primary Select-Hair -> Auto-Mark -> Rig Workflow!
            col_sel = box4.column(align=True)
            col_sel.scale_y = 1.18
            lbl_mark = f"Auto-Mark Selected Hair ({n_sel_hair})" if n_sel_hair else "Auto-Mark Hair Spheres"
            col_sel.operator("novacap.autorig_auto_mark_hair", text=lbl_mark, icon="SHADERFX")
            lbl_quick = f"Auto-Mark & Rig Selected Hair ({n_sel_hair})" if n_sel_hair else "Auto-Mark & Rig Hair (1-Click)"
            col_sel.operator("novacap.autorig_quick_rig_selected_hair", text=lbl_quick, icon="STRANDS")

            row_draw = box4.row(align=True)
            row_draw.operator("novacap.autorig_draw_hair_chain", text="Draw Chain (Click)", icon="GREASEPENCIL")
            row_draw.operator("novacap.autorig_clear_hair", text="", icon="TRASH")

            btn_gh = box4.row()
            btn_gh.scale_y = 1.08
            lbl_gen = f"Build & Skin from Markers ({n_guides})" if n_guides else "Generate & Skin Hair Chains"
            btn_gh.operator("novacap.autorig_generate_hair", text=lbl_gen, icon="OUTLINER_OB_ARMATURE")

            box4.separator(factor=0.5)
            box4.label(text="Hair Animation Physics (Post-Mocap)", icon="PHYSICS")
            box4.prop(props, "hair_physics_preset", text="Preset")

            grid_p = box4.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid_p.prop(props, "hair_gravity")
            grid_p.prop(props, "hair_stiffness")
            grid_p.prop(props, "hair_damping")
            grid_p.prop(props, "hair_wind_strength")

            row_col = box4.row(align=True)
            row_col.prop(props, "hair_body_collision", text="Body Collision")
            row_col.prop(props, "hair_substeps", text="Steps")

            col_sim = box4.column(align=True)
            col_sim.scale_y = 1.2
            col_sim.operator("novacap.autorig_bake_hair_physics", text="Simulate & Bake Hair Physics", icon="PLAY")
            row_sim2 = box4.row(align=True)
            row_sim2.operator("novacap.autorig_bake_hair_cloth", text="Cloth-Proxy Bake", icon="MOD_CLOTH")
            row_sim2.operator("novacap.autorig_clear_hair_sim", text="Clear Sim", icon="X")

        if props.status_message:
            st = layout.box()
            msg = props.status_message
            for part in msg.split(" | "):
                st.label(text=part, icon="INFO")
