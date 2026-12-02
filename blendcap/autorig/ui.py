"""Nova Cap Smart Auto-Rig & Hair Modification UI Panels (inside the Nova Cap sidebar tab)."""
from __future__ import annotations

import bpy

from .hair_physics import (
    _resolve_active_hair_rig,
    discover_hair_chains,
    hair_sim_progress_state,
)
from .hair_rig import count_hair_marker_chains, get_assigned_hair_objects, get_selected_hair_objects
from .hair_wizard import count_hair_guide_curves, has_hair_mobility_mask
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


def _draw_hair_sim_controls(layout, props, show_secondary: bool = True):
    """Draw either the live baking % progress bar + ESC Cancel button, or the Simulate buttons."""
    if hair_sim_progress_state.get("running"):
        pct = float(hair_sim_progress_state.get("progress", 0.0))
        stage = str(hair_sim_progress_state.get("stage", "Simulating..."))
        eta = float(hair_sim_progress_state.get("eta_sec", -1.0))
        eta_txt = f" · ~{int(eta)}s" if eta >= 1.0 else ""
        bar_txt = f"{pct:.0f}% · {stage}{eta_txt}"

        row_p = layout.row()
        row_p.scale_y = 1.45
        try:
            row_p.progress(factor=max(0.0, min(1.0, pct / 100.0)), type="BAR", text=bar_txt)
        except (AttributeError, TypeError):
            row_p.label(text=bar_txt, icon="SORTTIME")

        row_c = layout.row()
        row_c.scale_y = 1.2
        row_c.alert = True
        row_c.operator("novacap.autorig_cancel_hair_sim", text="Cancel Hair Sim (ESC)", icon="CANCEL")
        return

    col_sim = layout.column(align=True)
    col_sim.scale_y = 1.2
    col_sim.operator("novacap.autorig_bake_hair_physics", text="Simulate & Bake Hair Physics", icon="PLAY")
    if show_secondary:
        row_sim2 = layout.row(align=True)
        row_sim2.operator("novacap.autorig_bake_hair_cloth", text="Cloth-Proxy Bake", icon="MOD_CLOTH")
        row_sim2.operator("novacap.autorig_clear_hair_sim", text="Clear Sim", icon="X")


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


class NOVACAP_UL_hair_chains(bpy.types.UIList):
    """UIList showing per-chain Hair_* bone chains with enable toggle and stiffness/gravity multipliers."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        sub_lbl = row.row(align=True)
        sub_lbl.enabled = bool(item.enabled)
        sub_lbl.label(text=f"{item.chain_name} ({item.bone_count}b)", icon="BONE_DATA")
        sub_val = row.row(align=True)
        sub_val.enabled = bool(item.enabled)
        sub_val.scale_x = 0.55
        sub_val.prop(item, "stiffness_mult", text="S")
        sub_val.prop(item, "gravity_mult", text="G")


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

        # --- STEP 4: STUDIO HAIR WIZARD & FILM PHYSICS ---
        box4 = layout.box()
        active_rig = _resolve_active_hair_rig(context)
        n_chains = len(discover_hair_chains(active_rig)) if active_rig else 0
        n_guides = count_hair_marker_chains(context.scene)
        n_curves = count_hair_guide_curves(context.scene)
        n_sel_hair = len(get_selected_hair_objects(context, props))
        assigned_hairs = get_assigned_hair_objects(props, context.scene)
        has_mask = has_hair_mobility_mask(assigned_hairs)
        hdr4 = box4.row(align=True)
        hdr4_txt = f"4. Studio Hair Rig & Physics ({n_chains} chains"
        if n_curves:
            hdr4_txt += f" | {n_curves} curves"
        elif n_guides:
            hdr4_txt += f" | {n_guides} marked"
        hdr4_txt += ")"
        hdr4.prop(
            props, "show_hair_section",
            text=hdr4_txt,
            icon="TRIA_DOWN" if props.show_hair_section else "TRIA_RIGHT",
            emboss=False,
        )
        if props.show_hair_section:
            # ── Guided Studio Hair Wizard (Select -> Mobility Paint -> Card Curves -> Build) ──
            wbox = box4.box()
            wbox.label(text="Step A · Select Hair & Mobility Mask", icon="WPAINT_HLT")
            wbox.prop(props, "hair_source_collection", text="Collection")
            grid_m = wbox.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid_m.prop(props, "hair_mask_scalp_margin")
            grid_m.prop(props, "hair_mask_falloff")

            row_p1 = wbox.row(align=True)
            row_p1.scale_y = 1.18
            if props.hair_source_collection is not None:
                lbl_paint = f"Auto-Paint '{props.hair_source_collection.name}'"
            elif n_sel_hair:
                lbl_paint = f"Auto-Paint Selected Hair ({n_sel_hair})"
            else:
                lbl_paint = "Auto-Paint Mobility (Blue -> Red)"
            row_p1.operator("novacap.hair_wizard_paint_mobility", text=lbl_paint, icon="BRUSH_DATA")

            row_wp = wbox.row(align=True)
            in_wp = (context.mode == "PAINT_WEIGHT")
            wp_lbl = "Done Weight Painting" if in_wp else ("Touch-Up Weight Paint" if has_mask else "Open Weight Paint")
            row_wp.operator(
                "novacap.hair_wizard_toggle_weight_paint",
                text=wp_lbl,
                icon="CHECKMARK" if in_wp else "WPAINT_HLT",
                depress=in_wp,
            )

            # ── Step B: Per-Card Detection & Editable Guide Curves ──
            cbox = box4.box()
            cbox.label(text="Step B · Detect Cards & Guide Curves", icon="CURVE_BEZCURVE")
            cbox.prop(props, "hair_accuracy_preset", text="Detail")
            grid_c = cbox.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid_c.prop(props, "hair_target_chains")
            grid_c.prop(props, "hair_chain_segments")
            cbox.prop(props, "hair_mask_threshold")

            row_det = cbox.row(align=True)
            row_det.scale_y = 1.18
            lbl_det = f"Confirm Mask & Detect Cards ({n_curves})" if n_curves else "Confirm Mask & Detect Hair Cards"
            row_det.operator("novacap.hair_wizard_detect_cards", text=lbl_det, icon="OUTLINER_OB_CURVE")
            if n_curves:
                row_det.operator("novacap.hair_wizard_toggle_curves_vis", text="", icon="HIDE_OFF")
                row_det.operator("novacap.autorig_clear_hair", text="", icon="TRASH")

            if n_curves:
                n_cards = int(getattr(props, "hair_detected_cards_count", 0))
                info_c = f"{n_cards} card(s) -> {n_curves} curves (Tab/G edit, X delete)" if n_cards else f"{n_curves} curves (Tab/G edit, X delete)"
                cbox.label(text=info_c, icon="INFO")

            # ── Step C: Confirm Curves & Build Rig ──
            bbox = box4.box()
            bbox.label(text="Step C · Build Natural Hair Rig", icon="OUTLINER_OB_ARMATURE")
            row_opt = bbox.row(align=True)
            row_opt.prop(props, "hair_use_bbones", text="Bendy Bones")
            row_opt.prop(props, "hair_outside_surface_shield", text="0% Clip Shield")

            row_bld = bbox.row()
            row_bld.scale_y = 1.25
            lbl_bld = f"Confirm {n_curves} Curves & Build Rig" if n_curves else "Build Natural Hair Rig"
            row_bld.operator("novacap.hair_wizard_build_rig", text=lbl_bld, icon="STRANDS")

            # Quick tools row (1-Click Legacy Auto-Mark / Manual Click-Draw / Clear)
            row_q = box4.row(align=True)
            row_q.operator("novacap.autorig_quick_rig_selected_hair", text="1-Click Quick", icon="SHADERFX")
            row_q.operator("novacap.autorig_draw_hair_chain", text="Draw Chain", icon="GREASEPENCIL")
            if n_guides:
                row_q.operator("novacap.autorig_generate_hair", text=f"Markers ({n_guides})", icon="BONE_DATA")
            row_q.operator("novacap.autorig_clear_hair", text="", icon="TRASH")

            box4.separator(factor=0.5)
            box4.label(text="Film Hair Physics (Post-Mocap)", icon="PHYSICS")
            box4.prop(props, "hair_physics_preset", text="Preset")

            grid_p = box4.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid_p.prop(props, "hair_gravity")
            grid_p.prop(props, "hair_stiffness")
            grid_p.prop(props, "hair_damping")
            grid_p.prop(props, "hair_wind_strength")

            grid_col = box4.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid_col.prop(props, "hair_body_collision", text="Body Coll.")
            grid_col.prop(props, "hair_mesh_surface_collision", text="Face/Hands BVH")
            grid_col.prop(props, "hair_self_collision", text="Self-Collision")
            grid_col.prop(props, "hair_preroll_frames")

            row_sub = box4.row(align=True)
            row_sub.prop(props, "hair_cohesion")
            row_sub.prop(props, "hair_substeps", text="Steps")

            # Live % Progress Bar + ESC Cancel while simulating, or Simulate buttons when idle!
            _draw_hair_sim_controls(box4, props, show_secondary=True)

        if props.status_message:
            st = layout.box()
            msg = props.status_message
            for part in msg.split(" | "):
                st.label(text=part, icon="INFO")


class VIEW3D_PT_novacap_hair_modify(bpy.types.Panel):
    """Dedicated Hair Modification Panel: per-chain tuning, wind/limits, post-bake sculpting & mesh smooth."""

    bl_label = "Hair Modification"
    bl_idname = "VIEW3D_PT_novacap_hair_modify"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Nova Cap"
    bl_order = 2
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.novacap_autorig
        active_rig = _resolve_active_hair_rig(context)
        chains = discover_hair_chains(active_rig) if active_rig else {}
        n_chains = len(chains)

        # --- 1. HAIR CHAINS & BONE SELECTION ---
        box_c = layout.box()
        hdr_c = box_c.row(align=True)
        hdr_c.label(text=f"1. Hair Chains ({n_chains})", icon="STRANDS")
        hdr_c.operator("novacap.hair_sync_chains", text="Refresh", icon="FILE_REFRESH")

        if len(props.hair_chains) > 0:
            box_c.template_list(
                "NOVACAP_UL_hair_chains", "",
                props, "hair_chains",
                props, "hair_chains_index",
                rows=2,
                maxrows=5,
            )
        elif n_chains > 0:
            box_c.label(text=f"{n_chains} chain(s) detected — click Refresh to customize per chain.", icon="INFO")
        else:
            box_c.label(text="No Hair_* chains on rig yet (build in Smart Auto-Rig).", icon="INFO")

        row_sel = box_c.row(align=True)
        op_s1 = row_sel.operator("novacap.hair_select_bones", text="Select Chain", icon="RESTRICT_SELECT_OFF")
        op_s1.mode = "ACTIVE"
        op_sa = row_sel.operator("novacap.hair_select_bones", text="Select All", icon="GROUP_BONE")
        op_sa.mode = "ALL"
        row_sel2 = box_c.row(align=True)
        row_sel2.operator("novacap.hair_toggle_bones_vis", text="Show/Hide Bones", icon="HIDE_OFF")
        row_sel2.operator("novacap.hair_reset_pose", text="Reset Pose", icon="LOOP_BACK")

        # --- 2. SIMULATION RANGE, BEND LIMITS & WIND ---
        box_t = layout.box()
        box_t.label(text="2. Physics Limits, Range & Wind", icon="FORCE_WIND")

        box_t.prop(props, "hair_use_custom_range", text="Custom Simulation Frame Range")
        if props.hair_use_custom_range:
            row_fr = box_t.row(align=True)
            row_fr.prop(props, "hair_frame_start")
            row_fr.prop(props, "hair_frame_end")

        grid_lim = box_t.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid_lim.prop(props, "hair_max_bend_deg")
        grid_lim.prop(props, "hair_bangs_bend_deg")
        grid_lim.prop(props, "hair_root_pin")
        grid_lim.prop(props, "hair_collision_margin", text="Coll. Margin")
        grid_lim.prop(props, "hair_self_collision_radius", text="Strand Rad.")
        grid_lim.prop(props, "hair_cohesion")
        grid_lim.prop(props, "hair_air_drag_aniso")
        grid_lim.prop(props, "hair_twist_coupling")
        grid_lim.prop(props, "hair_preroll_frames")
        grid_lim.prop(props, "hair_bbone_segments")

        grid_w = box_t.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid_w.prop(props, "hair_wind_strength", text="Wind Power")
        grid_w.prop(props, "hair_wind_turbulence", text="Gusts")
        box_t.prop(props, "hair_wind_dir", text="Wind Dir")

        row_wp = box_t.row(align=True)
        for key, lbl in (("LEFT", "Left"), ("RIGHT", "Right"), ("BACK", "Back"), ("FRONT", "Front")):
            op_w = row_wp.operator("novacap.hair_set_wind_preset", text=lbl)
            op_w.direction = key

        # --- 3. POST-BAKE ANIMATION SCULPTING (INSTANT, NO RE-SIM!) ---
        box_a = layout.box()
        box_a.label(text="3. Post-Bake Motion Sculpt (Instant)", icon="IPO_BEZIER")

        row_amp = box_a.row(align=True)
        row_amp.prop(props, "hair_mod_amplitude")
        row_amp.operator("novacap.hair_modify_amplitude", text="Apply", icon="CHECKMARK")

        row_whip = box_a.row(align=True)
        row_whip.prop(props, "hair_mod_tip_whip")
        row_whip.operator("novacap.hair_modify_tip_whip", text="Apply", icon="CHECKMARK")

        row_sm = box_a.row(align=True)
        row_sm.prop(props, "hair_mod_smooth_passes")
        row_sm.operator("novacap.hair_modify_smooth", text="Smooth", icon="SMOOTHCURVE")

        row_sh = box_a.row(align=True)
        row_sh.prop(props, "hair_mod_time_shift")
        row_sh.operator("novacap.hair_modify_time_shift", text="Shift", icon="TIME")

        # --- 4. HAIR MESH SMOOTH, 0%-CLIP SHIELD & VOLUME ---
        box_m = layout.box()
        box_m.label(text="4. Hair Mesh Smooth, Shield & Volume", icon="MOD_SMOOTH")
        row_shd = box_m.row(align=True)
        row_shd.prop(props, "hair_outside_surface_shield", text="0% Clip Shield")
        if props.hair_outside_surface_shield:
            row_shd.prop(props, "hair_shield_offset", text="Gap")
        grid_m = box_m.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid_m.prop(props, "hair_mesh_corrective_smooth")
        grid_m.prop(props, "hair_mesh_volume_offset")

        row_mb = box_m.row(align=True)
        op_ma = row_mb.operator("novacap.hair_apply_mesh_modifiers", text="Apply to Hair Mesh", icon="MODIFIER")
        op_ma.remove = False
        op_mr = row_mb.operator("novacap.hair_apply_mesh_modifiers", text="Remove", icon="X")
        op_mr.remove = True

        # --- LIVE SIMULATE & PROGRESS BAR ---
        box_run = layout.box()
        _draw_hair_sim_controls(box_run, props, show_secondary=True)
