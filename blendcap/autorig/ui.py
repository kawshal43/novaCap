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
from .markers import (
    count_markers,
    get_active_marker_key,
    get_marker_hint,
    get_marker_label,
    get_marker_pos,
)


def _marker_btn(layout, key: str, label: str, active_key: str = ""):
    placed = get_marker_pos(key) is not None
    is_sel = (active_key == key)
    sub = layout.row(align=True)
    if is_sel:
        sub.alert = True
    op = sub.operator(
        "novacap.autorig_select_marker",
        text=label,
        icon="RADIOBUT_ON" if is_sel else ("CHECKMARK" if placed else "PIVOT_CURSOR"),
        depress=(placed or is_sel),
    )
    op.marker_key = key
    op.reposition = False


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

        # --- STEP 2: SMART MARKERS + VISUAL BODY MAP LAYOUT ---
        box2 = layout.box()
        n_mkr = count_markers()
        act_mkr = get_active_marker_key(context) or ""
        hdr2 = box2.row(align=True)
        hdr2.label(text=f"2. Smart Markers ({n_mkr})", icon="EMPTY_AXIS")
        if n_mkr > 0:
            hdr2.operator("novacap.autorig_mirror_markers", text="", icon="MOD_MIRROR")
            hdr2.operator("novacap.autorig_clear_markers", text="", icon="TRASH")

        row_quick = box2.row(align=True)
        row_quick.scale_y = 1.15
        op_g = row_quick.operator("novacap.autorig_click_marker", text="Guided Click (6 pts)", icon="RESTRICT_SELECT_OFF")
        op_g.guided = True
        row_quick.operator("novacap.autorig_auto_markers", text="Auto-Place All", icon="SHADERFX")

        row_sym = box2.row(align=True)
        row_sym.prop(props, "use_symmetry", text="X-Mirror")
        row_sym.prop(props, "snap_to_volume", text="Center in Limb")

        row_ov = box2.row(align=True)
        row_ov.prop(props, "show_marker_overlay", text="3D Highlight")
        row_ov.prop(props, "show_all_marker_names", text="All Names")

        # Active Selected Marker Inspector Banner (shows clicked marker name, guide & quick actions!)
        sel_box = box2.box()
        if act_mkr:
            r_sel = sel_box.row(align=True)
            r_sel.label(text=f"Selected: {get_marker_label(act_mkr)}", icon="RADIOBUT_ON")
            sel_box.label(text=get_marker_hint(act_mkr), icon="INFO")
            r_fix = sel_box.row(align=True)
            op_rep = r_fix.operator("novacap.autorig_select_marker", text="Re-Click", icon="PIVOT_CURSOR")
            op_rep.marker_key = act_mkr
            op_rep.reposition = True
            r_fix.operator("novacap.autorig_snap_marker_center", text="Snap Inside", icon="SNAP_VOLUME")
            r_fix.operator("novacap.autorig_mirror_markers", text="Mirror", icon="MOD_MIRROR")
        else:
            sel_box.label(text="Click any marker (3D or Map) to highlight & see name", icon="INFO")

        # Interactive Visual Humanoid Body Marker Map (Front View: R on left, L on right!)
        box2.prop(
            props, "show_marker_layout",
            text="Body Placement Map (Front View: R | L)",
            icon="TRIA_DOWN" if props.show_marker_layout else "TRIA_RIGHT",
            emboss=False,
        )
        if props.show_marker_layout:
            mbox = box2.box()
            col_map = mbox.column(align=True)

            # Row 1: Crown
            r1 = col_map.row(align=True)
            r1.label(text="")
            _marker_btn(r1, "head_top", "Head Top", act_mkr)
            r1.label(text="")

            # Row 2: Chin & Neck
            r2 = col_map.row(align=True)
            r2.label(text="")
            _marker_btn(r2, "chin", "Chin", act_mkr)
            _marker_btn(r2, "neck", "Neck", act_mkr)
            r2.label(text="")

            # Row 3: Shoulders (R - Center - L)
            r3 = col_map.row(align=True)
            _marker_btn(r3, "shoulder_r", "Shldr R", act_mkr)
            r3.label(text="")
            _marker_btn(r3, "shoulder_l", "Shldr L", act_mkr)

            # Row 4: Elbows + Pelvis
            r4 = col_map.row(align=True)
            _marker_btn(r4, "elbow_r", "Elbow R", act_mkr)
            _marker_btn(r4, "spine_root", "Pelvis", act_mkr)
            _marker_btn(r4, "elbow_l", "Elbow L", act_mkr)

            # Row 5: Wrists + Hips
            r5 = col_map.row(align=True)
            _marker_btn(r5, "wrist_r", "Wrist R", act_mkr)
            _marker_btn(r5, "hip_r", "Hip R", act_mkr)
            _marker_btn(r5, "hip_l", "Hip L", act_mkr)
            _marker_btn(r5, "wrist_l", "Wrist L", act_mkr)

            # Row 6: Knees
            r6 = col_map.row(align=True)
            r6.label(text="")
            _marker_btn(r6, "knee_r", "Knee R", act_mkr)
            _marker_btn(r6, "knee_l", "Knee L", act_mkr)
            r6.label(text="")

            # Row 7: Ankles
            r7 = col_map.row(align=True)
            r7.label(text="")
            _marker_btn(r7, "ankle_r", "Ankle R", act_mkr)
            _marker_btn(r7, "ankle_l", "Ankle L", act_mkr)
            r7.label(text="")

            # Row 8: Toes
            r8 = col_map.row(align=True)
            r8.label(text="")
            _marker_btn(r8, "toe_r", "Toe R", act_mkr)
            _marker_btn(r8, "toe_l", "Toe L", act_mkr)
            r8.label(text="")

        # Collapsible Face Markers (Anatomical Face Map)
        box2.prop(
            props, "show_face_markers",
            text="Face Placement Map",
            icon="TRIA_DOWN" if props.show_face_markers else "TRIA_RIGHT",
            emboss=False,
        )
        if props.show_face_markers:
            fbox = box2.box()
            fcol = fbox.column(align=True)
            rf1 = fcol.row(align=True)
            _marker_btn(rf1, "brow_r", "Brow R", act_mkr)
            _marker_btn(rf1, "brow_l", "Brow L", act_mkr)
            rf2 = fcol.row(align=True)
            _marker_btn(rf2, "eye_r", "Eye R", act_mkr)
            _marker_btn(rf2, "nose_tip", "Nose", act_mkr)
            _marker_btn(rf2, "eye_l", "Eye L", act_mkr)
            rf3 = fcol.row(align=True)
            _marker_btn(rf3, "mouth_corner_r", "Corner R", act_mkr)
            _marker_btn(rf3, "mouth_center", "Mouth", act_mkr)
            _marker_btn(rf3, "mouth_corner_l", "Corner L", act_mkr)
            rf4 = fcol.row(align=True)
            _marker_btn(rf4, "jaw_pivot", "Jaw Hinge", act_mkr)
            _marker_btn(rf4, "tongue_root", "Tongue In", act_mkr)
            _marker_btn(rf4, "tongue_tip", "Tongue Tip", act_mkr)

        # Collapsible Finger Markers
        box2.prop(
            props, "show_finger_markers",
            text="Finger Placement Map (L)",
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
                _marker_btn(grid_h, f"{fname}_base_l", f"{lbl} Base", act_mkr)
                _marker_btn(grid_h, f"{fname}_tip_l", f"{lbl} Tip", act_mkr)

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


# ---------------------------------------------------------------------------
# Dedicated Cloth Simulation Panel (Right Under Hair Modification!)
# ---------------------------------------------------------------------------
class NOVACAP_UL_cloth_meshes(bpy.types.UIList):
    """Per-garment list showing Enable toggle, Name, Garment Type, Fabric Preset & Layer Order."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        if item.obj is not None:
            row.label(text=item.obj.name, icon="MOD_CLOTH")
        else:
            row.label(text="<Missing>", icon="ERROR")
        sub = row.row(align=True)
        sub.enabled = bool(item.enabled)
        sub.scale_x = 0.72
        sub.prop(item, "garment_type", text="")
        sub.prop(item, "layer_order", text="L")


class VIEW3D_PT_novacap_cloth(bpy.types.Panel):
    bl_label = "Cloth Simulation"
    bl_idname = "VIEW3D_PT_novacap_cloth"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Nova Cap"
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        from .cloth_sim import (
            CLOTH_MOD_NAME,
            CLOTH_PIN_VG,
            _get_sim_target_object,
            get_assigned_cloth_items,
        )

        layout = self.layout
        props = context.scene.novacap_autorig
        items = get_assigned_cloth_items(props, enabled_only=False)
        enabled_items = [it for it in items if it.enabled]

        # --- 1. GARMENTS LIST (MULTI-LAYER: INNER -> MIDDLE -> OUTER) ---
        box_g = layout.box()
        hdr_g = box_g.row(align=True)
        hdr_g.label(text=f"1. Garments ({len(enabled_items)})", icon="MOD_CLOTH")
        hdr_g.operator("novacap.cloth_detect", text="Auto-Detect", icon="VIEWZOOM")
        hdr_g.operator("novacap.cloth_add_selected", text="", icon="ADD")
        hdr_g.operator("novacap.cloth_remove", text="", icon="REMOVE")

        if len(props.cloth_meshes) > 0:
            box_g.template_list(
                "NOVACAP_UL_cloth_meshes", "",
                props, "cloth_meshes",
                props, "cloth_meshes_index",
                rows=2,
                maxrows=5,
            )
            # Active garment detail row (Type, Fabric Preset, Layer Order)
            idx = props.cloth_meshes_index
            if 0 <= idx < len(props.cloth_meshes):
                act = props.cloth_meshes[idx]
                if act.obj is not None:
                    det = box_g.box()
                    det.prop(act, "fabric_preset", text="Fabric")
                    row_d = det.row(align=True)
                    row_d.prop(act, "garment_type", text="Type")
                    row_d.prop(act, "layer_order", text="Layer (0=In,2=Out)")
        else:
            box_g.label(text="Click Auto-Detect or select a dress/garment & click '+'.", icon="INFO")

        # --- 1-CLICK QUICK CLOTH ---
        row_q = layout.row(align=True)
        row_q.scale_y = 1.25
        row_q.operator("novacap.cloth_quick_setup", text="1-Click Quick Cloth", icon="SHADERFX")

        # --- STEP A: AUTO-PIN WEIGHT MASK (RED = PINNED, BLUE = FREE CLOTH) ---
        box_a = layout.box()
        box_a.label(text="Step A · Pin Mask (Red=Pinned, Blue=Free)", icon="WPAINT_HLT")
        row_pa = box_a.row(align=True)
        row_pa.prop(props, "cloth_waist_offset", text="Waist Shift")
        row_pa.prop(props, "cloth_pin_transition", text="Fade")

        row_pb = box_a.row(align=True)
        row_pb.operator("novacap.cloth_paint_pin", text="Auto-Paint Pin Mask", icon="BRUSH_DATA")
        in_wp = (context.mode == "PAINT_WEIGHT")
        row_pb.operator(
            "novacap.cloth_toggle_weight_paint",
            text="Done Painting" if in_wp else "Touch-Up Paint",
            icon="CHECKMARK" if in_wp else "WPAINT_HLT",
            depress=in_wp,
        )
        n_painted = sum(1 for it in enabled_items if CLOTH_PIN_VG in it.obj.vertex_groups)
        if enabled_items:
            box_a.label(
                text=f"Pin mask painted on {n_painted}/{len(enabled_items)} garment(s).",
                icon="CHECKMARK" if n_painted == len(enabled_items) else "INFO",
            )

        # --- STEP B: FABRIC QUALITY, COLLISION, PROXY & WIND ---
        box_b = layout.box()
        box_b.label(text="Step B · Physics, Collision & Wind", icon="PHYSICS")
        row_qm = box_b.row(align=True)
        row_qm.prop(props, "cloth_quality", text="")
        row_qm.prop(props, "cloth_proxy_mode", text="")

        grid_c = box_b.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid_c.prop(props, "cloth_body_collision", text="Body & Hands")
        grid_c.prop(props, "cloth_self_collision", text="Self-Collision")
        grid_c.prop(props, "cloth_safety_shield", text="0% Clip Shield")
        grid_c.prop(props, "cloth_gravity_scale")
        grid_c.prop(props, "cloth_pin_stiffness")
        grid_c.prop(props, "cloth_preroll_frames")

        # Wind section
        row_w = box_b.row(align=True)
        row_w.prop(props, "cloth_wind_strength", text="Wind")
        row_w.prop(props, "cloth_wind_noise", text="Gusts")
        row_wp = box_b.row(align=True)
        for pkey, plbl in (("CALM", "Calm"), ("BREEZE", "Breeze"), ("GUST", "Gust"), ("DRAMATIC", "Cape")):
            op_w = row_wp.operator("novacap.cloth_set_wind_preset", text=plbl)
            op_w.preset = pkey

        box_b.operator("novacap.cloth_apply_settings", text="Apply Cloth & Colliders (No Bake)", icon="MODIFIER")

        # --- STEP C: SIMULATE, BAKE & POST-BAKE POLISH ---
        box_c = layout.box()
        box_c.label(text="Step C · Simulate, Bake & Polish", icon="PLAY")
        box_c.prop(props, "cloth_use_custom_range", text="Custom Bake Frame Range")
        if props.cloth_use_custom_range:
            row_fr = box_c.row(align=True)
            row_fr.prop(props, "cloth_frame_start")
            row_fr.prop(props, "cloth_frame_end")

        row_bk = box_c.row(align=True)
        row_bk.scale_y = 1.3
        row_bk.operator("novacap.cloth_bake", text="Bake Cloth Simulation", icon="PLAY")

        row_util = box_c.row(align=True)
        row_util.operator("novacap.cloth_clear_bake", text="Clear Bake", icon="TRASH")
        row_util.operator("novacap.cloth_toggle_preview", text="Mute/Unmute", icon="HIDE_OFF")
        row_util.operator("novacap.cloth_remove_setup", text="Remove", icon="X")

        # Non-destructive post-bake live sliders (instant viewport feedback!)
        row_pol = box_c.row(align=True)
        row_pol.prop(props, "cloth_smooth_iterations", text="Smooth")
        if props.cloth_safety_shield:
            row_pol.prop(props, "cloth_shield_offset", text="Shield Gap")

        # Bake status indicator
        n_baked = 0
        for it in enabled_items:
            sim_o = _get_sim_target_object(it.obj)
            cm = sim_o.modifiers.get(CLOTH_MOD_NAME)
            if cm is not None and cm.point_cache.is_baked:
                n_baked += 1
        if n_baked > 0:
            box_c.label(text=f"Baked cache active on {n_baked}/{len(enabled_items)} garment(s).", icon="CHECKMARK")


class VIEW3D_PT_novacap_body_collision(bpy.types.Panel):
    """Standalone Studio Body Self-Collision Cleaner — works on any animated humanoid rig."""

    bl_label = "Body Self-Collision Fix"
    bl_idname = "VIEW3D_PT_novacap_body_collision"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Nova Cap"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        from .body_collision import (
            BACKUP_ACTION_PROP,
            has_collider_preview,
            resolve_collision_targets,
        )

        layout = self.layout
        props = context.scene.novacap_autorig
        arm, body = resolve_collision_targets(context)

        # --- 1. TARGETS (WORKS ON ANY RIG — STANDALONE EXTERNAL TOOL) ---
        box_t = layout.box()
        box_t.label(text="1. Character Targets (Any Rig)", icon="OUTLINER_OB_ARMATURE")
        box_t.prop(props, "bodycol_rig", text="Rig")
        box_t.prop(props, "bodycol_body_mesh", text="Body")
        if arm is not None:
            b_lbl = body.name if body is not None else "Auto (Bone Estimate)"
            box_t.label(text=f"Active: {arm.name} · Mesh: {b_lbl}", icon="CHECKMARK")
        else:
            box_t.label(text="Select an animated Armature or pick Rig above.", icon="INFO")

        # --- 2. COLLISION ZONES & CLEARANCE ---
        box_z = layout.box()
        box_z.label(text="2. Safety Bubbles & Clearance", icon="MOD_PHYSICS")
        grid = box_z.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid.prop(props, "bodycol_head")
        grid.prop(props, "bodycol_torso")
        grid.prop(props, "bodycol_arms")
        grid.prop(props, "bodycol_legs")
        grid.prop(props, "bodycol_include_hair")
        grid.prop(props, "bodycol_floor")
        if props.bodycol_floor:
            box_z.prop(props, "bodycol_floor_z")

        row_m = box_z.row(align=True)
        row_m.prop(props, "bodycol_margin", text="Margin")
        row_m.prop(props, "bodycol_head_pad", text="Head Pad")

        row_s = box_z.row(align=True)
        row_s.prop(props, "bodycol_smooth_frames")
        row_s.prop(props, "bodycol_clavicle_assist", text="Clavicle", toggle=True)
        row_s.prop(props, "bodycol_keep_hand_orient", text="Hand Pose", toggle=True)

        prev_on = has_collider_preview(context.scene)
        row_pv = box_z.row(align=True)
        row_pv.operator(
            "novacap.bodycol_toggle_preview",
            text="Hide Collider Bubbles" if prev_on else "Preview Collider Bubbles",
            icon="HIDE_ON" if prev_on else "MESH_UVSPHERE",
            depress=prev_on,
        )

        # --- 3. SCAN & FIX ---
        box_f = layout.box()
        box_f.label(text="3. Scan & Clean Animation", icon="SHADERFX")
        box_f.prop(props, "bodycol_use_custom_range", text="Custom Frame Range")
        if props.bodycol_use_custom_range:
            row_fr = box_f.row(align=True)
            row_fr.prop(props, "bodycol_frame_start")
            row_fr.prop(props, "bodycol_frame_end")

        row_sc = box_f.row(align=True)
        row_sc.operator("novacap.bodycol_scan", text="Scan Clips", icon="VIEWZOOM")
        has_bk = bool(arm is not None and arm.get(BACKUP_ACTION_PROP) and bpy.data.actions.get(str(arm.get(BACKUP_ACTION_PROP))))
        sub_rb = row_sc.row(align=True)
        sub_rb.enabled = has_bk
        sub_rb.operator("novacap.bodycol_restore", text="Restore Original", icon="LOOP_BACK")

        row_go = box_f.row(align=True)
        row_go.scale_y = 1.35
        row_go.operator("novacap.bodycol_fix", text="Fix Self-Collisions", icon="PLAY")

        if props.bodycol_last_scan:
            info_b = box_f.box()
            info_b.label(text=props.bodycol_last_scan[:72], icon="INFO")
            if len(props.bodycol_last_scan) > 72:
                info_b.label(text=props.bodycol_last_scan[72:144])


class VIEW3D_PT_novacap_hair_groom(bpy.types.Panel):
    """Standalone Film-Grade Hair Groom Studio — Native Hair Curves, Default Presets,
    Cards-to-Strands Converter & Blender 5.2 XPBD Hair Dynamics."""

    bl_label = "Hair Groom Studio"
    bl_idname = "VIEW3D_PT_novacap_hair_groom"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Nova Cap"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        from .hair_groom import (
            HAIRGROOM_SOURCE_PROP,
            is_dynamics_enabled,
            resolve_active_groom,
            resolve_groom_targets,
            resolve_source_hair_card,
            supports_native_hair_dynamics,
        )

        layout = self.layout
        props = context.scene.novacap_autorig
        body, arm = resolve_groom_targets(context, props)
        cobj = resolve_active_groom(context, props)
        src_card = resolve_source_hair_card(context, props)

        # --- 1. TARGET CHARACTER & SCALP ---
        box_t = layout.box()
        box_t.label(text="1. Character Scalp & Groom", icon="OUTLINER_OB_CURVES")
        box_t.prop(props, "hairgroom_body_mesh", text="Body")
        box_t.prop(props, "hairgroom_active_curves", text="Groom")
        if body is not None:
            rig_txt = arm.name if arm is not None else "Static Mesh"
            box_t.label(text=f"Scalp: {body.name} · Rig: {rig_txt}", icon="CHECKMARK")
        else:
            box_t.label(text="Pick or select character Body mesh.", icon="INFO")

        row_sc = box_t.row(align=True)
        in_wp = context.mode == "PAINT_WEIGHT" and context.active_object == body
        row_sc.operator(
            "novacap.hairgroom_paint_scalp",
            text="Done Scalp" if in_wp else "Inspect Scalp",
            icon="WPAINT_HLT",
            depress=in_wp,
        )
        in_sculpt = context.mode == "SCULPT_CURVES" and cobj is not None and context.active_object == cobj
        sub_sc = row_sc.row(align=True)
        sub_sc.enabled = cobj is not None
        sub_sc.operator(
            "novacap.hairgroom_toggle_sculpt",
            text="Exit Sculpt" if in_sculpt else "Sculpt / Comb",
            icon="SCULPTMODE_HLT",
            depress=in_sculpt,
        )

        # --- 2. CREATE FILM HAIR (DEFAULT PRESETS / CARDS -> CURVES / EMPTY) ---
        box_c = layout.box()
        box_c.label(text="2. Add / Convert Film Hair", icon="STRANDS")
        box_c.prop(props, "hairgroom_preset", text="Style")

        row_pb = box_c.row(align=True)
        row_pb.prop(props, "hairgroom_part", text="Part")
        row_pb.prop(props, "hairgroom_bangs", text="Bangs")

        row_lv = box_c.row(align=True)
        row_lv.prop(props, "hairgroom_length_scale")
        row_lv.prop(props, "hairgroom_volume")

        row_gs = box_c.row(align=True)
        row_gs.prop(props, "hairgroom_guide_count")
        row_gs.prop(props, "hairgroom_seed")

        row_opt = box_c.row(align=True)
        row_opt.prop(props, "hairgroom_hide_original", toggle=True)
        row_opt.prop(props, "hairgroom_add_ties", toggle=True)
        row_opt.prop(props, "hairgroom_auto_dynamics", toggle=True)

        row_gen = box_c.row(align=True)
        row_gen.scale_y = 1.35
        op_rep = row_gen.operator(
            "novacap.hairgroom_generate_preset",
            text="Replace Preset" if cobj is not None else "Generate Hairstyle",
            icon="SHADERFX",
        )
        op_rep.preset = ""
        op_rep.replace_existing = True
        if cobj is not None:
            op_add = row_gen.operator("novacap.hairgroom_generate_preset", text="", icon="ADD")
            op_add.preset = ""
            op_add.replace_existing = False

        box_c.separator(factor=0.4)
        box_c.prop(props, "hairgroom_source_card", text="Hair Cards")
        row_cv = box_c.row(align=True)
        sub_cv = row_cv.row(align=True)
        sub_cv.enabled = src_card is not None
        sub_cv.operator(
            "novacap.hairgroom_convert_cards",
            text="Cards -> Real Hair",
            icon="MESH_DATA",
        )
        row_cv.operator("novacap.hairgroom_add_empty", text="Blank Groom", icon="ADD")

        if cobj is not None:
            row_ab = box_c.row(align=True)
            has_src = bool(cobj.get(HAIRGROOM_SOURCE_PROP) and bpy.data.objects.get(str(cobj.get(HAIRGROOM_SOURCE_PROP))))
            if has_src:
                so = bpy.data.objects[str(cobj.get(HAIRGROOM_SOURCE_PROP))]
                row_ab.operator(
                    "novacap.hairgroom_toggle_source",
                    text="Show Old Hair" if so.hide_viewport else "Hide Old Hair",
                    icon="HIDE_OFF" if so.hide_viewport else "HIDE_ON",
                )
            row_ab.operator("novacap.hairgroom_remove", text="Remove Groom", icon="TRASH")

        # --- 3. LIVE SHAPE, DENSITY & FILM SHADER ---
        box_s = layout.box()
        box_s.label(text="3. Live Groom & Film Shader", icon="MATERIAL")
        if cobj is not None:
            n_g = len(cobj.data.curves)
            box_s.label(text=f"Active: {cobj.name} ({n_g} guides)", icon="OUTLINER_OB_CURVES")
        col_s = box_s.column(align=True)
        col_s.enabled = cobj is not None

        r1 = col_s.row(align=True)
        r1.prop(props, "hairgroom_density")
        r1.prop(props, "hairgroom_viewport_ratio")

        r2 = col_s.row(align=True)
        r2.prop(props, "hairgroom_thickness_mm")
        r2.prop(props, "hairgroom_tip_taper")

        r3 = col_s.row(align=True)
        r3.prop(props, "hairgroom_clump")
        r3.prop(props, "hairgroom_spread")

        r4 = col_s.row(align=True)
        r4.prop(props, "hairgroom_curl")
        r4.prop(props, "hairgroom_curl_freq")

        r5 = col_s.row(align=True)
        r5.prop(props, "hairgroom_noise")
        r5.prop(props, "hairgroom_frizz")
        r5.prop(props, "hairgroom_smooth")

        box_s.separator(factor=0.4)
        row_sh = box_s.row(align=True)
        row_sh.prop(props, "hairgroom_shader", text="Color")
        if props.hairgroom_shader == "CUSTOM":
            row_sh.prop(props, "hairgroom_custom_color", text="")
        row_sr = box_s.row(align=True)
        row_sr.prop(props, "hairgroom_roughness")
        sub_ap = row_sr.row(align=True)
        sub_ap.enabled = cobj is not None
        sub_ap.operator("novacap.hairgroom_apply_shader", text="Refresh", icon="FILE_REFRESH")

        # --- 4. NATIVE BLENDER 5.2 XPBD HAIR DYNAMICS ---
        box_d = layout.box()
        box_d.label(text="4. Native 5.2 XPBD Hair Dynamics", icon="MOD_PHYSICS")
        if not supports_native_hair_dynamics():
            box_d.label(text="Requires Blender 5.0+ for XPBD Hair Dynamics.", icon="INFO")
            return

        dyn_on = is_dynamics_enabled(cobj)
        row_d1 = box_d.row(align=True)
        row_d1.prop(props, "hairgroom_dyn_substeps")
        row_d1.prop(props, "hairgroom_dyn_constraint_steps")

        row_d2 = box_d.row(align=True)
        row_d2.prop(props, "hairgroom_dyn_bendiness")
        row_d2.prop(props, "hairgroom_dyn_root_bend")

        row_d3 = box_d.row(align=True)
        row_d3.prop(props, "hairgroom_dyn_gravity")
        row_d3.prop(props, "hairgroom_dyn_damping")

        row_d4 = box_d.row(align=True)
        row_d4.prop(props, "hairgroom_dyn_stretchiness")
        row_d4.prop(props, "hairgroom_dyn_friction")

        row_dc = box_d.row(align=True)
        row_dc.prop(props, "hairgroom_dyn_surface_collision", text="Body", toggle=True)
        row_dc.prop(props, "hairgroom_collide_clothes", text="Dress", toggle=True)
        row_dc.prop(props, "hairgroom_dyn_clip_guard", text="0% Clip", toggle=True)

        box_d.prop(props, "hairgroom_collider_mesh", text="Extra Coll.")
        row_dw = box_d.row(align=True)
        row_dw.prop(props, "hairgroom_dyn_wind", icon="FORCE_WIND")
        if props.hairgroom_dyn_wind > 0.001:
            box_d.prop(props, "hairgroom_dyn_wind_dir", text="")

        box_d.prop(props, "hairgroom_dyn_use_custom_range", text="Custom Frame Range")
        if props.hairgroom_dyn_use_custom_range:
            rfr = box_d.row(align=True)
            rfr.prop(props, "hairgroom_dyn_frame_start")
            rfr.prop(props, "hairgroom_dyn_frame_end")

        col_btn = box_d.column(align=True)
        col_btn.enabled = cobj is not None
        row_en = col_btn.row(align=True)
        op_on = row_en.operator(
            "novacap.hairgroom_setup_dynamics",
            text="Update XPBD Physics" if dyn_on else "Enable XPBD Physics",
            icon="CHECKMARK" if dyn_on else "MOD_WAVE",
            depress=dyn_on,
        )
        op_on.enable = True
        if dyn_on:
            op_off = row_en.operator("novacap.hairgroom_setup_dynamics", text="Off", icon="PAUSE")
            op_off.enable = False

        row_bk = col_btn.row(align=True)
        row_bk.scale_y = 1.30
        row_bk.operator("novacap.hairgroom_bake_dynamics", text="Bake Physics Cache", icon="PLAY")
        row_bk.operator("novacap.hairgroom_clear_bake", text="", icon="X")
