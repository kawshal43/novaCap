"""Nova Cap Smart Auto-Rigger package (Body, 30 Fingers, Face/Mouth & Dynamic Hair Rig + Physics + Modification)."""
from __future__ import annotations

import bpy

from .props import NovaCapClothItem, NovaCapHairMeshItem, NovaCapHairChainItem, NovaCapAutoRigProperties
from .markers import (
    NOVACAP_OT_autorig_detect_meshes,
    NOVACAP_OT_autorig_auto_markers,
    NOVACAP_OT_autorig_clear_markers,
    NOVACAP_OT_autorig_click_marker,
    NOVACAP_OT_autorig_select_marker,
    NOVACAP_OT_autorig_mirror_markers,
    NOVACAP_OT_autorig_snap_marker_center,
)
from .marker_overlay import register_marker_overlay, unregister_marker_overlay
from .rig_builder import NOVACAP_OT_autorig_generate
from .skinner import (
    NOVACAP_OT_autorig_bind,
    NOVACAP_OT_autorig_link_retarget,
)
from .hair_rig import (
    NOVACAP_OT_autorig_detect_hair,
    NOVACAP_OT_autorig_hair_add_selected,
    NOVACAP_OT_autorig_hair_remove,
    NOVACAP_OT_autorig_auto_mark_hair,
    NOVACAP_OT_autorig_quick_rig_selected_hair,
    NOVACAP_OT_autorig_generate_hair,
    NOVACAP_OT_autorig_clear_hair,
    NOVACAP_OT_autorig_draw_hair_chain,
)
from .hair_wizard import (
    NOVACAP_OT_hair_wizard_paint_mobility,
    NOVACAP_OT_hair_wizard_toggle_weight_paint,
    NOVACAP_OT_hair_wizard_detect_cards,
    NOVACAP_OT_hair_wizard_build_rig,
    NOVACAP_OT_hair_wizard_toggle_curves_vis,
)
from .hair_physics import (
    NOVACAP_OT_autorig_bake_hair_physics,
    NOVACAP_OT_autorig_bake_hair_cloth,
    NOVACAP_OT_autorig_cancel_hair_sim,
    NOVACAP_OT_autorig_clear_hair_sim,
    NOVACAP_OT_hair_sync_chains,
    NOVACAP_OT_hair_select_bones,
    NOVACAP_OT_hair_toggle_bones_vis,
    NOVACAP_OT_hair_set_wind_preset,
    NOVACAP_OT_hair_modify_amplitude,
    NOVACAP_OT_hair_modify_tip_whip,
    NOVACAP_OT_hair_modify_smooth,
    NOVACAP_OT_hair_modify_time_shift,
    NOVACAP_OT_hair_apply_mesh_modifiers,
    NOVACAP_OT_hair_reset_pose,
)
from .cloth_sim import (
    NOVACAP_OT_cloth_detect,
    NOVACAP_OT_cloth_add_selected,
    NOVACAP_OT_cloth_remove,
    NOVACAP_OT_cloth_paint_pin,
    NOVACAP_OT_cloth_toggle_weight_paint,
    NOVACAP_OT_cloth_apply_settings,
    NOVACAP_OT_cloth_set_wind_preset,
    NOVACAP_OT_cloth_bake,
    NOVACAP_OT_cloth_quick_setup,
    NOVACAP_OT_cloth_clear_bake,
    NOVACAP_OT_cloth_remove_setup,
    NOVACAP_OT_cloth_toggle_preview,
)
from .body_collision import (
    NOVACAP_OT_bodycol_toggle_preview,
    NOVACAP_OT_bodycol_clear_preview,
    NOVACAP_OT_bodycol_scan,
    NOVACAP_OT_bodycol_fix,
    NOVACAP_OT_bodycol_restore,
)
from .hair_groom import (
    NOVACAP_OT_hairgroom_generate_preset,
    NOVACAP_OT_hairgroom_convert_cards,
    NOVACAP_OT_hairgroom_add_empty,
    NOVACAP_OT_hairgroom_toggle_sculpt,
    NOVACAP_OT_hairgroom_apply_shader,
    NOVACAP_OT_hairgroom_setup_dynamics,
    NOVACAP_OT_hairgroom_bake_dynamics,
    NOVACAP_OT_hairgroom_clear_bake,
    NOVACAP_OT_hairgroom_paint_scalp,
    NOVACAP_OT_hairgroom_toggle_source,
    NOVACAP_OT_hairgroom_remove,
)
from .ui import (
    NOVACAP_UL_hair_meshes,
    NOVACAP_UL_hair_chains,
    NOVACAP_UL_cloth_meshes,
    VIEW3D_PT_novacap_autorig,
    VIEW3D_PT_novacap_hair_modify,
    VIEW3D_PT_novacap_cloth,
    VIEW3D_PT_novacap_body_collision,
    VIEW3D_PT_novacap_hair_groom,
)

CLASSES = (
    NovaCapClothItem,
    NovaCapHairMeshItem,
    NovaCapHairChainItem,
    NovaCapAutoRigProperties,
    NOVACAP_UL_hair_meshes,
    NOVACAP_UL_hair_chains,
    NOVACAP_UL_cloth_meshes,
    NOVACAP_OT_autorig_detect_meshes,
    NOVACAP_OT_autorig_auto_markers,
    NOVACAP_OT_autorig_clear_markers,
    NOVACAP_OT_autorig_click_marker,
    NOVACAP_OT_autorig_select_marker,
    NOVACAP_OT_autorig_mirror_markers,
    NOVACAP_OT_autorig_snap_marker_center,
    NOVACAP_OT_autorig_generate,
    NOVACAP_OT_autorig_bind,
    NOVACAP_OT_autorig_link_retarget,
    NOVACAP_OT_autorig_detect_hair,
    NOVACAP_OT_autorig_hair_add_selected,
    NOVACAP_OT_autorig_hair_remove,
    NOVACAP_OT_autorig_auto_mark_hair,
    NOVACAP_OT_autorig_quick_rig_selected_hair,
    NOVACAP_OT_autorig_generate_hair,
    NOVACAP_OT_autorig_clear_hair,
    NOVACAP_OT_autorig_draw_hair_chain,
    NOVACAP_OT_hair_wizard_paint_mobility,
    NOVACAP_OT_hair_wizard_toggle_weight_paint,
    NOVACAP_OT_hair_wizard_detect_cards,
    NOVACAP_OT_hair_wizard_build_rig,
    NOVACAP_OT_hair_wizard_toggle_curves_vis,
    NOVACAP_OT_autorig_bake_hair_physics,
    NOVACAP_OT_autorig_bake_hair_cloth,
    NOVACAP_OT_autorig_cancel_hair_sim,
    NOVACAP_OT_autorig_clear_hair_sim,
    NOVACAP_OT_hair_sync_chains,
    NOVACAP_OT_hair_select_bones,
    NOVACAP_OT_hair_toggle_bones_vis,
    NOVACAP_OT_hair_set_wind_preset,
    NOVACAP_OT_hair_modify_amplitude,
    NOVACAP_OT_hair_modify_tip_whip,
    NOVACAP_OT_hair_modify_smooth,
    NOVACAP_OT_hair_modify_time_shift,
    NOVACAP_OT_hair_apply_mesh_modifiers,
    NOVACAP_OT_hair_reset_pose,
    NOVACAP_OT_cloth_detect,
    NOVACAP_OT_cloth_add_selected,
    NOVACAP_OT_cloth_remove,
    NOVACAP_OT_cloth_paint_pin,
    NOVACAP_OT_cloth_toggle_weight_paint,
    NOVACAP_OT_cloth_apply_settings,
    NOVACAP_OT_cloth_set_wind_preset,
    NOVACAP_OT_cloth_bake,
    NOVACAP_OT_cloth_quick_setup,
    NOVACAP_OT_cloth_clear_bake,
    NOVACAP_OT_cloth_remove_setup,
    NOVACAP_OT_cloth_toggle_preview,
    NOVACAP_OT_bodycol_toggle_preview,
    NOVACAP_OT_bodycol_clear_preview,
    NOVACAP_OT_bodycol_scan,
    NOVACAP_OT_bodycol_fix,
    NOVACAP_OT_bodycol_restore,
    NOVACAP_OT_hairgroom_generate_preset,
    NOVACAP_OT_hairgroom_convert_cards,
    NOVACAP_OT_hairgroom_add_empty,
    NOVACAP_OT_hairgroom_toggle_sculpt,
    NOVACAP_OT_hairgroom_apply_shader,
    NOVACAP_OT_hairgroom_setup_dynamics,
    NOVACAP_OT_hairgroom_bake_dynamics,
    NOVACAP_OT_hairgroom_clear_bake,
    NOVACAP_OT_hairgroom_paint_scalp,
    NOVACAP_OT_hairgroom_toggle_source,
    NOVACAP_OT_hairgroom_remove,
    VIEW3D_PT_novacap_autorig,
    VIEW3D_PT_novacap_hair_modify,
    VIEW3D_PT_novacap_cloth,
    VIEW3D_PT_novacap_body_collision,
    VIEW3D_PT_novacap_hair_groom,
)


def register():
    for cls in CLASSES:
        try:
            bpy.utils.register_class(cls)
        except ValueError:
            pass
    bpy.types.Scene.novacap_autorig = bpy.props.PointerProperty(type=NovaCapAutoRigProperties)
    register_marker_overlay()


def unregister():
    unregister_marker_overlay()
    if hasattr(bpy.types.Scene, "novacap_autorig"):
        del bpy.types.Scene.novacap_autorig
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
