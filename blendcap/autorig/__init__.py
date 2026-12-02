"""Nova Cap Smart Auto-Rigger package (Body, 30 Fingers, Face/Mouth & Dynamic Hair Rig + Physics)."""
from __future__ import annotations

import bpy

from .props import NovaCapHairMeshItem, NovaCapAutoRigProperties
from .markers import (
    NOVACAP_OT_autorig_detect_meshes,
    NOVACAP_OT_autorig_auto_markers,
    NOVACAP_OT_autorig_clear_markers,
    NOVACAP_OT_autorig_click_marker,
)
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
from .hair_physics import (
    NOVACAP_OT_autorig_bake_hair_physics,
    NOVACAP_OT_autorig_bake_hair_cloth,
    NOVACAP_OT_autorig_clear_hair_sim,
)
from .ui import NOVACAP_UL_hair_meshes, VIEW3D_PT_novacap_autorig

CLASSES = (
    NovaCapHairMeshItem,
    NovaCapAutoRigProperties,
    NOVACAP_UL_hair_meshes,
    NOVACAP_OT_autorig_detect_meshes,
    NOVACAP_OT_autorig_auto_markers,
    NOVACAP_OT_autorig_clear_markers,
    NOVACAP_OT_autorig_click_marker,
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
    NOVACAP_OT_autorig_bake_hair_physics,
    NOVACAP_OT_autorig_bake_hair_cloth,
    NOVACAP_OT_autorig_clear_hair_sim,
    VIEW3D_PT_novacap_autorig,
)


def register():
    for cls in CLASSES:
        try:
            bpy.utils.register_class(cls)
        except ValueError:
            pass
    bpy.types.Scene.novacap_autorig = bpy.props.PointerProperty(type=NovaCapAutoRigProperties)


def unregister():
    if hasattr(bpy.types.Scene, "novacap_autorig"):
        del bpy.types.Scene.novacap_autorig
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
