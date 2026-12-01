"""Nova Cap Smart Auto-Rigger package (Auto-Rig Pro style cursor markers -> Native Nova Cap Skeleton)."""
from __future__ import annotations

import bpy

from .props import NovaCapAutoRigProperties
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
from .ui import VIEW3D_PT_novacap_autorig

CLASSES = (
    NovaCapAutoRigProperties,
    NOVACAP_OT_autorig_detect_meshes,
    NOVACAP_OT_autorig_auto_markers,
    NOVACAP_OT_autorig_clear_markers,
    NOVACAP_OT_autorig_click_marker,
    NOVACAP_OT_autorig_generate,
    NOVACAP_OT_autorig_bind,
    NOVACAP_OT_autorig_link_retarget,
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
