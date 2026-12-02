"""Scene properties for the Nova Cap Smart Auto-Rigger (Body, Face, Fingers & Dynamic Hair)."""
import bpy


def _poll_mesh(self, obj):
    return obj is not None and obj.type == "MESH" and not obj.name.startswith("WGT-")


def _poll_hair_obj(self, obj):
    return obj is not None and obj.type in {"MESH", "CURVES"} and not obj.name.startswith("WGT-")


def _poll_armature(self, obj):
    return obj is not None and obj.type == "ARMATURE"


_HAIR_PHYSICS_PRESETS = {
    "PONYTAIL":   {"gravity": 1.00, "stiffness": 0.42, "damping": 0.22, "wind": 0.12},
    "LONG_SILKY": {"gravity": 1.10, "stiffness": 0.22, "damping": 0.18, "wind": 0.20},
    "BRAID":      {"gravity": 1.25, "stiffness": 0.55, "damping": 0.30, "wind": 0.06},
    "BANGS":      {"gravity": 0.65, "stiffness": 0.68, "damping": 0.35, "wind": 0.10},
}


def _on_hair_physics_preset_update(self, context):
    preset = _HAIR_PHYSICS_PRESETS.get(self.hair_physics_preset)
    if not preset:
        return
    self.hair_gravity = preset["gravity"]
    self.hair_stiffness = preset["stiffness"]
    self.hair_damping = preset["damping"]
    self.hair_wind_strength = preset["wind"]


class NovaCapHairMeshItem(bpy.types.PropertyGroup):
    """One hair mesh or Blender Curves hair object attached to the character."""

    mesh: bpy.props.PointerProperty(  # type: ignore
        name="Hair Object",
        type=bpy.types.Object,
        poll=_poll_hair_obj,
        description="Hair mesh (cards/ponytail/bangs/scalp) or Blender Curves hair object",
    )


class NovaCapHairChainItem(bpy.types.PropertyGroup):
    """Per-chain hair simulation & modification settings (discovered from Hair_* bones)."""

    chain_name: bpy.props.StringProperty(  # type: ignore
        name="Chain",
        default="",
        description="Discovered Hair_* bone chain identifier",
    )
    bone_count: bpy.props.IntProperty(  # type: ignore
        name="Bones",
        default=0,
    )
    enabled: bpy.props.BoolProperty(  # type: ignore
        name="Simulate",
        default=True,
        description="Include this hair chain when simulating & modifying hair physics",
    )
    stiffness_mult: bpy.props.FloatProperty(  # type: ignore
        name="Stiffness ×",
        default=1.0,
        min=0.1,
        max=3.0,
        description="Per-chain stiffness multiplier relative to global Stiffness",
    )
    gravity_mult: bpy.props.FloatProperty(  # type: ignore
        name="Gravity ×",
        default=1.0,
        min=0.0,
        max=3.0,
        description="Per-chain gravity multiplier relative to global Gravity",
    )


class NovaCapAutoRigProperties(bpy.types.PropertyGroup):
    """Per-scene settings for Nova Cap Smart Marker Auto-Rigging."""

    # --- Step 1: Character Meshes ---
    body_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Body Mesh",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Main character body mesh (with head & hands)",
    )

    eye_mode: bpy.props.EnumProperty(  # type: ignore
        name="Eyes Mode",
        items=[
            ("COMBINED", "Combined (1 Mesh)", "One mesh object containing both left and right eyes"),
            ("SEPARATE", "Separate (L & R)", "Two separate mesh objects for left and right eyes"),
            ("NONE", "None / In Body", "No separate eye meshes"),
        ],
        default="COMBINED",
        description="Whether both eyes are in one mesh or two separate meshes",
    )
    eye_combined_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Eyes Mesh",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Single mesh object containing both Left and Right eyes",
    )
    eye_left_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Left Eye (+X)",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Separate Left Eye mesh (+X side in standard -Y facing character)",
    )
    eye_right_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Right Eye (-X)",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Separate Right Eye mesh (-X side in standard -Y facing character)",
    )

    teeth_mode: bpy.props.EnumProperty(  # type: ignore
        name="Teeth Mode",
        items=[
            ("COMBINED", "Combined (1 Mesh)", "One mesh object containing both upper and lower teeth"),
            ("SEPARATE", "Separate (Up & Low)", "Two separate mesh objects for upper and lower teeth"),
            ("NONE", "None", "No separate teeth meshes"),
        ],
        default="COMBINED",
        description="Whether upper and lower teeth share one mesh or are separate objects",
    )
    teeth_combined_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Teeth Mesh",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Single mesh object containing both Upper and Lower teeth",
    )
    teeth_upper_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Upper Teeth",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Separate Upper Teeth mesh (follows Head)",
    )
    teeth_lower_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Lower Teeth",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Separate Lower Teeth mesh (follows Jaw)",
    )

    tongue_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Tongue Mesh",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Optional Tongue mesh (rigged with 3-bone smooth Tongue chain)",
    )

    # --- Dedicated Multi-Mesh & Curves Hair Setup ---
    hair_meshes: bpy.props.CollectionProperty(  # type: ignore
        type=NovaCapHairMeshItem,
        name="Hair Objects",
        description="One or more hair meshes (scalp, ponytail, pigtails, bangs, braids) or Blender Curves hair objects",
    )
    hair_meshes_index: bpy.props.IntProperty(  # type: ignore
        name="Active Hair Index",
        default=0,
    )

    # --- Step 2: Smart Markers ---
    use_symmetry: bpy.props.BoolProperty(  # type: ignore
        name="X-Mirror Symmetry",
        default=True,
        description="Automatically mirror Left/Right markers across the character center plane",
    )
    snap_to_volume: bpy.props.BoolProperty(  # type: ignore
        name="Center Inside Limb",
        default=True,
        description="When clicking body joints (Neck, Shoulder, Wrist, Pelvis, Ankle), center depth inside the mesh thickness",
    )
    show_finger_markers: bpy.props.BoolProperty(  # type: ignore
        name="Finger Markers",
        default=False,
        description="Show per-finger cursor placement buttons",
    )
    show_face_markers: bpy.props.BoolProperty(  # type: ignore
        name="Face Markers",
        default=False,
        description="Show facial landmark cursor placement buttons",
    )

    # --- Step 3: Rig & Skinning Options ---
    rig_name: bpy.props.StringProperty(  # type: ignore
        name="Rig Name",
        default="NovaCap_Rig",
        description="Name of the generated Nova Cap armature",
    )
    generated_rig: bpy.props.PointerProperty(  # type: ignore
        name="Generated Rig",
        type=bpy.types.Object,
        poll=_poll_armature,
        description="Active Nova Cap armature generated by Smart Auto-Rig",
    )
    include_fingers: bpy.props.BoolProperty(  # type: ignore
        name="30 Finger Bones",
        default=True,
        description="Generate exact Nova Cap 30-bone finger rig (Thumb/Index/Middle/Ring/Pinky 1-3 L/R)",
    )
    include_face_rig: bpy.props.BoolProperty(  # type: ignore
        name="Full Facial Rig",
        default=True,
        description="Generate native Nova Cap facial deform bones (Jaw, Eyes, Teeth, Tongue, Lids, Brows, Lips, Cheeks, Nose)",
    )
    include_hair_rig: bpy.props.BoolProperty(  # type: ignore
        name="Hair Bone Chains",
        default=True,
        description="Generate dynamic Hair bone chains parented to Head (ponytail, pigtails, long hair, bangs) for physics & secondary motion",
    )
    bind_extra_meshes: bpy.props.BoolProperty(  # type: ignore
        name="Auto-Bind Clothes / Brows",
        default=True,
        description="Automatically bind remaining visible character meshes (clothing, brows, tearlines, eye occlusion)",
    )
    clean_old_armatures: bpy.props.BoolProperty(  # type: ignore
        name="Clean Old Armatures",
        default=True,
        description="Remove stale/duplicate Armature modifiers on character meshes before binding to Nova Cap Rig",
    )
    auto_link_retarget: bpy.props.BoolProperty(  # type: ignore
        name="Auto-Link 1:1 Retarget Target",
        default=True,
        description="Immediately set the generated rig as Nova Cap's Retarget Target with the 1:1 native bone map",
    )

    # --- Step 4: Women's Hair Rigging & Built-In Physics Simulation ---
    show_hair_section: bpy.props.BoolProperty(  # type: ignore
        name="Hair Rig & Physics",
        default=True,
        description="Expand dedicated Hair bone chain rigging & real-time physics simulator",
    )
    hair_style: bpy.props.EnumProperty(  # type: ignore
        name="Hair Style",
        items=[
            ("AUTO", "Auto-Detect Style", "Automatically fit hair bone chains from your hair meshes (ponytail, twin tails, long flowing, bangs)"),
            ("PONYTAIL", "Ponytail (Back Tail)", "Scalp locked to Head + dynamic multi-bone Ponytail chain behind the head"),
            ("TWINTAILS", "Twin Tails / Pigtails", "Scalp locked to Head + mirrored Left & Right dynamic tail chains"),
            ("LONG_FLOWING", "Long Flowing Hair", "5 dynamic chains (Back Center, Back L/R, Side L/R) draping naturally over both shoulders"),
            ("BANGS_AND_BACK", "Bangs + Back / Ponytail", "Dynamic front bangs chains + back ponytail/long-hair chain"),
            ("SCALP_ONLY", "Short / Scalp Lock Only", "Lock hair 100% rigidly to Head with zero extra chains (best for short hair/buns)"),
        ],
        default="AUTO",
        description="Hair bone chain preset auto-fitted to your hair meshes",
    )
    hair_chain_segments: bpy.props.IntProperty(  # type: ignore
        name="Segments",
        default=5,
        min=2,
        max=8,
        description="Number of bones per hair chain (more segments = smoother curves)",
    )
    hair_mirror_draw: bpy.props.BoolProperty(  # type: ignore
        name="X-Mirror Chain",
        default=False,
        description="Mirror custom drawn hair chains across the character X center plane (great for pigtails & side locks)",
    )
    hair_physics_preset: bpy.props.EnumProperty(  # type: ignore
        name="Physics Preset",
        items=[
            ("PONYTAIL", "Bouncy Ponytail", "Lively ponytail whip & bounce with natural settle"),
            ("LONG_SILKY", "Silky Long Hair", "Soft, flowing, airy drape for long loose women's hair"),
            ("BRAID", "Heavy Braid", "Heavier gravity with firmer stiffness & low flutter"),
            ("BANGS", "Soft Bangs", "Subtle, controlled forehead sway that stays neatly framed"),
            ("CUSTOM", "Custom", "Use custom gravity, stiffness, damping, and wind values below"),
        ],
        default="PONYTAIL",
        update=_on_hair_physics_preset_update,
        description="One-click physical hair behavior preset",
    )
    hair_gravity: bpy.props.FloatProperty(  # type: ignore
        name="Gravity",
        default=1.0,
        min=0.0,
        max=3.0,
        description="Gravity multiplier pulling hair downward (1.0 = Earth 9.81 m/s²)",
    )
    hair_stiffness: bpy.props.FloatProperty(  # type: ignore
        name="Stiffness",
        default=0.42,
        min=0.02,
        max=0.95,
        description="How strongly hair springs back toward its sculpted rest shape",
    )
    hair_damping: bpy.props.FloatProperty(  # type: ignore
        name="Damping",
        default=0.22,
        min=0.02,
        max=0.95,
        description="Air drag & internal friction (higher = settles faster with less bounce)",
    )
    hair_wind_strength: bpy.props.FloatProperty(  # type: ignore
        name="Wind",
        default=0.12,
        min=0.0,
        max=3.0,
        description="Optional ambient wind gust strength",
    )
    hair_wind_dir: bpy.props.FloatVectorProperty(  # type: ignore
        name="Wind Direction",
        size=3,
        default=(0.75, 0.65, 0.0),
        description="World-space wind breeze direction",
    )
    hair_body_collision: bpy.props.BoolProperty(  # type: ignore
        name="Body / Shoulder Collision",
        default=True,
        description="Prevent hair chains from clipping into Head, Neck, Chest/Back, and Shoulders",
    )
    hair_collision_margin: bpy.props.FloatProperty(  # type: ignore
        name="Collision Margin",
        default=0.015,
        min=0.0,
        max=0.08,
        subtype="DISTANCE",
        description="Extra cushion distance outside head/neck/shoulder collision capsules",
    )
    hair_substeps: bpy.props.IntProperty(  # type: ignore
        name="Substeps",
        default=4,
        min=1,
        max=10,
        description="Physics substeps per frame (higher = smoother stability during fast head turns)",
    )

    # --- Hair Modification Panel Properties ---
    hair_chains: bpy.props.CollectionProperty(  # type: ignore
        type=NovaCapHairChainItem,
        name="Hair Chains",
        description="Per-chain physics & modification overrides for Hair_* chains",
    )
    hair_chains_index: bpy.props.IntProperty(  # type: ignore
        name="Active Chain Index",
        default=0,
    )
    hair_use_custom_range: bpy.props.BoolProperty(  # type: ignore
        name="Custom Frame Range",
        default=False,
        description="Simulate & bake hair only across a custom Start/End frame range instead of the full scene timeline",
    )
    hair_frame_start: bpy.props.IntProperty(  # type: ignore
        name="Start",
        default=1,
        min=0,
        description="Custom simulation start frame",
    )
    hair_frame_end: bpy.props.IntProperty(  # type: ignore
        name="End",
        default=250,
        min=1,
        description="Custom simulation end frame",
    )
    hair_max_bend_deg: bpy.props.FloatProperty(  # type: ignore
        name="Max Bend (°)",
        default=74.0,
        min=10.0,
        max=120.0,
        precision=1,
        description="Maximum bend cone angle in degrees for main hair chains relative to sculpted rest pose",
    )
    hair_bangs_bend_deg: bpy.props.FloatProperty(  # type: ignore
        name="Bangs Bend (°)",
        default=40.0,
        min=5.0,
        max=90.0,
        precision=1,
        description="Maximum bend cone angle in degrees for bangs/fringe chains",
    )
    hair_wind_turbulence: bpy.props.FloatProperty(  # type: ignore
        name="Wind Gusts",
        default=0.40,
        min=0.0,
        max=2.0,
        description="Organic gust turbulence modulation on wind force",
    )
    hair_root_pin: bpy.props.FloatProperty(  # type: ignore
        name="Root Pin",
        default=1.0,
        min=0.2,
        max=2.5,
        description="Extra spring stiffness near the scalp root (higher = tighter hairline, looser tips)",
    )
    # Post-bake animation curve modifiers (instant tweaks without re-simulating!)
    hair_mod_amplitude: bpy.props.FloatProperty(  # type: ignore
        name="Motion Scale",
        default=1.0,
        min=0.0,
        max=2.5,
        description="Scale baked hair rotation amplitude (0.5 = subtler motion, 1.5 = bigger bounce)",
    )
    hair_mod_smooth_passes: bpy.props.IntProperty(  # type: ignore
        name="Smooth Passes",
        default=2,
        min=1,
        max=12,
        description="Number of quaternion smoothing passes on baked hair keyframes",
    )
    hair_mod_time_shift: bpy.props.IntProperty(  # type: ignore
        name="Time Shift (f)",
        default=0,
        min=-30,
        max=30,
        description="Shift baked hair keyframes forward (+) or backward (-) in frames to tune drag/follow-through",
    )
    hair_mod_tip_whip: bpy.props.FloatProperty(  # type: ignore
        name="Tip Whip",
        default=1.25,
        min=0.4,
        max=2.5,
        description="Progressive root-to-tip rotation taper multiplier (higher = livelier hair tips)",
    )
    # Live non-destructive hair mesh deformation smoothing & volume
    hair_mesh_corrective_smooth: bpy.props.FloatProperty(  # type: ignore
        name="Bend Smooth",
        default=0.50,
        min=0.0,
        max=1.0,
        description="Corrective Smooth strength on assigned hair meshes to eliminate sharp kinks on deep bends",
    )
    hair_mesh_volume_offset: bpy.props.FloatProperty(  # type: ignore
        name="Volume Inflate",
        default=0.0,
        min=-0.02,
        max=0.03,
        subtype="DISTANCE",
        description="Subtle outward/inward Displace volume adjustment on assigned hair meshes (0 = unchanged)",
    )

    status_message: bpy.props.StringProperty(  # type: ignore
        name="Status",
        default="",
    )
