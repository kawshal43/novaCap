"""Scene properties for the Nova Cap Smart Auto-Rigger (Body, Face, Fingers & Dynamic Hair)."""
import bpy


def _poll_mesh(self, obj):
    return obj is not None and obj.type == "MESH" and not obj.name.startswith("WGT-")


def _poll_hair_obj(self, obj):
    return obj is not None and obj.type in {"MESH", "CURVES"} and not obj.name.startswith("WGT-")


def _poll_armature(self, obj):
    return obj is not None and obj.type == "ARMATURE"


def _poll_curves(self, obj):
    return obj is not None and obj.type == "CURVES"


def _on_hairgroom_mod_update(self, context):
    """Live-update procedural Hair Groom Geometry Nodes modifiers when a slider changes."""
    try:
        from .hair_groom import live_update_active_groom
        live_update_active_groom(context, props=self)
    except Exception:
        pass


def _on_hairgroom_shader_update(self, context):
    """Live-update dual-output film hair material when shader preset, color, or roughness changes."""
    try:
        from .hair_groom import live_update_active_shader
        live_update_active_shader(context, props=self)
    except Exception:
        pass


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


_HAIR_ACCURACY_PRESETS = {
    "FAST":     {"chains": 8,  "segments": 4, "bbones": False, "bbone_segs": 4},
    "BALANCED": {"chains": 20, "segments": 6, "bbones": True,  "bbone_segs": 6},
    "FILM":     {"chains": 45, "segments": 8, "bbones": True,  "bbone_segs": 8},
}


def _on_hair_accuracy_preset_update(self, context):
    preset = _HAIR_ACCURACY_PRESETS.get(self.hair_accuracy_preset)
    if not preset:
        return
    self.hair_target_chains = preset["chains"]
    self.hair_chain_segments = preset["segments"]
    self.hair_use_bbones = preset["bbones"]
    self.hair_bbone_segments = preset["bbone_segs"]


def _on_cloth_polish_update(self, context):
    """Live-update non-destructive Safety Shield gap & Wrinkle Smooth iterations on configured cloth."""
    try:
        from .cloth_sim import CLOTH_SHIELD_MOD_NAME, CLOTH_SMOOTH_MOD_NAME, get_assigned_cloth_items
        for it in get_assigned_cloth_items(self, enabled_only=False):
            obj = it.obj
            sh = obj.modifiers.get(CLOTH_SHIELD_MOD_NAME)
            if sh is not None:
                sh.offset = max(0.001, float(self.cloth_shield_offset))
                sh.show_viewport = bool(self.cloth_safety_shield)
                sh.show_render = bool(self.cloth_safety_shield)
            sm = obj.modifiers.get(CLOTH_SMOOTH_MOD_NAME)
            if sm is not None:
                iters = int(self.cloth_smooth_iterations)
                sm.iterations = max(0, iters)
                sm.show_viewport = iters > 0
                sm.show_render = iters > 0
    except Exception:
        pass


def _on_bodycol_preview_update(self, context):
    """Live-refresh wireframe body collider preview bubbles when margin/head padding changes."""
    try:
        from .body_collision import (
            build_body_colliders,
            build_collider_preview,
            has_collider_preview,
            resolve_collision_targets,
        )
        if not has_collider_preview(context.scene):
            return
        arm, body = resolve_collision_targets(context)
        if arm is not None:
            cols = build_body_colliders(context, arm, body, props=self)
            build_collider_preview(context, arm, cols)
    except Exception:
        pass


class NovaCapClothItem(bpy.types.PropertyGroup):
    """One garment mesh configured for Studio Cloth Simulation."""

    obj: bpy.props.PointerProperty(  # type: ignore
        name="Garment",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Clothing mesh object (dress, skirt, jacket, cape, shirt, pants)",
    )
    enabled: bpy.props.BoolProperty(  # type: ignore
        name="Enable",
        default=True,
        description="Include this garment when painting pins and baking cloth simulation",
    )
    garment_type: bpy.props.EnumProperty(  # type: ignore
        name="Type",
        items=[
            ("DRESS", "Dress", "Bodice & waist pinned -> smooth free-flowing skirt below"),
            ("SKIRT", "Skirt", "Top waistband pinned -> full free-flowing skirt"),
            ("CAPE", "Cape / Scarf", "Collar / shoulder clasp pinned -> flowing drape behind"),
            ("JACKET", "Jacket / Coat", "Shoulders & upper back pinned -> free lapels & coat tails"),
            ("SHIRT", "Shirt / Top", "Collar & shoulders pinned -> relaxed torso & free hem"),
            ("PANTS", "Pants / Shorts", "Waistband pinned + hip guide -> free legs colliding with thighs"),
            ("CUSTOM", "Custom", "Pure skin-distance pinning (tight areas pinned, loose areas free)"),
        ],
        default="DRESS",
        description="Garment category used for smart Auto-Pin mask generation",
    )
    fabric_preset: bpy.props.EnumProperty(  # type: ignore
        name="Fabric",
        items=[
            ("COTTON_DRESS", "Cotton Dress", "Balanced crisp drape ideal for dresses and skirts"),
            ("SILK_CHIFFON", "Silk / Chiffon", "Ultra-light airy fabric with lively ripples"),
            ("LINEN_SHIRT", "Linen / Shirt", "Natural mid-weight drape for shirts and blouses"),
            ("DENIM_COAT", "Denim / Coat", "Heavy structured fabric with strong bending resistance"),
            ("CAPE_CLOAK", "Cape / Cloak", "Dramatic sweep that catches breeze and motion"),
            ("SOFT_KNIT", "Soft Knit", "Cozy flexible knit/sweater drape"),
            ("LEATHER", "Leather", "Stiff structured leather with subtle flex"),
        ],
        default="COTTON_DRESS",
        description="Calibrated physical material preset for this garment",
    )
    layer_order: bpy.props.IntProperty(  # type: ignore
        name="Layer",
        default=0,
        min=0,
        max=2,
        description="Clothing layer order: 0 = Inner (dress/shirt/pants), 1 = Middle (vest/apron), 2 = Outer (jacket/cape)",
    )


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
    show_marker_layout: bpy.props.BoolProperty(  # type: ignore
        name="Body Marker Map",
        default=True,
        description="Show visual interactive humanoid marker layout diagram in Step 2",
    )
    show_marker_overlay: bpy.props.BoolProperty(  # type: ignore
        name="3D Highlight & Guide Lines",
        default=True,
        description="Highlight clicked Smart Marker with glowing reticle, floating name label & skeleton guide lines in 3D Viewport",
    )
    show_all_marker_names: bpy.props.BoolProperty(  # type: ignore
        name="Show All Names",
        default=False,
        description="Display floating name tags on all main body Smart Markers (otherwise shows name on the clicked/selected marker)",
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
        name="Bones / Chain",
        default=6,
        min=2,
        max=12,
        description="Number of bones per hair chain (more segments = smoother curves)",
    )
    # --- Studio Hair Rigging Wizard (Select -> Auto Mobility Paint -> Card Curves -> Build) ---
    hair_wizard_step: bpy.props.IntProperty(  # type: ignore
        name="Hair Wizard Step",
        default=1,
        min=1,
        max=4,
        description="Current guided step in the Studio Hair Rigging Wizard (1=Select, 2=Paint Mask, 3=Guide Curves, 4=Rig & Sim)",
    )
    hair_source_collection: bpy.props.PointerProperty(  # type: ignore
        name="Hair Collection",
        type=bpy.types.Collection,
        description="Optional Collection containing multiple hair meshes/cards to rig together",
    )
    hair_mask_scalp_margin: bpy.props.FloatProperty(  # type: ignore
        name="Scalp Lock",
        default=0.014,
        min=0.0,
        max=0.08,
        subtype="DISTANCE",
        description="Distance from skull/head surface auto-painted solid Blue (0.0 = 100% locked to Head)",
    )
    hair_mask_falloff: bpy.props.FloatProperty(  # type: ignore
        name="Fade Length",
        default=0.075,
        min=0.01,
        max=0.35,
        subtype="DISTANCE",
        description="Distance over which Blue smoothly fades through Green to Red (1.0 = fully free hair)",
    )
    hair_mask_threshold: bpy.props.FloatProperty(  # type: ignore
        name="Active Cutoff",
        default=0.12,
        min=0.02,
        max=0.80,
        description="Minimum mobility weight for a hair card/region to receive animated guide curves & bones",
    )
    hair_accuracy_preset: bpy.props.EnumProperty(  # type: ignore
        name="Detail Preset",
        items=[
            ("FAST", "Fast / Game (8 chains)", "Lightweight clump chains for fast playback and game-engine export"),
            ("BALANCED", "Balanced (20 chains + B-Bones)", "Natural multi-strand hair flow with Bendy Bones & fast baking"),
            ("FILM", "Film Accuracy (45 chains + B-Bones)", "Maximum per-card strand fidelity, outer flyaways & silky B-Bones"),
            ("CUSTOM", "Custom", "Use custom Target Chains, Bones/Chain & Bendy Bone settings"),
        ],
        default="BALANCED",
        update=_on_hair_accuracy_preset_update,
        description="Choose chain density & accuracy level when auto-detecting hair cards into guide curves",
    )
    hair_target_chains: bpy.props.IntProperty(  # type: ignore
        name="Target Chains",
        default=20,
        min=1,
        max=120,
        description="Target number of guide curves / bone chains (uses 1:1 per card when fewer cards are detected)",
    )
    hair_use_bbones: bpy.props.BoolProperty(  # type: ignore
        name="Bendy Bones",
        default=True,
        description="Enable smooth multi-segment Blender Bendy Bones on Hair_* chains (eliminates polygonal kinks)",
    )
    hair_bbone_segments: bpy.props.IntProperty(  # type: ignore
        name="B-Bone Segs",
        default=6,
        min=2,
        max=16,
        description="Number of smooth spline subdivisions inside each Hair_* Bendy Bone",
    )
    hair_outside_surface_shield: bpy.props.BoolProperty(  # type: ignore
        name="0% Clip Shield",
        default=True,
        description="Attach non-destructive Outside-Surface Shrinkwrap + Corrective Smooth shield so 0% of hair vertices enter face/body/hands",
    )
    hair_shield_offset: bpy.props.FloatProperty(  # type: ignore
        name="Shield Gap",
        default=0.003,
        min=0.0005,
        max=0.02,
        subtype="DISTANCE",
        description="Minimum clearance gap maintained outside the face/body/hands by the zero-clip safety shield",
    )
    hair_detected_cards_count: bpy.props.IntProperty(  # type: ignore
        name="Detected Hair Cards",
        default=0,
        min=0,
        description="Number of active hair-card islands detected in the last card scan",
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
        default=5,
        min=1,
        max=12,
        description="Physics substeps per frame (higher = smoother stability & zero hand tunneling)",
    )
    # --- Film-Grade Natural Hair Physics Controls ---
    hair_preroll_frames: bpy.props.IntProperty(  # type: ignore
        name="Pre-Roll (f)",
        default=18,
        min=0,
        max=60,
        description="Automatic gravity-settling warm-up frames before Start Frame (prevents frame-1 drop/pop)",
    )
    hair_mesh_surface_collision: bpy.props.BoolProperty(  # type: ignore
        name="Face/Body/Hands BVH",
        default=True,
        description="Exact animated mesh surface collision against face, nose, cheeks, neck, shoulders, torso & moving hands",
    )
    hair_self_collision: bpy.props.BoolProperty(  # type: ignore
        name="Hair Self-Collision",
        default=True,
        description="Strand-to-strand repulsion so hair locks stack with real volume instead of slicing through each other",
    )
    hair_self_collision_radius: bpy.props.FloatProperty(  # type: ignore
        name="Strand Radius",
        default=0.012,
        min=0.002,
        max=0.05,
        subtype="DISTANCE",
        description="Minimum physical separation radius between neighboring hair chains",
    )
    hair_cohesion: bpy.props.FloatProperty(  # type: ignore
        name="Strand Cohesion",
        default=0.32,
        min=0.0,
        max=1.0,
        description="Vellum-style soft clumping between adjacent hair chains (keeps volume cohesive while tips break apart naturally)",
    )
    hair_air_drag_aniso: bpy.props.FloatProperty(  # type: ignore
        name="Silky Air Drag",
        default=0.45,
        min=0.0,
        max=1.0,
        description="Anisotropic perpendicular air drag for floating silk follow-through during jumps, turns & dance spins",
    )
    hair_twist_coupling: bpy.props.FloatProperty(  # type: ignore
        name="Natural Twist",
        default=0.35,
        min=0.0,
        max=1.0,
        description="Subtle axial roll/twist when hair ribbons swing sideways (eliminates stiff cardboard look)",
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

    # =====================================================================
    # Studio Cloth Simulation Properties (Dedicated Cloth Simulation Panel)
    # =====================================================================
    cloth_meshes: bpy.props.CollectionProperty(type=NovaCapClothItem)  # type: ignore
    cloth_meshes_index: bpy.props.IntProperty(default=0)  # type: ignore

    cloth_quality: bpy.props.EnumProperty(  # type: ignore
        name="Quality",
        items=[
            ("FAST", "Fast Preview", "5 quality steps — quick preview of garment motion"),
            ("BALANCED", "Studio Balanced", "10 quality steps — clean folds & solid leg collision (recommended)"),
            ("FILM", "Film High", "16 quality steps — dense fine wrinkles & high-speed kick collision"),
        ],
        default="BALANCED",
        description="Cloth solver quality & collision precision",
    )
    cloth_proxy_mode: bpy.props.EnumProperty(  # type: ignore
        name="Mesh Mode",
        items=[
            ("AUTO", "Auto Proxy", "Simulate directly on thin garments; auto-build clean single-layer proxy cage for thick/buttoned/high-poly clothes"),
            ("DIRECT", "Direct Mesh", "Always run Cloth modifier directly on the garment mesh (above Solidify/Subsurf)"),
            ("FORCE_PROXY", "Force Proxy Cage", "Always simulate a clean single-layer proxy cage and bind the real garment via Surface Deform"),
        ],
        default="AUTO",
        description="How to handle thick, double-sided, or detailed garments with buttons & trim",
    )
    cloth_waist_offset: bpy.props.FloatProperty(  # type: ignore
        name="Waist Offset",
        default=0.0,
        min=-0.15,
        max=0.15,
        description="Shift Dress Auto-Pin waist cutoff up (+) or down (-) relative to character height",
    )
    cloth_pin_transition: bpy.props.FloatProperty(  # type: ignore
        name="Pin Fade",
        default=0.45,
        min=0.10,
        max=1.00,
        description="Softness of the pinned-to-free cloth transition band (prevents harsh waist creases)",
    )
    cloth_pin_stiffness: bpy.props.FloatProperty(  # type: ignore
        name="Pin Stiffness",
        default=1.0,
        min=0.1,
        max=5.0,
        description="How tightly pinned vertices track the character rig (1.0 = natural lock)",
    )
    cloth_body_collision: bpy.props.BoolProperty(  # type: ignore
        name="Body & Hand Coll.",
        default=True,
        description="Collide cloth against animated body, legs, thighs, arms & hands (plus inner cloth layers)",
    )
    cloth_self_collision: bpy.props.BoolProperty(  # type: ignore
        name="Self-Collision",
        default=True,
        description="Prevent skirt pleats and cape folds from intersecting through themselves",
    )
    cloth_safety_shield: bpy.props.BoolProperty(  # type: ignore
        name="0% Clip Shield",
        default=True,
        update=_on_cloth_polish_update,
        description="Non-destructive Outside-only Shrinkwrap safety shield so knees/thighs/hands never poke through cloth (0.00mm distortion on free folds)",
    )
    cloth_shield_offset: bpy.props.FloatProperty(  # type: ignore
        name="Shield Gap",
        default=0.003,
        min=0.001,
        max=0.025,
        subtype="DISTANCE",
        update=_on_cloth_polish_update,
        description="Minimum skin clearance enforced by the 0%-Clip Safety Shield",
    )
    cloth_smooth_iterations: bpy.props.IntProperty(  # type: ignore
        name="Wrinkle Smooth",
        default=4,
        min=0,
        max=20,
        update=_on_cloth_polish_update,
        description="Non-destructive Corrective Smooth (ORCO) passes to polish simulated cloth wrinkles (0 = off)",
    )
    cloth_gravity_scale: bpy.props.FloatProperty(  # type: ignore
        name="Gravity",
        default=1.0,
        min=0.0,
        max=2.5,
        description="Gravity weight on cloth simulation (1.0 = Earth gravity)",
    )
    cloth_wind_strength: bpy.props.FloatProperty(  # type: ignore
        name="Wind Power",
        default=0.0,
        min=0.0,
        max=600.0,
        description="Isolated Nova Cap Cloth Wind force strength (0 = calm)",
    )
    cloth_wind_noise: bpy.props.FloatProperty(  # type: ignore
        name="Wind Gusts",
        default=1.8,
        min=0.0,
        max=10.0,
        description="Organic turbulence variation in cloth wind",
    )
    cloth_wind_dir_x: bpy.props.FloatProperty(name="Wind X°", default=82.0, min=-180.0, max=180.0)  # type: ignore
    cloth_wind_dir_y: bpy.props.FloatProperty(name="Wind Y°", default=0.0, min=-180.0, max=180.0)  # type: ignore
    cloth_wind_dir_z: bpy.props.FloatProperty(name="Wind Z°", default=-35.0, min=-180.0, max=180.0)  # type: ignore

    cloth_preroll_frames: bpy.props.IntProperty(  # type: ignore
        name="Pre-Roll (f)",
        default=12,
        min=0,
        max=60,
        description="Automatic Rest-to-Pose warm-up frames before Start Frame so cloth settles smoothly without frame-1 explosion",
    )
    cloth_use_custom_range: bpy.props.BoolProperty(  # type: ignore
        name="Custom Frame Range",
        default=False,
        description="Use custom Start/End frames for cloth baking instead of Scene Timeline range",
    )
    cloth_frame_start: bpy.props.IntProperty(name="Start", default=1, min=0, max=100000)  # type: ignore
    cloth_frame_end: bpy.props.IntProperty(name="End", default=120, min=1, max=100000)  # type: ignore

    # =====================================================================
    # Studio Body Self-Collision Cleaner (Standalone External Feature)
    # =====================================================================
    bodycol_rig: bpy.props.PointerProperty(  # type: ignore
        name="Target Rig",
        type=bpy.types.Object,
        poll=_poll_armature,
        description="Optional override Armature to clean (leave blank to auto-use Nova Cap Rig / active rig)",
    )
    bodycol_body_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Body Mesh",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Optional override Body Mesh used to auto-measure stylized head/torso/limb volumes",
    )
    bodycol_head: bpy.props.BoolProperty(  # type: ignore
        name="Head & Face",
        default=True,
        description="Prevent hands, wrists & forearms from penetrating the head, face, cheeks & neck",
    )
    bodycol_torso: bpy.props.BoolProperty(  # type: ignore
        name="Torso & Hips",
        default=True,
        description="Prevent hands, forearms & elbows from clipping through chest, belly, hips & thighs",
    )
    bodycol_arms: bpy.props.BoolProperty(  # type: ignore
        name="Arm vs Arm",
        default=True,
        description="Keep left and right hands/forearms from passing through each other",
    )
    bodycol_legs: bpy.props.BoolProperty(  # type: ignore
        name="Leg vs Leg",
        default=True,
        description="Keep left and right thighs, knees & shins from intersecting during crosses/spins",
    )
    bodycol_include_hair: bpy.props.BoolProperty(  # type: ignore
        name="Hair Volume",
        default=True,
        update=_on_bodycol_preview_update,
        description="Expand the Head safety bubble to include surrounding hair crown/side volume",
    )
    bodycol_floor: bpy.props.BoolProperty(  # type: ignore
        name="Floor Lock",
        default=False,
        description="Prevent feet and hands from dipping below Floor Z height",
    )
    bodycol_floor_z: bpy.props.FloatProperty(  # type: ignore
        name="Floor Z",
        default=0.0,
        min=-10.0,
        max=10.0,
        subtype="DISTANCE",
        description="Ground plane Z height enforced when Floor Lock is enabled",
    )
    bodycol_margin: bpy.props.FloatProperty(  # type: ignore
        name="Skin Margin",
        default=0.015,
        min=0.0,
        max=0.08,
        subtype="DISTANCE",
        update=_on_bodycol_preview_update,
        description="Minimum skin clearance gap maintained outside body colliders (scaled to character height)",
    )
    bodycol_head_pad: bpy.props.FloatProperty(  # type: ignore
        name="Head/Hair Pad",
        default=0.020,
        min=0.0,
        max=0.10,
        subtype="DISTANCE",
        update=_on_bodycol_preview_update,
        description="Extra cushion around big stylized heads & hair so hands arc gracefully around cheeks/curls",
    )
    bodycol_smooth_frames: bpy.props.IntProperty(  # type: ignore
        name="Smooth Arc (f)",
        default=5,
        min=0,
        max=16,
        description="Anticipation & ease-out arc window in frames (prevents robotic snapping near contact)",
    )
    bodycol_clavicle_assist: bpy.props.BoolProperty(  # type: ignore
        name="Clavicle Assist",
        default=True,
        description="Let shoulders shrug/rotate gently (<=11 deg) when arcing around a large stylized head",
    )
    bodycol_keep_hand_orient: bpy.props.BoolProperty(  # type: ignore
        name="Keep Hand Pose",
        default=True,
        description="Preserve natural wrist/hand orientation while the arm routes around the body",
    )
    bodycol_use_custom_range: bpy.props.BoolProperty(  # type: ignore
        name="Custom Frame Range",
        default=False,
        description="Clean self-collisions only within a custom Start/End range (preserves all keys outside range)",
    )
    bodycol_frame_start: bpy.props.IntProperty(name="Start", default=1, min=0, max=100000)  # type: ignore
    bodycol_frame_end: bpy.props.IntProperty(name="End", default=200, min=1, max=100000)  # type: ignore
    bodycol_last_scan: bpy.props.StringProperty(name="Last Scan", default="")  # type: ignore

    # =====================================================================
    # Hair Groom Studio Properties (Standalone Native Hair Curves + XPBD)
    # =====================================================================
    hairgroom_body_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Body / Scalp",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Optional override character Body/Head mesh (leave blank to auto-detect)",
    )
    hairgroom_active_curves: bpy.props.PointerProperty(  # type: ignore
        name="Active Groom",
        type=bpy.types.Object,
        poll=_poll_curves,
        description="Active Hair Curves groom edited by live sliders, shader & XPBD dynamics",
    )
    hairgroom_source_card: bpy.props.PointerProperty(  # type: ignore
        name="Source Hair Cards",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Existing hair-card mesh to hide or convert into real film Hair Curves",
    )
    hairgroom_collider_mesh: bpy.props.PointerProperty(  # type: ignore
        name="Extra Collider",
        type=bpy.types.Object,
        poll=_poll_mesh,
        description="Optional specific dress/garment mesh for XPBD hair collision (blank = auto-detect clothes)",
    )
    hairgroom_preset: bpy.props.EnumProperty(  # type: ignore
        name="Hairstyle",
        items=[
            ("LONG_WAVY", "Long Wavy (Hero)", "Voluminous cascading S-waves past chest/mid-back with natural parting & tendrils"),
            ("LONG_STRAIGHT", "Long Silky Straight", "Sleek glossy straight curtain reaching mid-back with feathered tips"),
            ("SHOULDER_BOB", "Shoulder Bob", "Chic layered chin-to-shoulder curved bob gently framing the jawline"),
            ("HIGH_PONYTAIL", "High Ponytail", "Smoothly gathered radial crown wrap with hair tie & bouncy wavy tail"),
            ("LOW_PONYTAIL", "Low Ponytail", "Soft parted sides gathered gracefully at the nape with flowing tail"),
            ("TWIN_TAILS", "Twin-Tails", "Center-parted symmetric radial wraps with hair ties & wavy pigtails"),
            ("LONG_BRAID", "Long Braid", "Sleek gathered scalp feeding into a lush intertwined 3-strand back braid"),
            ("CURLY_VOLUMINOUS", "Voluminous Curls", "Rich bouncy spiral ringlets forming a soft layered halo silhouette"),
            ("SHORT_PIXIE", "Short Layered / Pixie", "Modern textured layered short cut tapering around temples, ears & nape"),
        ],
        default="LONG_WAVY",
        description="Built-in sculpted hairstyle preset auto-fitted to the character's anatomical scalp",
    )
    hairgroom_part: bpy.props.EnumProperty(  # type: ignore
        name="Part",
        items=[
            ("CENTER", "Center", "Classic balanced center crown part"),
            ("LEFT", "Left", "Asymmetric part shifted toward character's left"),
            ("RIGHT", "Right", "Asymmetric part shifted toward character's right"),
            ("NONE", "Swept Back", "Smooth continuous backward flow with no hard part line"),
        ],
        default="CENTER",
        description="Crown hair parting line",
    )
    hairgroom_bangs: bpy.props.EnumProperty(  # type: ignore
        name="Bangs",
        items=[
            ("CURTAIN", "Curtain", "Soft center-parted swooping bangs framing the cheekbones (clears eyes)"),
            ("WISPY", "Wispy", "Airy feathered forehead wisps grazing right above the eyebrows"),
            ("FULL_STRAIGHT", "Full Rounded", "Classic soft rounded brow-skimming fringe hugging the forehead"),
            ("SIDE_SWEPT", "Side-Swept", "Elegant diagonal fringe sweeping across upper forehead into side locks"),
            ("NONE", "None", "Clean open forehead hairline"),
        ],
        default="CURTAIN",
        description="Front bangs / fringe overlay combined cleanly with any hairstyle preset",
    )
    hairgroom_length_scale: bpy.props.FloatProperty(  # type: ignore
        name="Length",
        default=1.0,
        min=0.45,
        max=1.75,
        description="Overall hairstyle length multiplier (applied when generating preset)",
    )
    hairgroom_volume: bpy.props.FloatProperty(  # type: ignore
        name="Volume",
        default=1.0,
        min=0.50,
        max=1.75,
        description="Crown root lift & layered 3D shell fullness (applied when generating preset)",
    )
    hairgroom_guide_count: bpy.props.IntProperty(  # type: ignore
        name="Guides",
        default=360,
        min=80,
        max=650,
        description="Number of scalp guide curves simulated by XPBD dynamics (320-420 recommended for film quality)",
    )
    hairgroom_seed: bpy.props.IntProperty(  # type: ignore
        name="Seed",
        default=42,
        min=0,
        max=9999,
        description="Random variation seed for scalp guide placement & organic waves",
    )
    hairgroom_hide_original: bpy.props.BoolProperty(  # type: ignore
        name="Hide Old Hair",
        default=True,
        description="Non-destructively hide the character's original hair-card mesh when adding real Hair Curves",
    )
    hairgroom_add_ties: bpy.props.BoolProperty(  # type: ignore
        name="Hair Ties",
        default=True,
        description="Add matching fabric scrunchy/hair-tie rings for Ponytail, Twin-Tails & Braid presets",
    )
    hairgroom_auto_dynamics: bpy.props.BoolProperty(  # type: ignore
        name="Auto Dynamics",
        default=False,
        description="Automatically enable Blender 5.2 XPBD Hair Dynamics right after generating hair",
    )

    # Live non-destructive groom sliders
    hairgroom_density: bpy.props.FloatProperty(  # type: ignore
        name="Render Density",
        default=1.0,
        min=0.15,
        max=2.0,
        update=_on_hairgroom_mod_update,
        description="Render strand count multiplier (~35k strands at 1.0x; stays lightweight in viewport)",
    )
    hairgroom_viewport_ratio: bpy.props.FloatProperty(  # type: ignore
        name="Viewport %",
        default=0.35,
        min=0.05,
        max=1.0,
        subtype="FACTOR",
        update=_on_hairgroom_mod_update,
        description="Fraction of render strands shown in 3D viewport for fast interactive playback (F12 always renders 100%)",
    )
    hairgroom_spread: bpy.props.FloatProperty(  # type: ignore
        name="Lock Spread",
        default=1.0,
        min=0.30,
        max=2.0,
        update=_on_hairgroom_mod_update,
        description="Root bundle spread radius around each guide curve",
    )
    hairgroom_thickness_mm: bpy.props.FloatProperty(  # type: ignore
        name="Thick (mm)",
        default=0.46,
        min=0.12,
        max=2.50,
        update=_on_hairgroom_mod_update,
        description="Strand root radius in millimeters (auto-scaled to character head size)",
    )
    hairgroom_tip_taper: bpy.props.FloatProperty(  # type: ignore
        name="Tip Taper",
        default=0.10,
        min=0.02,
        max=0.80,
        subtype="FACTOR",
        update=_on_hairgroom_mod_update,
        description="Tip radius fraction relative to root (lower = softer wispy salon ends)",
    )
    hairgroom_clump: bpy.props.FloatProperty(  # type: ignore
        name="Clump",
        default=0.42,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_hairgroom_mod_update,
        description="Macro & micro lock clumping strength (gives rich Pixar lock definition)",
    )
    hairgroom_curl: bpy.props.FloatProperty(  # type: ignore
        name="Curl / Wave",
        default=0.22,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_hairgroom_mod_update,
        description="Spiral curl / wave intensity starting softly below the roots",
    )
    hairgroom_curl_freq: bpy.props.FloatProperty(  # type: ignore
        name="Wave Freq",
        default=2.4,
        min=0.3,
        max=10.0,
        update=_on_hairgroom_mod_update,
        description="Number of wave/curl turns along the strand length",
    )
    hairgroom_noise: bpy.props.FloatProperty(  # type: ignore
        name="Flow Noise",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_hairgroom_mod_update,
        description="Organic 3D noise variation breaking up uniform strands",
    )
    hairgroom_frizz: bpy.props.FloatProperty(  # type: ignore
        name="Flyaways",
        default=0.35,
        min=0.0,
        max=2.0,
        update=_on_hairgroom_mod_update,
        description="Fine natural flyaway frizz that catches cinematic rim lighting",
    )
    hairgroom_smooth: bpy.props.IntProperty(  # type: ignore
        name="Smooth",
        default=2,
        min=0,
        max=10,
        update=_on_hairgroom_mod_update,
        description="Gentle length-preserving curve smoothing iterations",
    )

    # Dual-output Film Hair Shader properties
    hairgroom_shader: bpy.props.EnumProperty(  # type: ignore
        name="Hair Color",
        items=[
            ("GOLDEN_BLONDE", "Golden Blonde", "Warm sunlit Pixar blonde with soft honey roots"),
            ("HONEY_BROWN", "Honey Brown", "Warm caramel-chestnut brown with golden highlights"),
            ("CHOCOLATE_BROWN", "Chocolate Brown", "Rich glossy medium-dark brown"),
            ("DARK_ESPRESSO", "Dark Espresso", "Deep natural near-black brown with warm sheen"),
            ("JET_BLACK", "Jet Black", "Silk raven black with crisp reflection"),
            ("AUBURN_GINGER", "Auburn / Ginger", "Warm natural redhead with copper-gold glow"),
            ("COPPER_RED", "Copper Red", "Vibrant cinematic fiery copper-red"),
            ("PLATINUM_SILVER", "Platinum Silver", "Luminous cool icy silver-blonde"),
            ("STRAWBERRY_BLONDE", "Strawberry Blonde", "Delicate peach-gold blonde"),
            ("ROSE_PASTEL", "Rose Pastel", "Soft stylized dusty rose-pink tint"),
            ("AUTO_SAMPLE", "Auto-Sample Card", "Sample hair color directly from source hair card texture"),
            ("CUSTOM", "Custom Color", "Use custom color picker below"),
        ],
        default="GOLDEN_BLONDE",
        update=_on_hairgroom_shader_update,
        description="Dual-output film hair material (Principled Hair BSDF in Cycles + glossy strand shader in EEVEE)",
    )
    hairgroom_custom_color: bpy.props.FloatVectorProperty(  # type: ignore
        name="Tint",
        subtype="COLOR",
        default=(0.64, 0.49, 0.27),
        min=0.0,
        max=1.0,
        update=_on_hairgroom_shader_update,
        description="Custom hair mid-tone color (auto-generates darker roots & sun-kissed tips)",
    )
    hairgroom_roughness: bpy.props.FloatProperty(  # type: ignore
        name="Roughness",
        default=0.29,
        min=0.10,
        max=0.75,
        subtype="FACTOR",
        update=_on_hairgroom_shader_update,
        description="Hair sheen roughness (lower = silkier specular band)",
    )

    # Native Blender 5.2 XPBD Hair Dynamics properties
    hairgroom_dyn_substeps: bpy.props.IntProperty(  # type: ignore
        name="Substeps",
        default=8,
        min=2,
        max=24,
        description="XPBD solver substeps per frame (8 = fast & stable, 12-16 = fast dance whips)",
    )
    hairgroom_dyn_constraint_steps: bpy.props.IntProperty(  # type: ignore
        name="Constraints",
        default=12,
        min=4,
        max=32,
        description="XPBD constraint iterations per substep (higher = less stretch & crisper shape)",
    )
    hairgroom_dyn_bendiness: bpy.props.FloatProperty(  # type: ignore
        name="Bendiness",
        default=0.44,
        min=0.02,
        max=1.0,
        subtype="FACTOR",
        description="Mid-to-tip flexibility (0.2 = stiff styled cut, 0.44 = balanced Pixar flow, 0.7 = ultra-silky)",
    )
    hairgroom_dyn_root_bend: bpy.props.FloatProperty(  # type: ignore
        name="Root Flex",
        default=0.11,
        min=0.0,
        max=0.80,
        subtype="FACTOR",
        description="Root stiffness near scalp (keep low 0.08-0.18 to preserve lush crown volume & clear eyes!)",
    )
    hairgroom_dyn_stretchiness: bpy.props.FloatProperty(  # type: ignore
        name="Stretch",
        default=0.02,
        min=0.0,
        max=0.35,
        subtype="FACTOR",
        description="Strand stretch allowance (0.0-0.03 recommended for realistic inextensible hair)",
    )
    hairgroom_dyn_damping: bpy.props.FloatProperty(  # type: ignore
        name="Air Drag",
        default=4.0,
        min=0.2,
        max=14.0,
        description="Linear & angular air damping (prevents jittery oscillations after rapid head turns)",
    )
    hairgroom_dyn_gravity: bpy.props.FloatProperty(  # type: ignore
        name="Gravity",
        default=0.45,
        min=0.0,
        max=2.0,
        description="Gravity multiplier (0.40-0.65 preserves sculpted wave volume while flowing naturally)",
    )
    hairgroom_dyn_friction: bpy.props.FloatProperty(  # type: ignore
        name="Friction",
        default=0.28,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="Collision surface sliding friction against skin & garments",
    )
    hairgroom_dyn_surface_collision: bpy.props.BoolProperty(  # type: ignore
        name="Body Collision",
        default=True,
        description="Collide simulated guides against the animated deforming body mesh",
    )
    hairgroom_collide_clothes: bpy.props.BoolProperty(  # type: ignore
        name="Dress / Cloth",
        default=True,
        description="Also collide simulated guides against rigged character dress/garments",
    )
    hairgroom_dyn_clip_guard: bpy.props.BoolProperty(  # type: ignore
        name="0% Clip Guard",
        default=True,
        description="Gentle post-sim Shrinkwrap guard ensuring zero guide tips poke inside skin during violent spins",
    )
    hairgroom_dyn_wind: bpy.props.FloatProperty(  # type: ignore
        name="Wind",
        default=0.0,
        min=0.0,
        max=25.0,
        description="Gusty sinusoidal cinema breeze acceleration (0 = calm studio)",
    )
    hairgroom_dyn_wind_dir: bpy.props.FloatVectorProperty(  # type: ignore
        name="Wind Dir",
        default=(1.0, 0.25, 0.05),
        size=3,
        description="World-space breeze direction vector",
    )
    hairgroom_dyn_use_custom_range: bpy.props.BoolProperty(  # type: ignore
        name="Custom Frame Range",
        default=False,
        description="Bake XPBD hair physics over a custom Start/End range instead of Scene Timeline",
    )
    hairgroom_dyn_frame_start: bpy.props.IntProperty(name="Start", default=1, min=0, max=100000)  # type: ignore
    hairgroom_dyn_frame_end: bpy.props.IntProperty(name="End", default=120, min=1, max=100000)  # type: ignore

    status_message: bpy.props.StringProperty(  # type: ignore
        name="Status",
        default="",
    )
