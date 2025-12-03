#!/usr/bin/env python3
"""
Brain 3D Visualization Tool - Version 3.1
==========================================
English interface with context information panel and auto-rotation toggle
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from brain_3d_visualization_v3_1 import BrainVisualization3D


def main():
    """Run visualization v3.1"""

    print("\n" + "="*70)
    print("BRAIN 3D VISUALIZATION - Version 3.1")
    print("="*70)

    # ─────────────────────────────────────────────────────────────────────
    # CONFIGURATION - Edit your data paths here
    # ─────────────────────────────────────────────────────────────────────

    brain_path = "~/remoto/FISABIO_datalake/p0042024/derivatives/simplified_freesurfer_control/000363_000423-control/mri/brain.nii"
    seg_path = "~/remoto/FISABIO_datalake/p0042024/derivatives/simplified_freesurfer_control/000363_000423-control/mri/aparc+aseg.nii"
    lut_path = "../4_results_viewer/freesurfer_color_LUT"
    json_path = "region_frequency_data.json"

    # ─────────────────────────────────────────────────────────────────────
    # VISUALIZATION PARAMETERS
    # ─────────────────────────────────────────────────────────────────────

    N_REGIONS = 15

    # Custom title describing your visualization
    TITLE = "First-Episode Psychosis: Brain Regions Classification Model"

    # Detailed description of what is being shown
    DESCRIPTION = (
        "This visualization shows the top 15 most discriminative brain regions "
        "identified by a machine learning model for distinguishing between "
        "schizophrenia patients and healthy controls using structural MRI data. "
        "Each region is colored according to the FreeSurfer Color LUT. "
        "The semi-transparent gray surface represents the overall brain volume for anatomical context."
    )

    BRAIN_OPACITY = 0.08
    OUTPUT_FILE = "brain_v3_1.html"

    print("\nConfiguration:")
    print(f"  • Title: {TITLE}")
    print(f"  • Regions shown: {N_REGIONS}")
    print(f"  • Brain opacity: {BRAIN_OPACITY}")
    print(f"  • Output: {OUTPUT_FILE}")

    print("\nFeatures in v3.1:")
    print("  ✓ English interface")
    print("  ✓ Descriptive title")
    print("  ✓ Context information panel (top-right)")
    print("  ✓ Opaque segmentations (FreeSurfer colors)")
    print("  ✓ Transparent brain volume background")
    print("  ✓ Fixed axis ranges")
    print("  ✓ Auto-rotation toggle button")
    print("  ✓ Constant rotation speed (slow-moderate)")
    print("  ✓ Professional publication-ready layout")

    try:
        viz = BrainVisualization3D(brain_path, seg_path, lut_path, json_path)

        print("\n" + "-"*70)
        viz.create_visualization(
            n_regions=N_REGIONS,
            smoothing=True,
            output_file=OUTPUT_FILE,
            show_brain_volume=True,
            brain_opacity=BRAIN_OPACITY,
            visualization_title=TITLE,
            visualization_description=DESCRIPTION
        )

        print("-"*70)
        print("\n✅ SUCCESS!")
        print(f"\nFile saved: outputs/{OUTPUT_FILE}")
        print("\nOpen in web browser (Chrome, Firefox, Safari, Edge)")
        print("\nInteraction Controls:")
        print("  • Click + Drag: Rotate brain")
        print("  • Scroll: Zoom in/out")
        print("  • Right-click + Drag: Pan/Move")
        print("  • Hover: See region name and details")
        print("  • Legend click: Toggle regions on/off")
        print("\nNEW in v3.1 - Auto-Rotation:")
        print("  • Click 'Start Auto-Rotation' button in the info panel")
        print("  • Brain rotates automatically at constant speed")
        print("  • Click 'Stop Auto-Rotation' to pause")
        print("  • Axis ranges remain fixed during rotation")
        print("\nInformation Panel:")
        print("  • Located in top-right corner")
        print("  • Shows purpose, usage, and top regions")
        print("  • Includes auto-rotation toggle button")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
