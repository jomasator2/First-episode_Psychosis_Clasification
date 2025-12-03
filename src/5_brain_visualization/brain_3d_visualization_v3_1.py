#!/usr/bin/env python3
"""
Brain 3D Visualization Tool - Version 3.1
==========================================
- English interface
- Descriptive title about visualization content
- Context information panel
- Professional layout for publications
- Auto-rotation toggle button (bottom-left corner)

Requirements:
    - nibabel
    - numpy
    - plotly
    - scikit-image
    - pandas
"""

import os
import json
import numpy as np
import nibabel as nib
from scipy import ndimage
from skimage import measure
import plotly.graph_objects as go
from pathlib import Path


class BrainVisualization3D:
    """Class for interactive 3D brain visualization."""

    def __init__(self, brain_path, seg_path, lut_path, json_path):
        """
        Initialize brain visualization.

        Args:
            brain_path: Path to brain.nii file
            seg_path: Path to aparc+aseg.nii file
            lut_path: Path to FreeSurfer Color LUT
            json_path: Path to JSON file with region frequencies
        """
        self.brain_path = os.path.expanduser(brain_path)
        self.seg_path = os.path.expanduser(seg_path)
        self.lut_path = os.path.expanduser(lut_path)
        self.json_path = json_path

        self.brain_img = None
        self.seg_img = None
        self.region_data = None
        self.freesurfer_lut = {}
        self.fig = None

        self._load_data()

    def _load_data(self):
        """Load all necessary data."""
        print("Loading data...")

        # Load NIfTI images
        print(f"  → Loading brain from: {self.brain_path}")
        self.brain_img = nib.load(self.brain_path)

        print(f"  → Loading segmentation from: {self.seg_path}")
        self.seg_img = nib.load(self.seg_path)

        # Load region frequencies
        print(f"  → Loading frequencies from: {self.json_path}")
        with open(self.json_path, 'r') as f:
            self.region_data = json.load(f)

        # Load FreeSurfer LUT
        if os.path.exists(self.lut_path):
            print(f"  → Loading LUT from: {self.lut_path}")
            self._load_freesurfer_lut()
        else:
            print(f"  ⚠ LUT not found at {self.lut_path}")

    def _load_freesurfer_lut(self):
        """Load FreeSurfer Color LUT with RGB colors."""
        try:
            with open(self.lut_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    # Skip comments and empty lines
                    if not line or line.startswith('#'):
                        continue

                    parts = line.split()
                    if len(parts) >= 5:  # ID Name R G B [A]
                        try:
                            idx = int(parts[0])
                            name = parts[1]
                            r = int(parts[2])
                            g = int(parts[3])
                            b = int(parts[4])
                            self.freesurfer_lut[idx] = {
                                'name': name,
                                'color_rgb': (r, g, b)
                            }
                        except (ValueError, IndexError):
                            continue
        except Exception as e:
            print(f"Error loading LUT: {e}")

    def _get_region_info(self, region_id):
        """Get region information."""
        if isinstance(region_id, np.integer):
            region_id = int(region_id)

        # Search in JSON first
        for rid, data in self.region_data.get('regions', {}).items():
            if int(rid) == region_id:
                if region_id in self.freesurfer_lut:
                    data['color_rgb'] = self.freesurfer_lut[region_id]['color_rgb']
                return data

        # Create basic record with LUT color
        lut_entry = self.freesurfer_lut.get(region_id, {})
        if isinstance(lut_entry, dict):
            name = lut_entry.get('name', f"Region_{region_id}")
            color_rgb = lut_entry.get('color_rgb', (128, 128, 128))
        else:
            name = lut_entry if isinstance(lut_entry, str) else f"Region_{region_id}"
            color_rgb = (128, 128, 128)

        return {
            'name': name,
            'count': 0,
            'opacity': 1.0,
            'hemisphere': 'Unknown',
            'color_rgb': color_rgb
        }

    def _extract_isosurface(self, seg_data, region_id, smoothing=True):
        """Extract isosurface for a specific region."""
        try:
            # Create binary mask
            mask = (seg_data == region_id).astype(np.uint8)

            if mask.sum() < 27:
                return None

            # Morphological smoothing
            if smoothing:
                mask = ndimage.binary_dilation(mask, iterations=1).astype(np.uint8)
                mask = ndimage.binary_erosion(mask, iterations=1).astype(np.uint8)

            # Extract surface using Marching Cubes
            try:
                verts, faces, _, _ = measure.marching_cubes(
                    mask,
                    level=0.5,
                    allow_degenerate=False
                )

                if len(verts) > 0:
                    return {'vertices': verts, 'faces': faces}
            except ValueError:
                return None

        except Exception as e:
            print(f"Error extracting surface for region {region_id}: {e}")
            return None

    def _apply_affine_transform(self, vertices, affine):
        """Apply affine transformation to vertices."""
        ones = np.ones((vertices.shape[0], 1))
        vertices_homo = np.hstack([vertices, ones])
        vertices_transformed = vertices_homo @ affine.T
        return vertices_transformed[:, :3]

    def _add_brain_volume_to_figure(self, fig, affine, brain_opacity=0.1):
        """Add brain volume as semi-transparent isosurface."""
        brain_data = self.brain_img.get_fdata().astype(np.float32)

        # Normalize intensities
        brain_data = (brain_data - brain_data.min()) / (brain_data.max() - brain_data.min() + 1e-8)

        # Use threshold at 40th percentile
        threshold = np.percentile(brain_data, 40)
        brain_mask = (brain_data > threshold).astype(np.uint8)

        # Smooth
        brain_mask = ndimage.binary_dilation(brain_mask, iterations=1).astype(np.uint8)
        brain_mask = ndimage.binary_erosion(brain_mask, iterations=1).astype(np.uint8)

        # Extract surface
        try:
            verts, faces, _, _ = measure.marching_cubes(
                brain_mask,
                level=0.5,
                allow_degenerate=False
            )

            if len(verts) > 0:
                verts_transformed = self._apply_affine_transform(verts, affine)

                fig.add_trace(go.Mesh3d(
                    x=verts_transformed[:, 0],
                    y=verts_transformed[:, 1],
                    z=verts_transformed[:, 2],
                    i=faces[:, 0],
                    j=faces[:, 1],
                    k=faces[:, 2],
                    name='Brain Volume',
                    showlegend=True,
                    color='lightgray',
                    opacity=brain_opacity,
                    flatshading=True,
                    hovertemplate="<b>Brain Volume</b><extra></extra>"
                ))
        except Exception as e:
            print(f"Error adding brain volume: {e}")

    def create_visualization(self, n_regions=10, smoothing=True, output_file="brain_visualization.html",
                           show_brain_volume=True, brain_opacity=0.1,
                           visualization_title="Brain Regions Classification Model",
                           visualization_description=""):
        """
        Create interactive 3D visualization with FreeSurfer colors.
        Opaque segmentations, no control panel, fixed axes, with auto-rotation toggle.

        Args:
            n_regions: Number of top regions to show
            smoothing: Apply morphological smoothing
            output_file: Output HTML filename
            show_brain_volume: Show brain MRI volume
            brain_opacity: Brain volume opacity (0-1)
            visualization_title: Title describing the visualization
            visualization_description: Detailed description
        """
        print(f"\nGenerating visualization for top {n_regions} regions...")

        # Get top N regions by frequency
        regions_sorted = sorted(
            self.region_data['regions'].items(),
            key=lambda x: x[1]['count'],
            reverse=True
        )[:n_regions]

        print(f"Regions to visualize:")
        for rid, rdata in regions_sorted:
            print(f"  • {rdata['name']:40s} (ID: {rid:5s}, Count: {rdata['count']:4d})")

        # Get segmentation data
        seg_data = self.seg_img.get_fdata().astype(np.uint16)
        affine = self.seg_img.affine

        # Create figure
        fig = go.Figure()

        # Add brain volume if requested
        if show_brain_volume:
            print("\nProcessing brain volume...")
            try:
                self._add_brain_volume_to_figure(fig, affine, brain_opacity)
                print("  ✓ Brain volume added")
            except Exception as e:
                print(f"  ✗ Error adding brain volume: {e}")

        # Process each region
        print("\nExtracting surfaces...")
        for idx, (region_id, region_info) in enumerate(regions_sorted):
            print(f"  [{idx+1}/{len(regions_sorted)}] Processing {region_info['name']}...", end='')

            region_int = int(region_id)

            # Extract isosurface
            surface = self._extract_isosurface(seg_data, region_int, smoothing=smoothing)

            if surface is None:
                print(" ✗ No valid surface")
                continue

            verts = surface['vertices']
            faces = surface['faces']

            # Apply affine transformation
            verts_transformed = self._apply_affine_transform(verts, affine)

            # Get color from FreeSurfer LUT
            color_rgb = region_info.get('color_rgb', None)
            if color_rgb is None:
                lut_entry = self.freesurfer_lut.get(region_int, {})
                if isinstance(lut_entry, dict):
                    color_rgb = lut_entry.get('color_rgb', (200, 200, 200))
                else:
                    color_rgb = (200, 200, 200)

            # Convert to RGB string (OPAQUE)
            r, g, b = color_rgb
            color_str = f'rgb({r}, {g}, {b})'

            # Add opaque mesh with LUT color
            fig.add_trace(go.Mesh3d(
                x=verts_transformed[:, 0],
                y=verts_transformed[:, 1],
                z=verts_transformed[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                name=region_info['name'],
                showlegend=True,
                hovertemplate=f"<b>{region_info['name']}</b><br>" +
                              f"Region ID: {region_int}<br>" +
                              f"Radiomic Features Involved: {region_info['count']}<br>" +
                              f"RGB: {color_rgb}<extra></extra>",
                color=color_str,
                showscale=False,
                flatshading=False
            ))

            print(f" ✓")

        # Calculate fixed axis ranges
        print("\nCalculating global axis ranges...")
        all_x, all_y, all_z = [], [], []

        for region_id, region_info in regions_sorted:
            region_int = int(region_id)
            surface = self._extract_isosurface(seg_data, region_int, smoothing=smoothing)
            if surface is not None:
                verts = surface['vertices']
                verts_transformed = self._apply_affine_transform(verts, affine)
                all_x.extend(verts_transformed[:, 0])
                all_y.extend(verts_transformed[:, 1])
                all_z.extend(verts_transformed[:, 2])

        if show_brain_volume:
            try:
                brain_data = self.brain_img.get_fdata().astype(np.float32)
                brain_data = (brain_data - brain_data.min()) / (brain_data.max() - brain_data.min() + 1e-8)
                threshold = np.percentile(brain_data, 40)
                brain_mask = (brain_data > threshold).astype(np.uint8)
                brain_mask = ndimage.binary_dilation(brain_mask, iterations=1).astype(np.uint8)
                brain_mask = ndimage.binary_erosion(brain_mask, iterations=1).astype(np.uint8)
                verts, _, _, _ = measure.marching_cubes(brain_mask, level=0.5, allow_degenerate=False)
                verts_transformed = self._apply_affine_transform(verts, affine)
                all_x.extend(verts_transformed[:, 0])
                all_y.extend(verts_transformed[:, 1])
                all_z.extend(verts_transformed[:, 2])
            except:
                pass

        # Calculate fixed ranges with margin
        if all_x and all_y and all_z:
            x_min, x_max = min(all_x), max(all_x)
            y_min, y_max = min(all_y), max(all_y)
            z_min, z_max = min(all_z), max(all_z)

            x_margin = (x_max - x_min) * 0.05
            y_margin = (y_max - y_min) * 0.05
            z_margin = (z_max - z_min) * 0.05

            x_range = [x_min - x_margin, x_max + x_margin]
            y_range = [y_min - y_margin, y_max + y_margin]
            z_range = [z_min - z_margin, z_max + z_margin]

            print(f"  → X range: {x_range[0]:.1f} to {x_range[1]:.1f}")
            print(f"  → Y range: {y_range[0]:.1f} to {y_range[1]:.1f}")
            print(f"  → Z range: {z_range[0]:.1f} to {z_range[1]:.1f}")
        else:
            x_range = None
            y_range = None
            z_range = None

        # Configure layout with context info
        fig.update_layout(
            title=dict(
                text=f"<b>{visualization_title}</b><br>" +
                     f"<sub>Top {len(regions_sorted)} most discriminative brain regions</sub>",
                x=0.5,
                xanchor='center',
                font=dict(size=22, color='white')
            ),
            scene=dict(
                xaxis=dict(
                    title='X (← Left-Right →)',
                    showbackground=True,
                    backgroundcolor="rgb(230, 230, 230)",
                    range=x_range
                ),
                yaxis=dict(
                    title='Y (← Anterior-Posterior →)',
                    showbackground=True,
                    backgroundcolor="rgb(230, 230, 230)",
                    range=y_range
                ),
                zaxis=dict(
                    title='Z (← Superior-Inferior →)',
                    showbackground=True,
                    backgroundcolor="rgb(230, 230, 230)",
                    range=z_range
                ),
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.3)
                ),
                aspectmode='data'
            ),
            width=1600,
            height=900,
            hovermode='closest',
            showlegend=True,
            legend=dict(
                x=0.01,
                y=0.99,
                bgcolor='rgba(255, 255, 255, 0.9)',
                bordercolor='black',
                borderwidth=1,
                font=dict(size=9),
                yanchor='top',
                xanchor='left'
            ),
            margin=dict(l=0, r=0, b=0, t=80),
            paper_bgcolor='white',
            plot_bgcolor='white'
        )

        # Save as HTML
        output_path = os.path.join("outputs", output_file)
        os.makedirs("outputs", exist_ok=True)

        print(f"\nSaving visualization to: {output_path}")

        # Create enhanced HTML with context information and auto-rotation button
        self._create_enhanced_html(fig, output_path, visualization_title,
                                   visualization_description, n_regions, regions_sorted,
                                   x_range, y_range, z_range)

        print("✓ Visualization completed successfully!")
        return fig

    def _create_enhanced_html(self, fig, output_path, title, description, n_regions,
                             regions_sorted, x_range, y_range, z_range):
        """Create enhanced HTML with context information panel and auto-rotation button."""

        # Get top regions info
        top_regions_html = ""
        for idx, (region_id, region_info) in enumerate(regions_sorted[:10], 1):
            top_regions_html += f"""
            <tr>
                <td style="padding: 8px; border-bottom: 1px solid #ddd;">{idx}</td>
                <td style="padding: 8px; border-bottom: 1px solid #ddd;">{region_info['name']}</td>
                <td style="padding: 8px; border-bottom: 1px solid #ddd; text-align: right;">{region_info['count']}</td>
            </tr>
            """

        # Create info panel HTML (top-right)
        info_panel = f"""
        <div style="position: fixed; top: 20px; right: 20px; width: 320px;
                    background: white; border: 2px solid #333; border-radius: 8px;
                    padding: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                    font-family: Arial, sans-serif; z-index: 1000; max-height: 90vh;
                    overflow-y: auto;">

            <h3 style="margin-top: 0; color: #333; border-bottom: 2px solid #007bff; padding-bottom: 10px;">
                📊 Visualization Info
            </h3>

            <p style="color: #555; font-size: 12px; line-height: 1.6;">
                <strong>Purpose:</strong><br>
                {description if description else 'Interactive 3D visualization of brain regions from a machine learning classification model.'}
            </p>

            <p style="color: #555; font-size: 12px; line-height: 1.6;">
                <strong>Colors:</strong><br>
                Regions are colored according to the FreeSurfer Color LUT for standardization and consistency with neuroimaging software.
            </p>

            <p style="color: #555; font-size: 12px; line-height: 1.6;">
                <strong>How to use:</strong><br>
                • <strong>Rotate:</strong> Click + Drag<br>
                • <strong>Zoom:</strong> Scroll wheel<br>
                • <strong>Pan:</strong> Right-click + Drag<br>
                • <strong>Toggle:</strong> Click legend items<br>
                • <strong>Auto-Rotate:</strong> Use button below
            </p>

            <p style="color: #555; font-size: 12px; line-height: 1.6;">
                <strong>Coordinate System:</strong><br>
                RAS (Right-Anterior-Superior) standard neuroimaging orientation.
            </p>

            <hr style="border: none; border-top: 1px solid #ddd; margin: 15px 0;">

            <h4 style="margin: 15px 0 10px 0; color: #333; font-size: 13px;">Top 10 Regions</h4>
            <table style="width: 100%; font-size: 11px; border-collapse: collapse;">
                <thead>
                    <tr style="background-color: #f0f0f0;">
                        <th style="padding: 6px; text-align: left; border-bottom: 2px solid #ddd;">#</th>
                        <th style="padding: 6px; text-align: left; border-bottom: 2px solid #ddd;">Region</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Radiomics</th>
                    </tr>
                </thead>
                <tbody>
                    {top_regions_html}
                </tbody>
            </table>

            <hr style="border: none; border-top: 1px solid #ddd; margin: 15px 0;">

            <p style="color: #888; font-size: 10px; margin-top: 10px;">
                <strong>Coordinate Legend:</strong><br>
                LR = Left-Right<br>
                AP = Anterior-Posterior<br>
                SI = Superior-Inferior
            </p>
        </div>

        <!-- Auto-rotation toggle button (bottom-left corner) -->
        <div id="rotationControl" style="position: fixed; bottom: 20px; left: 20px;
                                          background: white; border: 2px solid #333; border-radius: 8px;
                                          padding: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                                          font-family: Arial, sans-serif; z-index: 1001;">
            <button id="rotationToggle" onclick="toggleRotation()"
                    style="padding: 12px 24px; background-color: #007bff; color: white;
                           border: none; border-radius: 5px; cursor: pointer;
                           font-size: 14px; font-weight: bold; transition: all 0.3s;
                           box-shadow: 0 2px 4px rgba(0,0,0,0.2);">
                🔄 Start Auto-Rotation
            </button>
            <div id="rotationStatus" style="margin-top: 8px; font-size: 11px; color: #666; text-align: center;">
                Status: OFF
            </div>
        </div>

        <script>
            // Auto-rotation variables (global scope)
            var isRotating = false;
            var rotationInterval = null;
            var currentAngle = 0;
            var ROTATION_SPEED = 1.0;  // degrees per frame (slow to moderate)
            var FPS = 30;  // frames per second

            // Store fixed axis ranges
            var axisRanges = {{
                x: {str(x_range) if x_range else 'null'},
                y: {str(y_range) if y_range else 'null'},
                z: {str(z_range) if z_range else 'null'}
            }};

            console.log('Axis ranges loaded:', axisRanges);

            function toggleRotation() {{
                var button = document.getElementById('rotationToggle');
                var status = document.getElementById('rotationStatus');

                if (!isRotating) {{
                    // Start rotation
                    isRotating = true;
                    button.textContent = '⏸ Stop Auto-Rotation';
                    button.style.backgroundColor = '#dc3545';
                    status.textContent = 'Status: ON';
                    status.style.color = '#28a745';
                    startRotation();
                }} else {{
                    // Stop rotation
                    isRotating = false;
                    button.textContent = '🔄 Start Auto-Rotation';
                    button.style.backgroundColor = '#007bff';
                    status.textContent = 'Status: OFF';
                    status.style.color = '#666';
                    stopRotation();
                }}
            }}

            function startRotation() {{
                if (rotationInterval) {{
                    clearInterval(rotationInterval);
                }}

                // Get the plotly div
                var plotDiv = document.getElementById('plotly-div');
                if (!plotDiv) {{
                    console.error('Plotly div not found!');
                    return;
                }}

                console.log('Starting rotation...');
                console.log('Plotly div found:', plotDiv);

                rotationInterval = setInterval(function() {{
                    if (!isRotating) return;

                    // Increment angle
                    currentAngle += ROTATION_SPEED;
                    if (currentAngle >= 360) {{
                        currentAngle -= 360;
                    }}

                    // Calculate camera position on circular path
                    var radius = 2.3;  // Distance from center
                    var angleRad = currentAngle * Math.PI / 180;

                    var eye_x = radius * Math.cos(angleRad);
                    var eye_y = radius * Math.sin(angleRad);
                    var eye_z = 1.3;  // Fixed height

                    console.log('Angle:', currentAngle.toFixed(1), 'Eye:', eye_x.toFixed(2), eye_y.toFixed(2), eye_z.toFixed(2));

                    // Update only the camera, don't touch axes
                    var update = {{
                        'scene.camera': {{
                            eye: {{x: eye_x, y: eye_y, z: eye_z}},
                            center: {{x: 0, y: 0, z: 0}},
                            up: {{x: 0, y: 0, z: 1}}
                        }}
                    }};

                    Plotly.relayout(plotDiv, update).then(function() {{
                        // Success
                    }}).catch(function(err) {{
                        console.error('Error updating plot:', err);
                    }});
                }}, 1000 / FPS);
            }}

            function stopRotation() {{
                if (rotationInterval) {{
                    clearInterval(rotationInterval);
                    rotationInterval = null;
                }}
            }}
        </script>
        """

        # Write Plotly HTML
        fig.write_html(output_path, div_id='plotly-div')

        # Read and enhance the HTML
        with open(output_path, 'r', encoding='utf-8') as f:
            html_content = f.read()

        # Insert info panel and rotation control before closing body tag
        enhanced_html = html_content.replace('</body>', f'{info_panel}\n</body>')

        # Write enhanced HTML
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(enhanced_html)


def main():
    """Main function to run the visualization."""

    # ═══════════════════════════════════════════════════════════════════════════
    # CONFIGURATION
    # ═══════════════════════════════════════════════════════════════════════════
    brain_path = os.path.expanduser("~/remoto/FISABIO_datalake/p0042024/derivatives/simplified_freesurfer_control/000363_000423-control/mri/brain.nii")
    seg_path = os.path.expanduser("~/remoto/FISABIO_datalake/p0042024/derivatives/simplified_freesurfer_control/000363_000423-control/mri/aparc+aseg.nii")
    lut_path = "../4_results_viewer/freesurfer_color_LUT"
    json_path = "region_frequency_data.json"

    # Visualization parameters
    N_REGIONS = 15
    TITLE = "First-Episode Psychosis: Brain Regions Classification Model"
    DESCRIPTION = (
        "This visualization shows the top 15 most discriminative brain regions "
        "identified by a machine learning model for distinguishing between "
        "schizophrenia patients and healthy controls using structural MRI data."
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # EXECUTION
    # ═══════════════════════════════════════════════════════════════════════════

    try:
        viz = BrainVisualization3D(brain_path, seg_path, lut_path, json_path)

        print("\n" + "="*70)
        print("BRAIN 3D VISUALIZATION - Version 3.1")
        print("="*70)
        print("\nFeatures:")
        print("  ✓ English interface")
        print("  ✓ Descriptive title")
        print("  ✓ Context information panel")
        print("  ✓ Opaque segmentations (FreeSurfer colors)")
        print("  ✓ Transparent brain volume background")
        print("  ✓ Fixed axis ranges")
        print("  ✓ Auto-rotation toggle button (bottom-left)")
        print("  ✓ Constant rotation speed (slow-moderate)")
        print("  ✓ Professional publication-ready")

        viz.create_visualization(
            n_regions=N_REGIONS,
            smoothing=True,
            output_file="brain_v3_1.html",
            show_brain_volume=True,
            brain_opacity=0.08,
            visualization_title=TITLE,
            visualization_description=DESCRIPTION
        )

        print("\n" + "="*70)
        print("✓ Success!")
        print("="*70)
        print("\nGenerated file: outputs/brain_v3_1.html")
        print(f"Visualization: {TITLE}")
        print(f"Regions shown: {N_REGIONS}")
        print("\nNEW in v3.1:")
        print("  • Auto-rotation toggle button in bottom-left corner")
        print("  • Click to start/stop constant rotation")
        print("  • Axis ranges remain fixed during rotation")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
