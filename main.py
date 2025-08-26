import numpy as np
import open3d as o3d
import cv2
import json
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN
from PIL import Image
import warnings

warnings.filterwarnings("ignore")
print(f"Open3D version: {o3d.__version__}")
from scipy.spatial import ConvexHull


def get_image_dimensions(image_path):
    """Get width and height of an image file."""
    with Image.open(image_path) as img:
        return img.size


def create_camera_intrinsics(
    image_width, image_height, focal_length_mm=35.0, sensor_type="full_frame"
):
    """
    Create camera intrinsic parameters from focal length and sensor type.
    """

    # Sensor sizes in mm (width x height)
    sensor_specs = {
        "full_frame": (36.0, 24.0),
        "apsc_canon": (22.3, 14.9),
        "apsc_sony": (23.5, 15.6),
        "apsc_nikon": (23.5, 15.6),
        "apsc_fuji": (23.6, 15.6),
        "micro_43": (17.3, 13.0),
        "1_inch": (13.2, 8.8),
    }

    if sensor_type not in sensor_specs:
        raise ValueError(
            f"Unknown sensor type: {sensor_type}. Available types: {list(sensor_specs.keys())}"
        )

    sensor_width_mm, sensor_height_mm = sensor_specs[sensor_type]

    # Calculate focal length in pixels
    # fx = (focal_length_mm / sensor_width_mm) * image_width_pixels
    fx = (focal_length_mm / sensor_width_mm) * image_width
    fy = (focal_length_mm / sensor_height_mm) * image_height

    # Principal point (optical center) - usually at image center
    cx = image_width / 2.0
    cy = image_height / 2.0

    # Create Open3D camera intrinsic
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width=image_width, height=image_height, fx=fx, fy=fy, cx=cx, cy=cy
    )

    return intrinsic


def load_depth_image(filepath: str) -> np.ndarray:
    """Load depth image from file"""
    depth = cv2.imread(filepath, cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise ValueError(f"Could not load depth image from {filepath}")
    return depth


def complete_depth_to_planes_workflow(
    depth_image_path, focal_length_mm=35.0, sensor_type="full_frame"
):
    """
    Complete workflow: Depth image → Point cloud → Plane detection → JSON output
    """

    # Step 1: Load and process depth image
    print("=" * 50)
    print("STEP 1: Loading depth image")
    print("=" * 50)

    depth_image = load_depth_image(depth_image_path)
    depth_o3d = o3d.geometry.Image(depth_image.astype(np.float32))

    # Get image dimensions and depth range
    image_width, image_height = get_image_dimensions(depth_image_path)
    depth_range = f"{depth_image.min():.1f} to {depth_image.max():.1f}"
    print(f"Image: {image_width}x{image_height}, Depth range: {depth_range}")

    # Step 2: Create camera intrinsics
    print("\nSTEP 2: Creating camera intrinsics")
    print("-" * 30)

    intrinsic = create_camera_intrinsics(
        image_width=image_width,
        image_height=image_height,
        focal_length_mm=focal_length_mm,
        sensor_type=sensor_type,
    )

    # Step 3: Generate point cloud
    print("\nSTEP 3: Generating point cloud")
    print("-" * 30)

    # Auto-calculate depth scale
    depth_scale = depth_image.max() / 10.0  # Scale so max depth = 10m
    print(f"Using depth_scale: {depth_scale:.2f}")

    pcd = o3d.geometry.PointCloud.create_from_depth_image(
        depth_o3d, intrinsic, depth_scale=depth_scale, depth_trunc=10.0, stride=1
    )

    print(f"Raw point cloud: {len(pcd.points)} points")

    # Step 4: Clean point cloud
    print("\nSTEP 4: Cleaning point cloud")
    print("-" * 30)

    # Remove outliers
    pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    print(f"After outlier removal: {len(pcd_clean.points)} points")

    # Step 5: Detect planes using RANSAC
    print("\nSTEP 5: Detecting planes")
    print("-" * 30)

    planes_info = detect_planes_ransac_proper(pcd_clean)

    if not planes_info:
        print("No planes detected!")
        return None

    print(f"Detected {len(planes_info)} planes")

    # Step 6: Process to structured output
    print("\nSTEP 6: Processing to JSON")
    print("-" * 30)

    result = process_planes_to_json(planes_info, image_width, image_height, intrinsic)

    # Step 7: Verification
    print("\nSTEP 7: Verification")
    print("-" * 30)

    verify_results(planes_info, result)

    # Step 8: Visualization
    print("\nSTEP 8: Visualization")
    print("-" * 30)

    visualize_detected_planes(planes_info)

    return result


def detect_planes_ransac_proper(pcd, max_planes=3):
    """Improved plane detection targeting architectural surfaces (floor, left/right walls)"""
    
    planes_info = []
    points = np.asarray(pcd.points)
    
    # Color mapping for different surface types
    color_map = {
        'floor': [0.0, 1.0, 0.0],    # Green for floor
        'left_wall': [1.0, 0.0, 0.0],   # Red for left wall
        'right_wall': [0.0, 0.0, 1.0],  # Blue for right wall
        'ceiling': [1.0, 1.0, 0.0],     # Yellow for ceiling
        'back_wall': [1.0, 0.0, 1.0],   # Magenta for back wall
    }
    
    # Define target surface normals (approximate)
    target_surfaces = [
        {'type': 'floor', 'normal': np.array([0, 1, 0]), 'tolerance': 0.3},      # Floor points up
        {'type': 'left_wall', 'normal': np.array([1, 0, 0]), 'tolerance': 0.3}, # Left wall points right
        {'type': 'right_wall', 'normal': np.array([-1, 0, 0]), 'tolerance': 0.3}, # Right wall points left
        {'type': 'back_wall', 'normal': np.array([0, 0, -1]), 'tolerance': 0.3},  # Back wall points forward
        {'type': 'ceiling', 'normal': np.array([0, -1, 0]), 'tolerance': 0.3},   # Ceiling points down
    ]
    
    remaining_pcd = pcd
    detected_surfaces = set()
    
    for iteration in range(max_planes):
        if len(remaining_pcd.points) < 500:
            break
            
        best_plane = None
        best_score = 0
        best_surface_type = None
        
        # Try to detect planes that match our target surfaces
        for surface in target_surfaces:
            if surface['type'] in detected_surfaces:
                continue
                
            try:
                # Use RANSAC to find plane
                plane_model, inliers = remaining_pcd.segment_plane(
                    distance_threshold=0.08,  # 8cm tolerance
                    ransac_n=3,
                    num_iterations=1500
                )
                
                if len(inliers) < 800:  # Need substantial plane
                    continue
                
                # Check if plane normal aligns with target surface
                a, b, c, d = plane_model
                detected_normal = np.array([a, b, c])
                detected_normal = detected_normal / np.linalg.norm(detected_normal)
                
                # Calculate alignment with target normal
                dot_product = abs(np.dot(detected_normal, surface['normal']))
                
                if dot_product > (1 - surface['tolerance']):
                    # Additional spatial constraints
                    plane_points = np.asarray(remaining_pcd.points)[inliers]
                    
                    # Score based on alignment and size
                    score = dot_product * len(inliers)
                    
                    # Apply spatial filtering based on surface type
                    if surface['type'] == 'floor':
                        # Floor should be in lower part of scene
                        if np.mean(plane_points[:, 1]) > np.percentile(points[:, 1], 30):
                            continue
                    elif surface['type'] == 'left_wall':
                        # Left wall should be on left side
                        if np.mean(plane_points[:, 0]) > np.percentile(points[:, 0], 70):
                            continue
                    elif surface['type'] == 'right_wall':
                        # Right wall should be on right side
                        if np.mean(plane_points[:, 0]) < np.percentile(points[:, 0], 30):
                            continue
                    
                    if score > best_score:
                        best_score = score
                        best_plane = (plane_model, inliers, plane_points)
                        best_surface_type = surface['type']
                        
            except Exception as e:
                continue
        
        # If no good match found, try generic plane detection
        if best_plane is None:
            try:
                plane_model, inliers = remaining_pcd.segment_plane(
                    distance_threshold=0.05,
                    ransac_n=3,
                    num_iterations=2000
                )
                
                if len(inliers) >= 800:
                    plane_points = np.asarray(remaining_pcd.points)[inliers]
                    best_plane = (plane_model, inliers, plane_points)
                    best_surface_type = f'surface_{iteration}'
            except:
                break
        
        if best_plane is None:
            break
            
        plane_model, inliers, plane_points = best_plane
        
        # Create visual representation
        plane_cloud = remaining_pcd.select_by_index(inliers)
        color = color_map.get(best_surface_type, [0.5, 0.5, 0.5])
        plane_cloud.paint_uniform_color(color)
        
        planes_info.append({
            "id": len(planes_info),
            "surface_type": best_surface_type,
            "visual_cloud": plane_cloud,
            "points": plane_points,
            "plane_model": plane_model,
            "num_points": len(inliers),
        })
        
        print(f"  {best_surface_type}: {len(inliers)} points")
        detected_surfaces.add(best_surface_type)
        
        # Remove detected points for next iteration
        remaining_pcd = remaining_pcd.select_by_index(inliers, invert=True)
    
    return planes_info


def process_planes_to_json(planes_info, width, height, intrinsic):
    """Convert detected planes to JSON structure"""

    surfaces = []
    total_inliers = 0

    for info in planes_info:
        points = info["points"]
        plane_model = info["plane_model"]

        a, b, c, d = plane_model
        normal = np.array([a, b, c])
        normal = normal / np.linalg.norm(normal)

        # Calculate properties
        hull_3d = calculate_convex_hull_3d(points)
        area = calculate_area_from_hull(hull_3d)
        detected_surface_type = info.get('surface_type', None)
        surface_type = classify_surface_type(normal, detected_surface_type)

        surface = {
            "id": f"{surface_type}_{info['id']}",
            "kind": "plane",
            "label": surface_type,
            "normal_cam": normal.tolist(),
            "d_cam": float(d),
            "area_m2": float(area),
            "hull_cam": hull_3d,
            "num_points": info["num_points"],
        }

        surfaces.append(surface)
        total_inliers += info["num_points"]

    # Build complete JSON
    result = {
        "camera": {
            "width": width,
            "height": height,
            "intrinsics": {
                "fx": float(intrinsic.intrinsic_matrix[0, 0]),
                "fy": float(intrinsic.intrinsic_matrix[1, 1]),
                "cx": float(intrinsic.intrinsic_matrix[0, 2]),
                "cy": float(intrinsic.intrinsic_matrix[1, 2]),
            },
        },
        "surfaces": surfaces,
        "metrics": {
            "num_points": sum(info["num_points"] for info in planes_info),
            "num_planes": len(surfaces),
            "explanatory_ratio": (
                total_inliers / sum(info["num_points"] for info in planes_info)
                if planes_info
                else 0
            ),
        },
    }

    return result


def calculate_convex_hull_3d(points):
    """Calculate 3D convex hull vertices"""
    try:
        # Simple approach: use 2D projection on dominant plane
        hull_2d = ConvexHull(points[:, :2])  # Project to XY
        hull_vertices = points[hull_2d.vertices]
        return hull_vertices.tolist()
    except:
        # Fallback: return boundary points
        min_indices = [np.argmin(points[:, i]) for i in range(3)]
        max_indices = [np.argmax(points[:, i]) for i in range(3)]
        boundary_indices = list(set(min_indices + max_indices))
        return points[boundary_indices].tolist()


def calculate_area_from_hull(hull_3d):
    """Calculate area from 3D hull vertices"""
    try:
        hull_array = np.array(hull_3d)
        if len(hull_array) < 3:
            return 0.0

        # Triangle fan from first vertex
        area = 0.0
        for i in range(1, len(hull_array) - 1):
            v1 = hull_array[i] - hull_array[0]
            v2 = hull_array[i + 1] - hull_array[0]
            area += 0.5 * np.linalg.norm(np.cross(v1, v2))

        return area
    except:
        return 0.0


def classify_surface_type(normal, surface_type=None):
    """Enhanced surface classification using both normal vector and detected surface type"""
    
    # If we have a detected surface type from the improved RANSAC, use it
    if surface_type and surface_type != 'surface':
        return surface_type.replace('_', ' ')  # Convert 'left_wall' to 'left wall'
    
    # Fallback to normal-based classification
    abs_normal = np.abs(normal)

    if abs_normal[1] > 0.7:  # Mostly Y component
        return "floor" if normal[1] > 0 else "ceiling"
    elif abs_normal[0] > 0.6:  # Mostly X component
        if normal[0] > 0:
            return "left wall"
        else:
            return "right wall"
    elif abs_normal[2] > 0.6:  # Mostly Z component
        return "back wall"
    else:
        return "surface"


def verify_results(planes_info, result):
    """Quick verification of results"""
    print(f"✓ Detected {len(result['surfaces'])} surfaces")
    print(f"✓ Total coverage: {result['metrics']['explanatory_ratio']:.1%}")

    for surface in result["surfaces"]:
        normal_length = np.linalg.norm(surface["normal_cam"])
        print(
            f"✓ {surface['id']}: {surface['num_points']} points, "
            f"area={surface['area_m2']:.1f}m², normal_len={normal_length:.3f}"
        )


def visualize_detected_planes(planes_info):
    """Visualize detected planes"""
    print("Opening 3D visualization...")
    visual_clouds = [info["visual_cloud"] for info in planes_info]
    o3d.visualization.draw_geometries(visual_clouds)


# Usage example
if __name__ == "__main__":
    depth_image_path = "www.ikea.com_au_en_home-design_room_de.png"

    # Run complete workflow
    result = complete_depth_to_planes_workflow(
        depth_image_path, focal_length_mm=35.0, sensor_type="full_frame"
    )

    if result:
        # Save JSON output
        with open("plane_detection_result.json", "w") as f:
            json.dump(result, f, indent=2)

        print(f"\n{'='*50}")
        print("WORKFLOW COMPLETE!")
        print(f"{'='*50}")
        print(f"JSON saved to: plane_detection_result.json")
        print(f"Detected {len(result['surfaces'])} planes")
