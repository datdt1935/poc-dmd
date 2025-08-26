import numpy as np
import open3d as o3d
import cv2
from typing import Tuple, List, Optional


def comprehensive_depth_preprocessing(depth_image, color_image=None):
    """
    Comprehensive depth image preprocessing for improved plane detection.
    
    Args:
        depth_image: Input depth image
        color_image: Optional RGB image for color-guided filtering
        
    Returns:
        Preprocessed depth image
    """
    # Stage 1: Remove invalid depth values
    valid_mask = (depth_image > 0) & (depth_image < 10000)
    depth_cleaned = depth_image.copy()
    depth_cleaned[~valid_mask] = 0
    
    # Stage 2: Bilateral filtering for edge-preserving smoothing
    depth_bilateral = cv2.bilateralFilter(
        depth_cleaned.astype(np.float32),
        d=9,           # Neighborhood diameter
        sigmaColor=75, # Color space standard deviation  
        sigmaSpace=75  # Coordinate space standard deviation
    )
    
    # Stage 3: Color-guided enhancement if RGB available (skip if no ximgproc)
    if color_image is not None:
        try:
            depth_enhanced = cv2.ximgproc.guidedFilter(
                color_image.astype(np.uint8),
                depth_bilateral.astype(np.uint8),
                radius=8,
                eps=0.2**2
            )
            depth_bilateral = depth_enhanced.astype(np.float32) * (depth_image.max() / 255.0)
        except AttributeError:
            print("  Note: cv2.ximgproc not available, skipping color-guided filtering")
    
    # Stage 4: Morphological hole filling
    hole_mask = (depth_bilateral == 0).astype(np.uint8)
    depth_filled = cv2.inpaint(
        depth_bilateral.astype(np.uint8),
        hole_mask,
        inpaintRadius=3,
        flags=cv2.INPAINT_TELEA
    )
    
    return depth_filled.astype(np.float32)


def depth_to_point_cloud_custom(depth_image, color_image=None, fx=525, fy=525, cx=320, cy=240):
    """
    Convert depth image to point cloud with custom intrinsics.
    
    Args:
        depth_image: Preprocessed depth image
        color_image: Optional RGB image
        fx, fy, cx, cy: Camera intrinsic parameters
        
    Returns:
        Open3D point cloud
    """
    height, width = depth_image.shape
    
    # Create coordinate matrices
    x_indices, y_indices = np.meshgrid(np.arange(width), np.arange(height))
    
    # Convert depth to meters (assuming millimeter input)
    depth_meters = depth_image.astype(np.float32) / 1000.0
    valid_mask = depth_meters > 0
    
    # Calculate 3D coordinates
    x_3d = (x_indices[valid_mask] - cx) * depth_meters[valid_mask] / fx
    y_3d = (y_indices[valid_mask] - cy) * depth_meters[valid_mask] / fy
    z_3d = depth_meters[valid_mask]
    
    points_3d = np.stack([x_3d, y_3d, z_3d], axis=1)
    
    # Create Open3D point cloud
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points_3d)
    
    # Add colors if available
    if color_image is not None:
        colors = color_image[valid_mask] / 255.0
        point_cloud.colors = o3d.utility.Vector3dVector(colors)
    
    return point_cloud

def ndt_ransac_segmentation(point_cloud: o3d.geometry.PointCloud, 
                           voxel_size: float = 0.05) -> Tuple[np.ndarray, List[int]]:
    """
    NDT-based RANSAC plane segmentation using voxel sampling.
    
    Args:
        point_cloud: Input point cloud
        voxel_size: Size of voxels for NDT representation
        
    Returns:
        Tuple of (plane_model, inliers)
    """
    # Voxelize point cloud for NDT representation
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
        point_cloud, voxel_size=voxel_size
    )
    
    # Extract voxel centers as sampling points
    voxel_centers = []
    for voxel in voxel_grid.get_voxels():
        center = voxel_grid.get_voxel_center_coordinate(voxel.grid_index)
        voxel_centers.append(center)
    
    if len(voxel_centers) < 3:
        raise ValueError("Not enough voxels for plane fitting")
    
    # Create point cloud from voxel centers
    voxel_pcd = o3d.geometry.PointCloud()
    voxel_pcd.points = o3d.utility.Vector3dVector(np.array(voxel_centers))
    
    # Apply RANSAC on voxel-based representation
    plane_model, inliers = voxel_pcd.segment_plane(
        distance_threshold=0.01,
        ransac_n=3,
        num_iterations=500
    )
    
    return plane_model, inliers


def multi_plane_ndt_ransac(point_cloud: o3d.geometry.PointCloud,
                          max_planes: int = 3,
                          voxel_size: float = 0.05,
                          min_points: int = 100) -> List[dict]:
    """
    Detect multiple planes using NDT-RANSAC approach.
    
    Args:
        point_cloud: Input point cloud
        max_planes: Maximum number of planes to detect
        voxel_size: Voxel size for NDT
        min_points: Minimum points required for a valid plane
        
    Returns:
        List of plane information dictionaries
    """
    planes = []
    remaining_pcd = point_cloud
    
    for i in range(max_planes):
        if len(remaining_pcd.points) < min_points:
            break
            
        try:
            plane_model, voxel_inliers = ndt_ransac_segmentation(
                remaining_pcd, voxel_size=voxel_size
            )
            
            # Now find actual points that belong to this plane in original cloud
            points = np.asarray(remaining_pcd.points)
            a, b, c, d = plane_model
            
            # Calculate distance of all points to the plane
            distances = np.abs(a * points[:, 0] + b * points[:, 1] + c * points[:, 2] + d) / np.sqrt(a**2 + b**2 + c**2)
            
            # Find inliers in original point cloud
            actual_inliers = np.where(distances < 0.05)[0]  # 5cm threshold for original points
            
            if len(actual_inliers) < min_points:
                break
                
            # Create plane cloud for visualization
            plane_cloud = remaining_pcd.select_by_index(actual_inliers)
            colors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]
            plane_cloud.paint_uniform_color(colors[i % len(colors)])
            
            planes.append({
                "id": i,
                "plane_model": plane_model,
                "points": points[actual_inliers],
                "visual_cloud": plane_cloud,
                "num_points": len(actual_inliers),
                "voxel_size": voxel_size
            })
            
            print(f"Plane {i}: {len(actual_inliers)} points")
            
            # Remove detected points for next iteration
            remaining_pcd = remaining_pcd.select_by_index(actual_inliers, invert=True)
            
        except Exception as e:
            print(f"Error detecting plane {i}: {e}")
            break
    
    return planes


def region_growing_segmentation(point_cloud, min_points=100, max_points=50000):
    """
    Region growing segmentation for plane detection using normal consistency.
    
    Args:
        point_cloud: Input point cloud
        min_points: Minimum points for valid cluster
        max_points: Maximum points for valid cluster
        
    Returns:
        List of plane candidates with their properties
    """
    # Estimate normals for region growing
    point_cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.2, max_nn=30)
    )
    
    # Apply region growing clustering with more relaxed parameters
    labels = np.array(point_cloud.cluster_dbscan(
        eps=0.08,        # Increased distance threshold to match main.py
        min_points=max(50, min_points//10),  # Much lower minimum for initial clustering
        print_progress=False
    ))
    
    # Extract largest clusters as potential planes
    unique_labels, counts = np.unique(labels, return_counts=True)
    plane_candidates = []
    
    for label, count in zip(unique_labels, counts):
        if count > min_points and count < max_points and label != -1:  # Skip noise points
            indices = np.where(labels == label)[0]
            plane_cloud = point_cloud.select_by_index(indices)
            
            # Verify planarity through normal vector analysis
            normals = np.asarray(plane_cloud.normals)
            if normals.size > 0:
                normal_consistency = np.std(normals, axis=0).mean()
                if normal_consistency < 0.5:  # Relaxed planarity threshold
                    
                    # Fit plane model to this cluster
                    try:
                        plane_model, inliers = plane_cloud.segment_plane(
                            distance_threshold=0.01,
                            ransac_n=3,
                            num_iterations=100
                        )
                        
                        if len(inliers) > min_points:
                            plane_candidates.append({
                                'cloud': plane_cloud,
                                'indices': indices,
                                'consistency': normal_consistency,
                                'plane_model': plane_model,
                                'num_points': count
                            })
                    except:
                        continue
    
    return plane_candidates


def hybrid_ndt_region_segmentation(point_cloud: o3d.geometry.PointCloud,
                                  max_planes: int = 3,
                                  voxel_size: float = 0.05,
                                  min_points: int = 500) -> List[dict]:
    """
    Hybrid approach: NDT-RANSAC + Region Growing for robust plane detection.
    
    Args:
        point_cloud: Input point cloud
        max_planes: Maximum number of planes to detect
        voxel_size: Voxel size for NDT
        min_points: Minimum points for valid plane
        
    Returns:
        List of detected planes with enhanced information
    """
    planes = []
    remaining_pcd = point_cloud
    
    print("Running hybrid NDT + Region Growing segmentation...")
    
    # Step 1: Initial region growing to identify plane candidates
    print("  Step 1: Region growing pre-segmentation")
    region_candidates = region_growing_segmentation(remaining_pcd, min_points=min_points//4)
    print(f"  Found {len(region_candidates)} region candidates")
    
    # Fallback to pure NDT if region growing fails
    if len(region_candidates) == 0:
        print("  Fallback: Using pure NDT-RANSAC approach")
        return multi_plane_ndt_ransac(remaining_pcd, max_planes, voxel_size, min_points)
    
    # Step 2: Apply NDT-RANSAC to each region candidate
    print("  Step 2: NDT-RANSAC refinement")
    for i, candidate in enumerate(region_candidates[:max_planes]):
        try:
            # Apply NDT-RANSAC to refine the plane
            plane_model, voxel_inliers = ndt_ransac_segmentation(
                candidate['cloud'], voxel_size=voxel_size
            )
            
            # Get refined plane points
            points = np.asarray(candidate['cloud'].points)
            a, b, c, d = plane_model
            
            # Calculate distances to refined plane
            distances = np.abs(a * points[:, 0] + b * points[:, 1] + c * points[:, 2] + d) / np.sqrt(a**2 + b**2 + c**2)
            refined_inliers = np.where(distances < 0.03)[0]  # 3cm threshold
            
            if len(refined_inliers) < min_points:
                continue
            
            # Create refined plane cloud
            plane_cloud = candidate['cloud'].select_by_index(refined_inliers)
            colors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]
            plane_cloud.paint_uniform_color(colors[i % len(colors)])
            
            planes.append({
                "id": i,
                "plane_model": plane_model,
                "points": points[refined_inliers],
                "visual_cloud": plane_cloud,
                "num_points": len(refined_inliers),
                "voxel_size": voxel_size,
                "consistency": candidate['consistency'],
                "method": "hybrid_ndt_region"
            })
            
            print(f"    Plane {i}: {len(refined_inliers)} points (consistency: {candidate['consistency']:.3f})")
            
        except Exception as e:
            print(f"    Error refining plane {i}: {e}")
            continue
    
    return planes


def test_ndt_ransac():
    """Test function to compare NDT-RANSAC with sample data."""
    # Create a simple test point cloud with multiple planes
    points = []
    
    # Floor plane (z=0)
    floor_points = np.random.rand(1000, 3) * [4, 4, 0.1] + [0, 0, 0]
    points.extend(floor_points)
    
    # Wall plane (x=0)
    wall_points = np.random.rand(800, 3) * [0.1, 4, 3] + [0, 0, 0]
    points.extend(wall_points)
    
    # Add some noise
    noise_points = np.random.rand(200, 3) * [4, 4, 3]
    points.extend(noise_points)
    
    # Create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array(points))
    
    print("Testing NDT-RANSAC plane detection...")
    print(f"Input: {len(points)} points")
    
    # Test multi-plane detection
    planes = multi_plane_ndt_ransac(pcd, max_planes=3, voxel_size=0.1)
    
    print(f"Detected {len(planes)} planes")
    for plane in planes:
        a, b, c, d = plane["plane_model"]
        normal = np.array([a, b, c])
        normal = normal / np.linalg.norm(normal)
        print(f"  Plane {plane['id']}: {plane['num_points']} points, normal: [{normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f}]")
    
    # Visualize results
    if planes:
        visual_clouds = [plane["visual_cloud"] for plane in planes]
        o3d.visualization.draw_geometries(visual_clouds)
    
    return planes


def run_ndt_with_depth_image(depth_image_path: str, 
                             focal_length_mm: float = 35.0, 
                             sensor_type: str = "full_frame"):
    """
    Run NDT-RANSAC on depth image using functions from main.py
    """
    # Import functions from main.py
    import sys
    sys.path.append('.')
    from main import (load_depth_image, get_image_dimensions, 
                     create_camera_intrinsics, process_planes_to_json, 
                     verify_results, visualize_detected_planes)
    
    print("=" * 50)
    print("NDT-RANSAC WORKFLOW")
    print("=" * 50)
    
    # Step 1: Load depth image and create point cloud
    print("STEP 1: Loading depth image")
    depth_image = load_depth_image(depth_image_path)
    depth_o3d = o3d.geometry.Image(depth_image.astype(np.float32))
    
    image_width, image_height = get_image_dimensions(depth_image_path)
    print(f"Image: {image_width}x{image_height}")
    
    # Step 2: Create camera intrinsics
    print("\nSTEP 2: Creating camera intrinsics")
    intrinsic = create_camera_intrinsics(
        image_width=image_width,
        image_height=image_height,
        focal_length_mm=focal_length_mm,
        sensor_type=sensor_type,
    )
    
    # Step 3: Generate point cloud
    print("\nSTEP 3: Generating point cloud")
    depth_scale = depth_image.max() / 10.0
    print(f"Using depth_scale: {depth_scale:.2f}")
    
    pcd = o3d.geometry.PointCloud.create_from_depth_image(
        depth_o3d, intrinsic, depth_scale=depth_scale, depth_trunc=10.0, stride=1
    )
    
    # Clean point cloud
    pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    print(f"Clean point cloud: {len(pcd_clean.points)} points")
    
    # Step 4: Run NDT-RANSAC (pure approach works better)
    print("\nSTEP 4: Running NDT-RANSAC")
    planes = multi_plane_ndt_ransac(
        pcd_clean, 
        max_planes=3, 
        voxel_size=0.08,  # Match main.py threshold
        min_points=500
    )
    
    if not planes:
        print("No planes detected!")
        return None
    
    print(f"Detected {len(planes)} planes")
    
    # Convert to main.py format for comparison
    planes_info = []
    for plane in planes:
        planes_info.append({
            "id": plane["id"],
            "surface_type": f"ndt_surface_{plane['id']}",
            "visual_cloud": plane["visual_cloud"],
            "points": plane["points"],
            "plane_model": plane["plane_model"],
            "num_points": plane["num_points"],
            "consistency": plane.get("consistency", 0.0),
            "method": plane.get("method", "hybrid")
        })
    
    # Step 5: Process to JSON
    print("\nSTEP 5: Processing to JSON")
    result = process_planes_to_json(planes_info, image_width, image_height, intrinsic)
    
    # Step 6: Verification
    print("\nSTEP 6: Verification")
    verify_results(planes_info, result)
    
    # Step 7: Visualization
    print("\nSTEP 7: Visualization")
    visualize_detected_planes(planes_info)
    
    return result, planes_info


if __name__ == "__main__":
    # Run with the same image from main.py
    depth_image_path = "www.ikea.com_au_en_home-design_room_de.png"
    
    result, planes = run_ndt_with_depth_image(depth_image_path)
    
    if result:
        # Save results
        import json
        with open("hybrid_ndt_region_result.json", "w") as f:
            json.dump(result, f, indent=2)
        
        print(f"\n{'='*50}")
        print("NDT-RANSAC COMPLETE!")
        print(f"{'='*50}")
        print(f"JSON saved to: hybrid_ndt_region_result.json")
        print(f"Detected {len(result['surfaces'])} planes")