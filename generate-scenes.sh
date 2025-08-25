#!/bin/bash
set -e

if [ -z "$1" ]; then
  echo "Usage: $0 <frames_folder>"
  exit 1
fi

FRAMES=$1
PROJECT=colmap_project

mkdir -p $PROJECT/sparse
mkdir -p $PROJECT/dense

echo "==> Running feature extraction..."
colmap feature_extractor \
    --database_path $PROJECT/database.db \
    --image_path $FRAMES \
    --SiftExtraction.use_gpu 1

echo "==> Running feature matching..."
colmap exhaustive_matcher \
    --database_path $PROJECT/database.db \
    --SiftMatching.use_gpu 1

echo "==> Running sparse reconstruction..."
colmap mapper \
    --database_path $PROJECT/database.db \
    --image_path $FRAMES \
    --output_path $PROJECT/sparse

echo "==> Undistorting images..."
colmap image_undistorter \
    --image_path $FRAMES \
    --input_path $PROJECT/sparse/0 \
    --output_path $PROJECT/dense \
    --output_type COLMAP \
    --max_image_size 2000

echo "==> Dense stereo..."
colmap patch_match_stereo \
    --workspace_path $PROJECT/dense \
    --workspace_format COLMAP \
    --PatchMatchStereo.geom_consistency true

echo "==> Stereo fusion..."
colmap stereo_fusion \
    --workspace_path $PROJECT/dense \
    --workspace_format COLMAP \
    --input_type geometric \
    --output_path $PROJECT/dense/fused.ply

echo "==> Converting PLY to OFF..."
python3 - <<'EOF'
import open3d as o3d
pcd = o3d.io.read_point_cloud("colmap_project/dense/fused.ply")
mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)
o3d.io.write_triangle_mesh("scene.off", mesh)
EOF

echo "==> Done! Output saved as scene.off and colmap_project/"
