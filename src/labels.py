# =============================================================================
# Label conversion helpers
# =============================================================================
#
# Converts hand-drawn GeoJSON tree crown polygons to YOLO segmentation txt labels.
#
# Input:
#   GeoJSON polygons in map coordinates
#
# Output:
#   YOLO segmentation txt format:
#
#     class_id x1 y1 x2 y2 x3 y3 ...
#
# where x/y values are normalized image coordinates between 0 and 1.
#
# =============================================================================

import geopandas as gpd
import rasterio


def polygon_to_yolo_segmentation(geom, transform, width, height, class_id):
    """
    Convert one polygon geometry from map coordinates to YOLO segmentation format.

    Parameters
    ----------
    geom : shapely geometry
        Polygon or MultiPolygon geometry.
    transform : affine.Affine
        Raster affine transform.
    width : int
        Raster width in pixels.
    height : int
        Raster height in pixels.
    class_id : int
        YOLO class ID.

    Returns
    -------
    list[str]
        YOLO segmentation label lines.
    """
    if geom is None or geom.is_empty:
        return []

    if not geom.is_valid:
        geom = geom.buffer(0)

    if geom.is_empty:
        return []

    if geom.geom_type == "Polygon":
        polygons = [geom]
    elif geom.geom_type == "MultiPolygon":
        polygons = list(geom.geoms)
    else:
        return []

    yolo_lines = []

    for poly in polygons:
        if poly.is_empty or not poly.is_valid:
            continue

        coords = list(poly.exterior.coords)
        yolo_coords = []

        for x_map, y_map in coords:
            row, col = rasterio.transform.rowcol(transform, x_map, y_map)

            x_norm = col / width
            y_norm = row / height

            x_norm = min(max(x_norm, 0.0), 1.0)
            y_norm = min(max(y_norm, 0.0), 1.0)

            yolo_coords.extend([x_norm, y_norm])

        # At least 3 points needed: x1 y1 x2 y2 x3 y3
        if len(yolo_coords) < 6:
            continue

        unique_points = set(
            (round(yolo_coords[i], 6), round(yolo_coords[i + 1], 6))
            for i in range(0, len(yolo_coords), 2)
        )

        if len(unique_points) < 3:
            continue

        line = str(class_id) + " " + " ".join(f"{v:.6f}" for v in yolo_coords)
        yolo_lines.append(line)

    return yolo_lines


def geojson_to_yolo_labels(tif_path, geojson_path, txt_path, class_id):
    """
    Convert one GeoJSON label file to one YOLO segmentation txt file.

    If the GeoJSON CRS differs from the raster CRS, labels are reprojected to
    the raster CRS before pixel coordinates are calculated.

    Parameters
    ----------
    tif_path : Path
        Matching GeoTIFF image tile.
    geojson_path : Path
        GeoJSON polygon label file.
    txt_path : Path
        Output YOLO txt label path.
    class_id : int
        YOLO class ID.

    Returns
    -------
    int
        Number of converted polygon instances.
    """
    with rasterio.open(tif_path) as src:
        transform = src.transform
        width = src.width
        height = src.height
        raster_crs = src.crs

    gdf = gpd.read_file(geojson_path)

    if gdf.empty:
        txt_path.write_text("")
        return 0

    if gdf.crs is None:
        raise ValueError(f"GeoJSON has no CRS: {geojson_path}")

    if gdf.crs != raster_crs:
        gdf = gdf.to_crs(raster_crs)

    all_lines = []

    for geom in gdf.geometry:
        lines = polygon_to_yolo_segmentation(
            geom=geom,
            transform=transform,
            width=width,
            height=height,
            class_id=class_id,
        )
        all_lines.extend(lines)

    txt_path.write_text("\n".join(all_lines))

    return len(all_lines)


def load_yolo_segmentation_label(label_path, image_width, image_height):
    """
    Load YOLO segmentation labels and convert normalized coordinates back to pixels.

    Useful for visual label checks.

    Returns
    -------
    list[tuple[int, list[list[float]]]]
        List of class ID and polygon coordinate pairs.
    """
    import numpy as np

    polygons = []

    if not label_path.exists():
        return polygons

    text = label_path.read_text().strip()

    if text == "":
        return polygons

    for line in text.splitlines():
        parts = line.strip().split()

        if len(parts) < 7:
            continue

        class_id = int(parts[0])
        coords = np.array([float(v) for v in parts[1:]])

        if len(coords) % 2 != 0:
            continue

        xy = coords.reshape(-1, 2)

        xy[:, 0] *= image_width
        xy[:, 1] *= image_height

        polygons.append((class_id, xy))

    return polygons