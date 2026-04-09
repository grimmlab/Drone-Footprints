import rasterio
from rasterio.merge import merge
from pathlib import Path
import argparse

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('tiff_folder', type=str, help="Path to the folder, where drone-footprints saves geotiff files.")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = get_args()
    path = Path(args.tiff_folder)
    path_out = path.parent / "merged"
    path_out.mkdir(parents=True, exist_ok=True)
    raster_files = list(path.iterdir())
    raster_to_mosaic = []

    for p in raster_files:
        raster = rasterio.open(p)
        raster_to_mosaic.append(raster)

    mosaic, output = merge(raster_to_mosaic, method='first', nodata=0)
    output_meta = raster.meta.copy()
    output_meta.update(
        {"driver": "GTiff",
         "height": mosaic.shape[1],
         "width": mosaic.shape[2],
         "transform": output,
         }
    )
    with rasterio.open(f"{str(path_out)}/merged.tiff", "w", **output_meta) as m:
        m.write(mosaic)