# Third-Party Notices and Source Data Terms

## EEAfford Code and Annotations

Original code in this repository is released under the [MIT License](LICENSE).
Aligned four-channel affordance masks, feasibility labels, split manifests, and provenance metadata are released for non-commercial academic research only; no upstream 3D geometry is redistributed. See [MASK_RELEASE_NOTICE.md](MASK_RELEASE_NOTICE.md).

## Upstream Geometry Sources

EEAfford references 1,558 object instances derived from two upstream datasets:
- **3D AffordanceNet** (837 objects): https://github.com/Gorilla-Lab-SCUT/AffordanceNet
- **PartNet-Mobility / SAPIEN** (721 objects): https://sapien.ucsd.edu/downloads

Source identifiers, category mappings, and point-cloud SHA-256 fingerprints are provided in `data/source_asset_mapping.csv` and `data/point_fingerprints.csv`. Users must obtain both upstream datasets independently and comply with their respective terms of use (including ShapeNet terms for PartNet-Mobility). Upstream software licenses do not grant redistribution rights for their underlying 3D assets. Please cite EEAfford together with 3D AffordanceNet, PartNet, PartNet-Mobility, and SAPIEN.

## PointNeXt / OpenPoints

The PointNeXt/OpenPoints backbone source under `external/PointNeXt/` is included under its original MIT License (copyright Guocheng Qian and original contributors). All original license files are retained intact inside `external/PointNeXt/`.
