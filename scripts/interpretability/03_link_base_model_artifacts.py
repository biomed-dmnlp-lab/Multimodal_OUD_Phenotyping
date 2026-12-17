"""Link (relative symlinks) the existing 07 M4 attribution outputs and the 01 impurity importance.

Symlinks keep one source of truth and avoid duplicating files that contain note text.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "12_multiclass_l2_stacking_interpretability"
R07 = ROOT / "results" / "07_multiclass_gated_fusion_interpretability"
R01 = ROOT / "results" / "01_structured_features_multiclass_baseline"

LINKS = {
    OUT / "base_model_text_attribution" / "m4_gated_fusion_07": [
        R07 / "text_concept_attribution.csv", R07 / "text_note_type_importance.csv",
        R07 / "text_note_owen_shap.csv", R07 / "text_chunk_owen_shap.csv",
        R07 / "phi_text" / "text_segment_occlusion.csv", R07 / "phi_text" / "representative_encounters.html",
        R07 / "phi_text" / "fig6_representative_segments.png", R07 / "phi_text" / "fig6_representative_segments.pdf",
        R07 / "fig4_text_concepts.png", R07 / "fig4_text_concepts.pdf",
        R07 / "fig5_text_note_types_concentration.png", R07 / "fig5_text_note_types_concentration.pdf",
        R07 / "run_summary.json", R07 / "reproduction_check.csv",
    ],
    OUT / "base_model_structured_shap" / "m4_gated_fusion_07": [
        R07 / "structured_owen_shap.csv", R07 / "structured_feature_importance.csv",
        R07 / "structured_block_importance.csv", R07 / "fig2_structured_beeswarm.png",
        R07 / "fig2_structured_beeswarm.pdf", R07 / "fig3_structured_global_and_blocks.png",
        R07 / "fig3_structured_global_and_blocks.pdf", R07 / "run_summary.json",
    ],
    OUT / "base_model_structured_shap" / "structured_xgb01_impurity_importance": [R01 / "feature_importance.csv"],
}


def main():
    manifest = []
    for dest_dir, sources in LINKS.items():
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in sources:
            assert src.exists(), src
            link = dest_dir / src.name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(os.path.relpath(src, dest_dir))
            assert link.resolve() == src.resolve()
            manifest.append({"link": str(link.relative_to(OUT)), "target": str(src.relative_to(ROOT)),
                             "sha256": hashlib.sha256(src.read_bytes()).hexdigest()})
    (OUT / "base_model_links_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(manifest)} links created")


if __name__ == "__main__":
    main()
