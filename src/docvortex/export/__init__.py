"""文档副本与素材字节的公开导出边界。"""

from ._images import attach_pdf_asset_manifest
from .files import materialize_middle, validate_materialized_assets
from .html import embed_html_images
from .rematerialize import AssetIntegrityError, rematerialize_pdf_assets

__all__ = [
    "AssetIntegrityError",
    "attach_pdf_asset_manifest",
    "embed_html_images",
    "materialize_middle",
    "rematerialize_pdf_assets",
    "validate_materialized_assets",
]
