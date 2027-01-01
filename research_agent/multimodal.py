"""Project-scoped, page-level visual retrieval with inspectable rank fusion."""

from __future__ import annotations

import hashlib
import json
import math

import pymupdf

from .retrieval_snapshots import SnapshotConflict

MAX_PAGES_PER_SEARCH = 5000
RENDER_VERSION = f"pymupdf-{pymupdf.VersionBind}-max1536-v1"
RRF_K = 60
CANDIDATE_LIMIT = 100
PAGE_PREVIEW_CHARS = 1200


def _checked_asset(store, project_id, document_id):
    asset = store.pdf_asset(project_id, document_id, include_data=True)
    if asset is None:
        raise ValueError("这份资料没有保存 PDF 原件；请重新上传原文件。")
    if hashlib.sha256(asset["pdf"]).hexdigest() != asset["sha256"]:
        raise ValueError("PDF 原件校验失败，已停止处理。")
    return asset


def render_page(pdf: bytes, page_number: int) -> bytes:
    if type(page_number) is not int or page_number < 1:
        raise ValueError("页码无效。")
    try:
        with pymupdf.open(stream=pdf, filetype="pdf") as doc:
            if page_number > len(doc):
                raise ValueError("页码超出 PDF 范围。")
            page = doc[page_number - 1]
            width, height = float(page.rect.width), float(page.rect.height)
            if not all(math.isfinite(value) and value > 0 for value in (width, height)):
                raise ValueError("PDF 页面尺寸无效。")
            scale = min(2.0, 1536.0 / max(width, height))
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale), alpha=False, colorspace=pymupdf.csRGB
            )
            if pixmap.width * pixmap.height > 2_400_000:
                raise ValueError("PDF 页面渲染尺寸超限。")
            return pixmap.tobytes("png")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("PDF 页面无法渲染。") from exc


def preview_page(store, project_id, document_id, page_number):
    asset = _checked_asset(store, project_id, document_id)
    return render_page(asset["pdf"], page_number)


def original_pdf(store, project_id, document_id):
    return _checked_asset(store, project_id, document_id)["pdf"]


def _read_page_rows(store, project_id, document_ids=None, *, limit_pages=True, include_text=True):
    documents = store.document_metadata(project_id)
    if document_ids is not None:
        if not document_ids or len(set(document_ids)) != len(document_ids):
            raise ValueError("资料选择不能为空或包含重复项。")
        for document_id in document_ids:
            store.get(project_id, "document", document_id)
    selected = {doc["id"]: doc for doc in documents if document_ids is None or doc["id"] in document_ids}
    text_column = "p.text" if include_text else "NULL"
    with store.connect() as conn:
        raw = conn.execute(
            f"SELECT p.document_id,p.page_number,{text_column},a.sha256 FROM pdf_pages p "
            "JOIN pdf_assets a ON a.project_id=p.project_id AND a.document_id=p.document_id "
            "WHERE p.project_id=? ORDER BY p.document_id,p.page_number",
            (project_id,),
        ).fetchall()
    pages = [
        {
            "id": f"{doc_id}:p{page}",
            "document_id": doc_id,
            "page_number": page,
            "title": selected[doc_id]["title"],
            **({"text": text} if include_text else {}),
            "locator": f"第 {page} 页",
            "pdf_sha256": sha,
        }
        for doc_id, page, text, sha in raw
        if doc_id in selected
    ]
    if limit_pages and len(pages) > MAX_PAGES_PER_SEARCH:
        raise ValueError(f"本次选择超过 {MAX_PAGES_PER_SEARCH} 页，请缩小资料范围。")
    return pages


def read_page_texts(store, project_id, pages):
    if not pages:
        return {}
    scope = json.dumps([(page["document_id"], page["page_number"], page["pdf_sha256"]) for page in pages])
    with store.connect() as conn:
        rows = conn.execute(
            """SELECT p.document_id, p.page_number, p.text
               FROM json_each(?) AS wanted CROSS JOIN pdf_pages AS p
               JOIN pdf_assets AS a ON a.project_id=p.project_id AND a.document_id=p.document_id
               WHERE p.project_id=? AND p.document_id=json_extract(wanted.value, '$[0]')
                 AND p.page_number=json_extract(wanted.value, '$[1]')
                 AND a.sha256=json_extract(wanted.value, '$[2]')""",
            (scope, project_id),
        )
        texts = {f"{doc_id}:p{page_number}": text for doc_id, page_number, text in rows}
    if len(texts) != len(pages):
        raise SnapshotConflict("PDF 原页已发生变化，请重新检索。")
    return texts


def _attach_page_previews(store, project_id, pages):
    pending = [page for page in pages if "text" not in page]
    texts = read_page_texts(store, project_id, pending)
    for page in pages:
        page["text"] = page.get("text", texts.get(page["id"], ""))[:PAGE_PREVIEW_CHARS]
