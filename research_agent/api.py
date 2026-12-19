import asyncio
import hashlib
import hmac
import threading
from contextlib import asynccontextmanager
from time import perf_counter
from urllib.parse import urlparse

import httpx
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import SecretStr
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import PROJECT_NAME, __version__
from .config import Settings
from .db import NotFoundError, Store, now
from .demo_samples import seed_sample_projects
from .documents import add_document
from .llm import ModelClient, ModelError
from .retrieval_snapshots import SnapshotBusy, SnapshotConflict
from .schemas import (
    AnswerFromRetrievalInput,
    DocumentCreate,
    ProjectCreate,
    ProjectPatch,
    QueryInput,
    UnifiedSearchInput,
    URLInput,
)
from .semantic import EmbeddingError
from .sources import SourceError
from .text_retrieval import TextRetrieval
from .visual_errors import VisualModelError

MAX_BACKUP_PDF_BYTES = 100 * 1024 * 1024


def create_app(settings: Settings | None = None, model: ModelClient | None = None):
    settings = settings or Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(settings.data_dir / "research.sqlite")
    model = model or ModelClient(settings)
    local_answer = None
    if settings.local_answer_base_url:
        local_answer = ModelClient(
            settings.model_copy(
                update={
                    "model_base_url": settings.local_answer_base_url,
                    "model_name": settings.local_answer_model_name.strip(),
                    "model_api_key": SecretStr(""),
                    "model_allow_no_key": True,
                    "model_deepseek_thinking": "default",
                    "model_max_tokens": min(settings.model_max_tokens, 1024),
                }
            ),
            transport=getattr(model, "transport", None),
            local_answer=True,
        )
    text_retrieval = TextRetrieval(store, settings)
    app = FastAPI(title=f"{PROJECT_NAME} 科研工作台", version=__version__)
    app.state.store = store
    app.state.text_retrieval = text_retrieval
    app.state.settings = settings
    app.state.colsmol_encoder = None
    app.state.multimodal_reranker = None
    visual_lock = threading.Lock()
    visual_execution_lock = threading.RLock()
    unified_lock = asyncio.Lock()
    gpu_lock = asyncio.Lock()
    share_gpu = settings.local_answer_share_gpu and local_answer is not None

    def get_colsmol_encoder():
        if app.state.colsmol_encoder is not None:
            if share_gpu and getattr(app.state.colsmol_encoder, "device", "") == "cuda":
                try:
                    app.state.colsmol_encoder.model.to("cuda")
                except RuntimeError as exc:
                    raise VisualModelError("文档视觉模型无法移入显存，请检查 GPU 占用。") from exc
            return app.state.colsmol_encoder
        if not settings.colsmol_adapter_dir or not settings.colsmol_base_dir:
            raise VisualModelError("未配置文档视觉模型，请使用多模态启动方式。")
        with visual_lock:
            if app.state.colsmol_encoder is None:
                from .colsmol_encoder import ColSmolEncoder

                app.state.colsmol_encoder = ColSmolEncoder(
                    settings.colsmol_adapter_dir, settings.colsmol_base_dir, settings.visual_device
                )
        return app.state.colsmol_encoder

    def get_multimodal_reranker():
        if app.state.multimodal_reranker is not None:
            return app.state.multimodal_reranker
        with visual_lock:
            if app.state.multimodal_reranker is None:
                from .multimodal_reranker import QwenVLReranker, RemoteQwenVLReranker

                if settings.multimodal_reranker_url:
                    app.state.multimodal_reranker = RemoteQwenVLReranker(
                        settings.multimodal_reranker_url,
                        settings.multimodal_reranker_token.get_secret_value(),
                    )
                else:
                    app.state.multimodal_reranker = QwenVLReranker(
                        settings.multimodal_reranker_path,
                        settings.multimodal_reranker_device,
                        settings.multimodal_reranker_batch_size,
                        quantization=settings.multimodal_reranker_quantization,
                    )
        return app.state.multimodal_reranker

    def guarded_visual(function):
        # Both models may use the same 4 GB GPU; never run their inference concurrently.
        with visual_execution_lock:
            try:
                return function()
            finally:
                if share_gpu:
                    release_visual_gpu()

    async def run_visual(function):
        if not share_gpu:
            return await asyncio.to_thread(guarded_visual, function)
        async with gpu_lock:
            # /props 不唤醒睡眠中的 llama.cpp。上一次回答结束后等它交还显存。
            try:
                async with (
                    asyncio.timeout(10),
                    httpx.AsyncClient(trust_env=False, transport=getattr(model, "transport", None)) as client,
                ):
                    url = settings.local_answer_base_url.removesuffix("/v1") + "/props"
                    while True:
                        response = await client.get(url)
                        if response.status_code != 503:
                            props = response.raise_for_status().json()
                            if isinstance(props, dict) and props.get("is_sleeping") is True:
                                break
                        await asyncio.sleep(0.15)
            except (TimeoutError, ValueError, httpx.HTTPError) as exc:
                raise VisualModelError("未能确认本地回答模型已释放显存，请稍后重试。") from exc
            return await asyncio.to_thread(guarded_visual, function)

    def release_visual_gpu():
        import gc

        # ColSmol 可在内存中保留权重，量化重排器则重新加载以免破坏 NF4 状态。
        encoder = app.state.colsmol_encoder
        if getattr(encoder, "device", "") == "cuda":
            try:
                encoder.model.to("cpu")
            except RuntimeError:
                # 内存不足时丢弃缓存，下一次检索重新加载。
                app.state.colsmol_encoder = None
                del encoder
        if str(getattr(app.state.multimodal_reranker, "device", "")).startswith("cuda"):
            app.state.multimodal_reranker = None
        # PyTorch 的分配器不会主动把空闲缓存交给另一个进程。
        import torch

        gc.collect()
        torch.cuda.empty_cache()

    @asynccontextmanager
    async def answer_device(client):
        if not share_gpu or client is not local_answer:
            yield
            return
        async with gpu_lock:
            # asyncio 请求取消后，已启动的检索线程仍可能在释放权重。
            await asyncio.to_thread(wait_visual_worker)
            yield

    def wait_visual_worker():
        with visual_execution_lock:
            pass

    def deepseek_vision_enabled():
        endpoint = urlparse(settings.model_base_url)
        return bool(
            settings.model_configured
            and endpoint.scheme == "https"
            and endpoint.hostname == "api.deepseek.com"
            and settings.visual_answer_model_name == "deepseek-flash"
        )

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
        expose_headers=["Content-Disposition"],
    )

    @app.middleware("http")
    async def access_control(request: Request, call_next):
        if request.url.path.startswith("/api") and request.method != "OPTIONS":
            origin = request.headers.get("origin")
            if origin:
                try:
                    parsed = urlparse(origin)
                except ValueError:
                    return JSONResponse({"detail": "无效的请求来源"}, status_code=403)
                if parsed.netloc != request.url.netloc and parsed.hostname not in ("localhost", "127.0.0.1"):
                    return JSONResponse({"detail": "不允许此来源访问本地科研服务"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(NotFoundError)
    async def missing(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(SnapshotConflict)
    async def stale_snapshot(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(SnapshotBusy)
    async def busy_snapshot(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=423)

    @app.exception_handler(ModelError)
    async def model_failure(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(EmbeddingError)
    @app.exception_handler(VisualModelError)
    async def embedding_failure(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(SourceError)
    async def source_failure(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.get("/api/health")
    async def health():
        return dict(status="ok", version=__version__)

    @app.get("/api/settings")
    async def config():
        from .local_embeddings import MODEL_ID
        from .long_text_embeddings import LONG_MODEL_ID

        url = urlparse(settings.model_base_url)
        return dict(
            model_configured=settings.model_configured,
            answer_model_configured=local_answer is not None or settings.model_configured,
            local_answer_model_name=local_answer.settings.model_name if local_answer is not None else "",
            visual_answer_configured=local_answer is not None or deepseek_vision_enabled(),
            model_name=settings.model_name,
            model_base_url=f"{url.scheme}://{url.hostname or ''}"
            + (f":{url.port}" if url.port else "")
            + url.path,
            search_provider="arXiv / Crossref / Europe PMC",
            search_configured=True,
            embedding_model=settings.embedding_model if text_retrieval.embedding else "",
            embedding_note=(
                "本地 MiniLM 使用前 128 个 token（含特殊 token）；较长文本的后续部分不会进入向量。"
                if text_retrieval.embedding is not None and settings.embedding_model == MODEL_ID
                else "长文本模式将片段分窗口后加权平均；其检索效果仍需单独评测。"
                if text_retrieval.embedding is not None and settings.embedding_model == LONG_MODEL_ID
                else ""
            ),
            multimodal_reranker_configured=bool(
                settings.multimodal_reranker_url or settings.multimodal_reranker_path
            ),
            multimodal_reranker_remote=bool(settings.multimodal_reranker_url),
            capabilities=dict(
                pdf=True,
                docx=True,
                web_import=True,
                persistent_memory=True,
                semantic_search=text_retrieval.embedding is not None,
            ),
        )

    @app.get("/api/projects")
    async def projects():
        return store.projects()

    @app.post("/api/projects", status_code=201)
    async def create_project(data: ProjectCreate):
        return store.create_project(**data.model_dump())

    @app.patch("/api/projects/{pid}")
    async def edit_project(pid: str, data: ProjectPatch):
        before = store.project(pid)
        result = store.update_project(pid, data.model_dump(exclude_none=True))
        store.audit(pid, "project_updated", pid, before, result)
        return result

    @app.delete("/api/projects/{pid}")
    def delete_project(pid: str):
        store.delete_project(pid)
        return {"deleted": True}

    @app.get("/api/projects/{pid}/workspace")
    async def workspace(pid: str):
        return dict(
            project=store.project(pid),
            **{
                plural: store.list(pid, singular)
                for plural, singular in (
                    ("documents", "document"),
                    ("messages", "message"),
                    ("conversations", "conversation"),
                )
            },
        )

    @app.post("/api/projects/{pid}/conversations", status_code=201)
    async def create_conversation(pid: str):
        return store.put(pid, "conversation", dict(title="", updated_at=now(), pending_snapshot_id=None))

    @app.delete("/api/projects/{pid}/conversations/{cid}")
    def delete_conversation(pid: str, cid: str):
        store.delete_conversation(pid, cid)
        return {"deleted": True}

    @app.get("/api/projects/{pid}/conversations/{cid}/retrieval")
    async def conversation_retrieval(pid: str, cid: str):
        from .retrieval_snapshots import pending_retrieval

        return await asyncio.to_thread(pending_retrieval, store, pid, cid)

    @app.post("/api/demo")
    async def demo():
        return {"sample_project_ids": seed_sample_projects(store)}

    def answer_backend(*, visual=False):
        if local_answer is not None:
            return local_answer, local_answer.settings.model_name
        if visual and settings.model_name != settings.visual_answer_model_name:
            vision_settings = settings.model_copy(update={"model_name": settings.visual_answer_model_name})
            return ModelClient(
                vision_settings, transport=getattr(model, "transport", None)
            ), settings.visual_answer_model_name
        return model, settings.model_name

    def queue_document_text_index(pid: str, document: dict, background: BackgroundTasks):
        if text_retrieval.embedding is not None:
            background.add_task(text_retrieval.index_document_text, pid, document["id"])
        return document

    @app.post("/api/projects/{pid}/documents", status_code=201)
    async def create_document(pid: str, data: DocumentCreate, background: BackgroundTasks):
        document = add_document(store, pid, data.model_dump())
        return queue_document_text_index(pid, document, background)

    @app.post("/api/projects/{pid}/documents/upload", status_code=201)
    async def upload(pid: str, background: BackgroundTasks, file: UploadFile = File(...)):
        from .documents import parse_document

        store.project(pid)
        raw = await file.read(10 * 1024 * 1024 + 1)
        await file.close()
        if len(raw) > 10 * 1024 * 1024:
            raise HTTPException(413, "文件超过 10MB 限制")
        parsed = await asyncio.to_thread(parse_document, file.filename or "document.txt", raw)
        document = add_document(
            store,
            pid,
            dict(
                title=parsed.title,
                content=parsed.content,
                kind=parsed.kind,
                metadata=parsed.metadata,
                authors=parsed.metadata.get("authors", []),
                year=parsed.metadata.get("year"),
            ),
            pdf_data=parsed.pdf_data,
            pdf_pages=parsed.pdf_pages,
        )
        return queue_document_text_index(pid, document, background)

    @app.post("/api/projects/{pid}/documents/import", status_code=201)
    async def import_url(pid: str, data: URLInput, background: BackgroundTasks):
        from .sources import fetch_document

        store.project(pid)
        parsed = await fetch_document(data.url)
        document = add_document(
            store,
            pid,
            dict(
                title=parsed.title,
                content=parsed.content,
                url=parsed.metadata.get("url", data.url),
                kind=parsed.kind,
                metadata=parsed.metadata,
                authors=parsed.metadata.get("authors", []),
                year=parsed.metadata.get("year"),
            ),
            pdf_data=parsed.pdf_data,
            pdf_pages=parsed.pdf_pages,
        )
        return queue_document_text_index(pid, document, background)

    @app.post("/api/projects/{pid}/search")
    async def search(pid: str, data: QueryInput):
        from .sources import search_papers

        store.project(pid)
        result = await search_papers(data.query, data.limit, settings.search_api_key.get_secret_value())
        return dict(results=result, provider=result[0].get("provider", "arXiv") if result else "arXiv")

    @app.post("/api/projects/{pid}/retrieve/unified")
    async def unified_retrieve(pid: str, data: UnifiedSearchInput):
        from .multimodal import (
            CANDIDATE_LIMIT,
            PAGE_PREVIEW_CHARS,
            _read_page_rows,
            read_page_texts,
        )
        from .multimodal_late import index_late_document, search_late_pages
        from .multimodal_reranker import MultimodalRerankerError, rerank_candidates
        from .retrieval_snapshots import corpus_revision, create_snapshot
        from .unified_retrieval import fuse_results

        store.project(pid)
        if data.conversation_id:
            store.get(pid, "conversation", data.conversation_id)
        revision = corpus_revision(store, pid)
        query = data.query.strip()
        if not query:
            raise ValueError("请填写文字问题。")
        started = perf_counter()
        warnings = []
        pages = await asyncio.to_thread(_read_page_rows, store, pid, include_text=False)
        by_page_id = {page["id"]: page for page in pages}
        document_ids = list(dict.fromkeys(page["document_id"] for page in pages))
        has_chunks = await asyncio.to_thread(store.has_chunks, pid)
        if text_retrieval.embedding is None and has_chunks:
            warnings.append("文字语义模型未启用，本次文字检索仅使用词面匹配。请使用多模态启动方式。")
        indexed_now = {"visual": 0}
        visual_used = False
        reranker_configured = bool(
            settings.multimodal_reranker_url
            or settings.multimodal_reranker_path
            or app.state.multimodal_reranker
        )
        candidate_limit = (
            max(data.limit, settings.multimodal_reranker_candidates) if reranker_configured else data.limit
        )

        async with unified_lock:
            text_chunks = await text_retrieval.retrieve(pid, query, CANDIDATE_LIMIT)
            visual_results = []

            def visual_search():
                encoder = get_colsmol_encoder()
                # Reject unsupported queries before the potentially lengthy indexing step.
                query_vector = encoder.encode_query(query)
                for document_id in document_ids:
                    indexed_now["visual"] += index_late_document(store, pid, document_id, encoder)[
                        "indexed_now"
                    ]
                return search_late_pages(
                    store,
                    pid,
                    query,
                    CANDIDATE_LIMIT,
                    encoder,
                    query_vector=query_vector,
                    include_preview=False,
                )

            if pages:
                if app.state.colsmol_encoder is None and not (
                    settings.colsmol_adapter_dir and settings.colsmol_base_dir
                ):
                    warnings.append("文档视觉模型未启用，本次无法检索 PDF 图表和页面视觉信息。")
                else:
                    visual = await run_visual(visual_search)
                    visual_results = visual["results"]
                    visual_used = bool(visual_results)
                    warnings.extend(visual["trace"]["warnings"])

            results = fuse_results(text_chunks, pages, visual_results, limit=candidate_limit)
            missing = [
                result
                for result in results
                if result["kind"] == "page" and "text" not in by_page_id[result["id"]]
            ]
            missing_pages = [by_page_id[result["id"]] for result in missing]
            if missing_pages:
                texts = await asyncio.to_thread(read_page_texts, store, pid, missing_pages)
                for result in missing:
                    text = texts[result["id"]]
                    by_page_id[result["id"]]["text"] = text
                    result["text"] = text[:PAGE_PREVIEW_CHARS]

        rerank_trace = {"status": "not_run", "reason": "not_configured", "candidates": 0}
        if reranker_configured and results:
            try:

                def run_reranker():
                    return rerank_candidates(
                        store,
                        pid,
                        query,
                        results,
                        pages,
                        get_multimodal_reranker(),
                        limit=data.limit,
                    )

                async with unified_lock:
                    results, rerank_trace = await run_visual(run_reranker)
            except (MultimodalRerankerError, ValueError, OSError) as exc:
                warnings.append(f"多模态重排未完成：{exc} 已保留原检索排序。")
                rerank_trace = {"status": "failed", "reason": "rerank_failed", "candidates": len(results)}
                results = results[: data.limit]
            except Exception:
                warnings.append("多模态重排未完成，请检查模型和设备；已保留原检索排序。")
                rerank_trace = {"status": "failed", "reason": "rerank_failed", "candidates": len(results)}
                results = results[: data.limit]
        elif reranker_configured:
            rerank_trace = {"status": "not_run", "reason": "no_candidates", "candidates": 0}
        retrieval = {
            "results": results,
            "trace": {
                "text_semantic_configured": text_retrieval.embedding is not None,
                "visual_used": visual_used,
                "pages": len(pages),
                "indexed_now": indexed_now,
                "elapsed_ms": round((perf_counter() - started) * 1000),
                "warnings": list(dict.fromkeys(warnings)),
                "multimodal_rerank": rerank_trace,
                "multimodal_rerank_remote": bool(settings.multimodal_reranker_url),
            },
        }
        snapshot = create_snapshot(
            store, pid, query, results, retrieval["trace"], revision, conversation_id=data.conversation_id
        )
        if data.conversation_id:
            retrieval["conversation"] = store.get(pid, "conversation", data.conversation_id)
        retrieval["snapshot_id"] = snapshot["id"]
        return retrieval

    @app.post("/api/projects/{pid}/answer-from-retrieval")
    async def answer_from_retrieval(pid: str, data: AnswerFromRetrievalInput):
        from .retrieval_snapshots import (
            ANSWER_TIMEOUT_SECONDS,
            assert_revision,
            claim_answer,
            commit_answer,
            release_answer,
        )
        from .visual_answer import answer_from_sources, prepare_sources

        snapshot, lease = claim_answer(store, pid, data.snapshot_id)
        if lease is None:
            return snapshot["answer_result"]
        try:
            async with asyncio.timeout(ANSWER_TIMEOUT_SECONDS):
                if local_answer is None and not settings.model_configured:
                    raise ModelError("尚未配置回答模型。检索结果已保留，配置模型后可重试。")
                sources, images = await asyncio.to_thread(
                    prepare_sources,
                    store,
                    pid,
                    snapshot["results"],
                    include_images=local_answer is not None or deepseek_vision_enabled(),
                )
                assert_revision(store, pid, snapshot)
                if not sources:
                    raise ValueError("本批结果没有可用于回答的原文或页面，请重新检索。")
                answer_model, answer_model_name = answer_backend(visual=bool(images))
                # Only the snapshot supplies evidence. History can clarify a follow-up question.
                documents = store.list(pid, "document")
                async with answer_device(answer_model):
                    result = await answer_from_sources(
                        answer_model,
                        snapshot["question"],
                        sources,
                        images,
                        documents,
                        history=store.conversation_history(pid, snapshot["conversation_id"])
                        if snapshot.get("conversation_id")
                        else [],
                    )
                result.update(snapshot_id=snapshot["id"], used_sources=sources)
                result["answer_trace"].update(
                    model=answer_model_name,
                    snapshot_id=snapshot["id"],
                    retrieval_reused=True,
                    retrieval=snapshot["trace"],
                )
                commit_answer(store, pid, snapshot["id"], lease, result)
                return result
        except TimeoutError:
            raise ModelError("本次回答超时，检索结果已保留，请稍后重试。") from None
        finally:
            release_answer(store, pid, snapshot["id"], lease)

    @app.get("/api/projects/{pid}/documents/{document_id}/pages/{page_number}/image")
    async def pdf_page_image(
        pid: str,
        document_id: str,
        page_number: int,
        pdf_sha256: str | None = Query(default=None, pattern=r"^[0-9a-f]{64}$"),
        image_sha256: str | None = Query(default=None, pattern=r"^[0-9a-f]{64}$"),
    ):
        from .multimodal import preview_page

        asset = store.pdf_asset(pid, document_id)
        if pdf_sha256 and (asset is None or not hmac.compare_digest(asset["sha256"], pdf_sha256)):
            raise HTTPException(409, "论文原件已变化，无法显示该历史回答引用的原页。")
        data = await asyncio.to_thread(preview_page, store, pid, document_id, page_number)
        if image_sha256 and not hmac.compare_digest(hashlib.sha256(data).hexdigest(), image_sha256):
            raise HTTPException(409, "页面图像已变化，无法显示该历史回答引用的原页。")
        return Response(content=data, media_type="image/png")

    @app.get("/api/projects/{pid}/documents/{document_id}/original")
    async def pdf_original(pid: str, document_id: str):
        from .multimodal import original_pdf

        data = await asyncio.to_thread(original_pdf, store, pid, document_id)
        return Response(
            content=data,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="document-{document_id}.pdf"'},
        )

    assets = settings.frontend_dir / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/favicon.svg", include_in_schema=False)
    async def favicon():
        path = settings.frontend_dir / "favicon.svg"
        if not path.is_file():
            raise HTTPException(404, "图标不存在")
        return FileResponse(path, media_type="image/svg+xml")

    @app.get("/{path:path}")
    async def frontend(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "接口不存在")
        index = settings.frontend_dir / "index.html"
        if not index.exists():
            return JSONResponse(
                {
                    "detail": "前端尚未构建。请在 frontend 执行 npm install 和 npm run build。",
                    "api_docs": "/docs",
                },
                status_code=503,
            )
        return FileResponse(index)

    return app
