"""Assistant mode: conversational memory, retrieval and reviewable tools."""
from __future__ import annotations

import html as html_lib
import json
import re
import time
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag import model_registry, pipeline
from app.repositories import content
from app.repositories import conversations as conversations_repo
from app.services import proposals as proposals_service
from app.services.analysis import AnalysisBackend, AtlasRetriever, resolve_inference_choice
from app.services.inference import InferenceService

log = get_logger(__name__)

ASSISTANT_PROMPT = """You are a clinical guideline assistant in a chat.
Use the conversation context and the supplied guideline evidence. Do not invent guideline citations.
If the loaded guideline evidence does not answer the question, say so clearly. You may then give a short general medical answer, but label it as "General medical information - not guideline-verified".
Do not give patient-specific orders without the required data. Mention urgent red flags when relevant.
Be concise, avoid repeating sentences, and cite guideline statements as [C1], [C2].
Conversation context:
{memory}

Guideline evidence:
{evidence}

User message:
{message}
"""


def _event(name: str, data: Any) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _tool_summary(name: str, result: Any) -> str:
    if name == "rag_search":
        return f"Retrieved {result.get('count', 0)} guideline passages"
    if name == "web_search":
        return f"Found {len(result.get('results') or [])} external web results"
    if name == "open_chunk":
        return f"Opened chunk {result.get('id')}"
    if name == "data_health":
        return "Read workspace data health"
    return f"Created {name} proposal"


async def _web_search(query: str, limit: int = 5) -> dict[str, Any]:
    settings = get_settings()
    url = getattr(settings, "web_search_api_url", "") or "https://api.duckduckgo.com/"
    results: list[dict[str, str]] = []
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                url,
                params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            )
            response.raise_for_status()
            data = response.json()
    except Exception as exc:
        log.warning("web_search_failed", error=str(exc))
        data = {}
    abstract = str(data.get("AbstractText") or "").strip()
    if abstract:
        results.append(
            {
                "title": data.get("Heading") or query,
                "url": data.get("AbstractURL") or "",
                "snippet": abstract[:600],
            }
        )
    for topic in data.get("RelatedTopics") or []:
        if len(results) >= limit:
            break
        if not isinstance(topic, dict):
            continue
        if topic.get("Text") and topic.get("FirstURL"):
            results.append(
                {
                    "title": str(topic.get("Text", ""))[:120],
                    "url": topic["FirstURL"],
                    "snippet": str(topic.get("Text", ""))[:600],
                }
            )
    if not results:
        # Instant Answer often has no result for a clinical query. Use the
        # HTML endpoint as a real web-search fallback.
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                response = await client.get(
                    "https://html.duckduckgo.com/html/",
                    params={"q": query},
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                response.raise_for_status()
                text = response.text
            blocks = re.findall(
                r'<div class="links_main links_deep result__body">(.*?)</div>\s*</div>',
                text,
                re.S,
            )
            for block in blocks:
                link = re.search(
                    r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                    block,
                    re.S,
                )
                snippet_match = re.search(
                    r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>', block, re.S
                )
                if not link:
                    continue
                href = html_lib.unescape(link.group(1))
                parsed = urlparse(href)
                query_params = parse_qs(parsed.query)
                if "uddg" in query_params:
                    href = unquote(query_params["uddg"][0])
                title = re.sub(r"<[^>]+>", "", link.group(2))
                snippet = (
                    re.sub(r"<[^>]+>", "", snippet_match.group(1))
                    if snippet_match
                    else ""
                )
                results.append(
                    {
                        "title": html_lib.unescape(title).strip()[:200],
                        "url": href,
                        "snippet": html_lib.unescape(snippet).strip()[:600],
                    }
                )
                if len(results) >= limit:
                    break
        except Exception as exc:
            log.warning("web_search_html_failed", error=str(exc))
    return {"query": query, "results": results[:limit], "provider": "duckduckgo"}


async def _execute_tool(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    conversation_id: str,
    user_id: str,
    retriever: AtlasRetriever,
    tool: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    if tool == "rag_search":
        query = str(args.get("query") or "").strip()
        result = await retriever.retrieve(query)
        return {
            "chunks": result.get("chunks") or [],
            "count": len(result.get("chunks") or []),
            "context": result.get("context") or "",
        }
    if tool == "open_chunk":
        chunk = await content.get_chunk(db, workspace_id, str(args.get("chunkId") or ""))
        if not chunk:
            return {"error": "chunk not found"}
        return {
            "id": str(chunk["_id"]),
            "documentId": chunk["documentId"],
            "page": chunk.get("page"),
            "section": chunk.get("section"),
            "status": chunk.get("status"),
            "indexStatus": chunk.get("indexStatus"),
            "text": chunk.get("text"),
        }
    if tool == "web_search":
        return await _web_search(str(args.get("query") or ""))
    if tool == "data_health":
        settings = get_settings()
        return {
            "documents": await db.documents.count_documents({"workspaceId": workspace_id}),
            "indexedChunks": await db.chunks.count_documents(
                {"workspaceId": workspace_id, "indexStatus": "indexed"}
            ),
            "vectorIndex": settings.vector_index_name,
            "textIndex": settings.text_index_name,
        }
    if tool in {
        "chunk_edit",
        "merge",
        "split",
        "archive",
        "reparse",
        "rechunk",
    }:
        proposal = await proposals_service.create_proposal(
            db,
            workspace_id=workspace_id,
            conversation_id=conversation_id,
            user_id=user_id,
            proposal_type=tool,
            payload=args,
            summary=str(args.get("summary") or args.get("reason") or f"{tool} proposal"),
        )
        return {
            "proposalId": str(proposal["_id"]),
            "status": "pending",
            "summary": proposal["summary"],
        }
    return {"error": f"unknown tool: {tool}"}


def _detect_tool(message: str) -> tuple[str, dict[str, Any]] | None:
    """Deterministic tool routing for explicit requests; keeps chat predictable."""
    text = message.lower()
    chunk_match = re.search(r"\b([0-9a-f]{24})\b", message)
    if chunk_match and any(word in text for word in ("edit", "merge", "split", "archive")):
        chunk_id = chunk_match.group(1)
        if "merge" in text:
            ids = re.findall(r"\b[0-9a-f]{24}\b", message)
            if len(ids) >= 2:
                return "merge", {"ids": ids, "summary": "Merge selected chunks"}
        if "split" in text:
            split_match = re.search(r"(?is)\binto:\s*(.+)", message)
            parts = (
                re.split(r"\s*\|\|\s*|\n+", split_match.group(1))
                if split_match
                else []
            )
            if len(parts) >= 2:
                return "split", {"chunkId": chunk_id, "texts": parts, "summary": "Split chunk"}
            return "split", {"chunkId": chunk_id, "texts": [], "summary": "Split chunk (needs review)"}
        if "archive" in text:
            return "archive", {"chunkId": chunk_id, "summary": "Archive chunk"}
        replacement = re.search(r"(?is)\bto:\s*(.+)", message)
        return "chunk_edit", {
            "chunkId": chunk_id,
            "text": replacement.group(1).strip() if replacement else "",
            "summary": "Edit chunk",
        }
    if "data health" in text or "index health" in text:
        return "data_health", {}
    if "web search" in text or "search the web" in text or "internet" in text or "latest" in text:
        return "web_search", {"query": message}
    if "open chunk" in text and chunk_match:
        return "open_chunk", {"chunkId": chunk_match.group(1)}
    if "reparse" in text and chunk_match:
        return "reparse", {"documentId": chunk_match.group(1)}
    if "rechunk" in text and chunk_match:
        return "rechunk", {"documentId": chunk_match.group(1)}
    return None


def _memory_text(conversation: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    parts = []
    if conversation.get("summary"):
        parts.append("Earlier conversation summary: " + conversation["summary"])
    for message in messages[-8:]:
        role = message.get("role")
        content = str(message.get("content") or "")[:1200]
        if content:
            parts.append(f"{role}: {content}")
    return "\n".join(parts) or "No earlier conversation."


async def _summarize_if_needed(
    db: AsyncDatabase,
    conversation: dict[str, Any],
    backend: AnalysisBackend,
    messages: list[dict[str, Any]],
) -> None:
    approximate = sum(len(str(message.get("content") or "")) for message in messages) // 4
    if approximate < 6000:
        return
    try:
        prompt = (
            "Summarize the durable clinical facts and user preferences in this conversation. "
            "Do not include PHI, names, record numbers or contact details. Keep it under 200 words.\n\n"
            + _memory_text(conversation, messages)
        )
        summary = await backend.generate_low_reasoning(prompt, 400)
        await conversations_repo.update_conversation(
            db,
            str(conversation["_id"]),
            {"summary": summary.strip(), "tokenCount": approximate},
        )
    except Exception as exc:
        log.warning("conversation_summary_failed", error=str(exc))


async def stream_chat(
    db: AsyncDatabase,
    *,
    inference: InferenceService,
    workspace_id: str,
    user: dict[str, Any],
    body: dict[str, Any],
) -> AsyncIterator[str]:
    started = time.monotonic()
    settings = get_settings()
    user_id = str(user["_id"])
    message = str(body.get("message") or "").strip()
    conversation_id = body.get("conversationId")
    provider, model_id = await resolve_inference_choice(
        db,
        workspace_id=workspace_id,
        provider=body.get("provider"),
        model=body.get("model"),
    )
    speed = model_registry.speed_profile(body.get("speedMode"))
    try:
        model_profile = await model_registry.get_model(settings, model_id)
    except ValueError:
        model_profile = (await model_registry.get_models(settings))[0]
    reasoning = model_registry.normalize_reasoning(
        model_profile, body.get("reasoningEffort"), speed
    )
    conversation: dict[str, Any] | None = None
    if not conversation_id:
        conversation = await conversations_repo.create_conversation(
            db,
            workspace_id=workspace_id,
            user_id=user_id,
            title=message,
            model=model_profile.id,
            speed_mode=speed.id,
            reasoning_effort=reasoning,
        )
        conversation_id = str(conversation["_id"])
    else:
        conversation = await conversations_repo.get_conversation(
            db, workspace_id, str(conversation_id), user_id
        )
    if not conversation:
        yield _event("error", {"detail": "Conversation not found"})
        return
    yield _event(
        "conversation",
        {
            "id": conversation_id,
            "title": conversation.get("title"),
            "model": model_profile.id,
            "speedMode": speed.id,
            "reasoningEffort": reasoning,
        },
    )
    await conversations_repo.add_message(
        db,
        conversation_id=conversation_id,
        workspace_id=workspace_id,
        role="user",
        content=message,
    )
    yield _event("status", {"message": "Understanding the request"})

    retriever = AtlasRetriever(
        db=db,
        inference=inference,
        workspace_id=workspace_id,
        include_draft=False,
        min_score=0.30,
        top_k=speed.topK,
        num_candidates=speed.vectorCandidates,
        candidate_limit=speed.candidateLimit,
    )
    backend = AnalysisBackend(
        retriever=retriever,
        inference=inference,
        provider=provider,
        model=model_profile.id,
        reasoning_effort=reasoning,
    )
    tool_calls: list[dict[str, Any]] = []
    tool_result: dict[str, Any] | None = None
    detected = _detect_tool(message)
    if body.get("webSearch") and not detected:
        detected = ("web_search", {"query": message})
    if detected:
        tool, args = detected
        yield _event("tool", {"tool": tool, "status": "running", "args": args})
        result = await _execute_tool(
            db,
            workspace_id=workspace_id,
            conversation_id=conversation_id,
            user_id=user_id,
            retriever=retriever,
            tool=tool,
            args=args,
        )
        tool_calls.append(
            {
                "tool": tool,
                "args": args,
                "status": "ok" if "error" not in result else "error",
                "summary": _tool_summary(tool, result),
                "result": result,
            }
        )
        yield _event(
            "tool",
            {
                "tool": tool,
                "status": "ok" if "error" not in result else "error",
                "summary": _tool_summary(tool, result),
                "result": result,
            },
        )
        tool_result = result

    if detected and tool_result is not None:
        tool_name, _ = detected
        if tool_name in {"archive", "merge", "split", "chunk_edit", "reparse", "rechunk"}:
            proposal_id = tool_result.get("proposalId")
            if proposal_id:
                content = (
                    f"I created a **{tool_name}** proposal (`{proposal_id}`). "
                    "No corpus change has been applied. Review it in the Pending proposals panel "
                    "and approve or reject it."
                )
            else:
                content = f"The {tool_name} tool did not create a proposal: {tool_result}"
            stored = await conversations_repo.add_message(
                db,
                conversation_id=conversation_id,
                workspace_id=workspace_id,
                role="assistant",
                content=content,
                citations=[],
                answer=None,
                tool_calls=tool_calls,
                usage={},
                meta={"provider": provider, "model": model_profile.id, "seconds": round(time.monotonic() - started, 2)},
            )
            yield _event(
                "message",
                {
                    "id": str(stored["_id"]),
                    "role": "assistant",
                    "content": content,
                    "citations": [],
                    "answer": None,
                    "toolCalls": tool_calls,
                    "usage": {},
                    "meta": stored["meta"],
                },
            )
            yield _event("done", {"conversationId": conversation_id, "seconds": round(time.monotonic() - started, 2)})
            return
        if tool_name == "data_health":
            content = "Workspace data health:\n" + json.dumps(tool_result, indent=2)
            stored = await conversations_repo.add_message(
                db,
                conversation_id=conversation_id,
                workspace_id=workspace_id,
                role="assistant",
                content=content,
                citations=[],
                answer=None,
                tool_calls=tool_calls,
                usage={},
                meta={"provider": provider, "model": model_profile.id},
            )
            yield _event(
                "message",
                {
                    "id": str(stored["_id"]),
                    "role": "assistant",
                    "content": content,
                    "citations": [],
                    "answer": None,
                    "toolCalls": tool_calls,
                    "usage": {},
                    "meta": stored["meta"],
                },
            )
            yield _event("done", {"conversationId": conversation_id, "seconds": round(time.monotonic() - started, 2)})
            return
        if tool_name == "open_chunk" and tool_result.get("text"):
            content = (
                f"Chunk `{tool_result.get('id')}` · {tool_result.get('section') or 'General'} · "
                f"p.{tool_result.get('page')} · {tool_result.get('status')} / {tool_result.get('indexStatus')}\n\n"
                + str(tool_result.get("text"))
            )
            stored = await conversations_repo.add_message(
                db,
                conversation_id=conversation_id,
                workspace_id=workspace_id,
                role="assistant",
                content=content,
                citations=[],
                answer=None,
                tool_calls=tool_calls,
                usage={},
                meta={"provider": provider, "model": model_profile.id},
            )
            yield _event(
                "message",
                {
                    "id": str(stored["_id"]),
                    "role": "assistant",
                    "content": content,
                    "citations": [],
                    "answer": None,
                    "toolCalls": tool_calls,
                    "usage": {},
                    "meta": stored["meta"],
                },
            )
            yield _event("done", {"conversationId": conversation_id, "seconds": round(time.monotonic() - started, 2)})
            return

    # Retrieve guideline evidence for the message. For pure tool requests we
    # still retrieve so the assistant can explain what the tool result means.
    yield _event("status", {"message": "Searching the loaded guidelines"})
    problem = {
        "title": pipeline.short_title(message, 140),
        "query": message,
        "queries": pipeline._sanitize_queries(
            [
                message,
                f"{message} guideline recommendations",
                (
                    f"{message} first-line preferred regimen dose"
                    if re.search(
                        r"\b(treatment|regimen|dose|management|therapy|induction|empiric)\b",
                        message,
                        re.I,
                    )
                    else ""
                ),
            ],
            message,
            speed.maxQueriesPerProblem,
        ),
        "facets": pipeline._facets_for(
            [
                message,
                f"{message} guideline recommendations",
                (
                    f"{message} first-line preferred regimen dose"
                    if re.search(
                        r"\b(treatment|regimen|dose|management|therapy|induction|empiric)\b",
                        message,
                        re.I,
                    )
                    else ""
                ),
            ],
            None,
            prefix="chat",
        ),
        "max_items": 6,
    }
    try:
        retrieval = await pipeline.retrieve_problem(
            problem, backend, speed.maxChunks, 0.30
        )
    except Exception as exc:
        yield _event("error", {"detail": f"Retrieval failed: {exc}"})
        return
    yield _event("status", {"message": "Drafting the answer"})
    try:
        answer_message = await pipeline.answer_problem(
            problem, retrieval, backend, "No structured case snapshot in assistant mode."
        )
        citations = pipeline.assign_run_citations([answer_message])
        if speed.composeAnswer:
            answer_fields = await pipeline.compose_answer(
                [answer_message], None, backend, case_mode=False
            )
        else:
            answer_fields = pipeline._deterministic_answer(
                [answer_message], None, case_mode=False
            )
    except Exception as exc:
        yield _event("error", {"detail": f"Answer generation failed: {exc}"})
        return
    answer = answer_fields.get("answer") or {}
    verified = bool(answer_message.get("items"))
    content = answer.get("bottomLine") or ""
    if answer.get("patientApplication") and answer["patientApplication"] != "No structured case context was confirmed.":
        content += "\n\n" + answer["patientApplication"]
    if answer.get("rationale"):
        content += "\n\nWhy:\n" + "\n".join(
            f"- {item.get('text')}" for item in answer["rationale"][:4]
        )
    if not verified:
        # General medical answer, explicitly separated from guideline evidence.
        evidence_context = ""
        if retrieval.get("sources"):
            evidence_context = "\n".join(
                f"[{key}] {source.get('section')} p.{source.get('page')}\n{source.get('text')[:1200]}"
                for key, source in retrieval["sources"].items()
            )
        if tool_result and tool_result.get("results"):
            web_lines = "\n".join(
                f"- {item.get('title')}: {item.get('snippet')} ({item.get('url')})"
                for item in tool_result["results"][:5]
                if isinstance(item, dict)
            )
            if web_lines:
                evidence_context += (
                    "\n\nExternal web results (not guideline evidence; do not cite as guideline):\n"
                    + web_lines
                )
        try:
            general = await backend.generate_low_reasoning(
                ASSISTANT_PROMPT.format(
                    memory=_memory_text(
                        conversation,
                        await conversations_repo.recent_messages(db, conversation_id, limit=8),
                    ),
                    evidence=evidence_context or "No guideline passage contained a verified recommendation.",
                    message=message,
                ),
                1000,
            )
        except Exception as exc:
            general = f"The assistant could not complete the general answer: {exc}"
        content = (
            "**General medical information — not guideline-verified.**\n\n"
            + general.strip()
        )
    web_note = ""
    if tool_result and tool_result.get("results"):
        web_note = "\n\nExternal web results are shown in the tool timeline and are not guideline evidence."
    content += web_note
    usage = pipeline.aggregate_usage({}, [answer_message], answer)
    cost = (
        float(usage.get("promptTokens") or 0) / 1_000_000 * model_profile.inputCostPerM
        + float(usage.get("completionTokens") or 0) / 1_000_000 * model_profile.outputCostPerM
    )
    usage["estimatedCost"] = round(cost, 6)
    elapsed = round(time.monotonic() - started, 2)
    stored = await conversations_repo.add_message(
        db,
        conversation_id=conversation_id,
        workspace_id=workspace_id,
        role="assistant",
        content=content,
        citations=citations,
        answer=answer,
        tool_calls=tool_calls,
        usage=usage,
        meta={
            "provider": provider,
            "model": model_profile.id,
            "speedMode": speed.id,
            "reasoningEffort": reasoning,
            "seconds": elapsed,
            "verified": verified,
        },
    )
    await _summarize_if_needed(
        db,
        conversation,
        backend,
        await conversations_repo.recent_messages(db, conversation_id, limit=20),
    )
    await conversations_repo.update_conversation(
        db,
        conversation_id,
        {
            "tokenCount": int(conversation.get("tokenCount") or 0)
            + int(usage.get("totalTokens") or 0),
            "model": model_profile.id,
            "speedMode": speed.id,
            "reasoningEffort": reasoning,
        },
    )
    yield _event(
        "message",
        {
            "id": str(stored["_id"]),
            "role": "assistant",
            "content": content,
            "citations": citations,
            "answer": answer,
            "toolCalls": tool_calls,
            "usage": stored["usage"],
            "meta": stored["meta"],
        },
    )
    yield _event("done", {"conversationId": conversation_id, "seconds": elapsed})
