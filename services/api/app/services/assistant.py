"""Assistant mode: conversational memory, retrieval and reviewable tools."""
from __future__ import annotations

import html as html_lib
import json
import re
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag import guidelines as guideline_rag
from app.rag import memory as memory_rag
from app.rag import model_registry, pipeline
from app.repositories import content
from app.repositories import conversation_memory as memory_repo
from app.repositories import conversations as conversations_repo
from app.services import egress
from app.services import guidelines as guidelines_service
from app.services import proposals as proposals_service
from app.services.analysis import AnalysisBackend, AtlasRetriever, resolve_inference_choice
from app.services.inference import InferenceService

log = get_logger(__name__)

ASSISTANT_PROMPT = """You are a clinical guideline assistant in a chat.
Use the conversation context and the supplied guideline evidence. Do not invent guideline citations.
If the loaded guideline evidence does not answer the question, say so clearly. You may then give a short general medical answer, but label it as "General medical information - not guideline-verified".
Do not give patient-specific orders without the required data. Mention urgent red flags when relevant.
Be concise, avoid repeating sentences, and cite guideline statements exactly as [C1], [C2] using the identifiers shown in the evidence.
Conversation context:
{memory}

Guideline evidence:
{evidence}

User message:
{message}
"""

COMPACT_KEEP_MESSAGES = 6
COMPACT_AT_RATIO = 0.45


def _approx_tokens(text: Any) -> int:
    return max(1, len(str(text or "")) // 4)


def _history_seed(message: str, history: list[dict[str, Any]]) -> str:
    """Retrieval query that keeps the thread's subject for follow-up turns.

    Short follow-ups ("choose one", "and the dose?") are meaningless on their
    own, and multiple-choice options carry the actual clinical concepts.
    """
    parts = [message]
    prior = [
        str(item.get("content") or "")
        for item in history
        if item.get("role") == "user"
    ]
    if prior and len(message.split()) < 30:
        parts.insert(0, prior[-1][:600])
    options = re.findall(
        r"(?m)^\s*(?:[1-4a-dA-D][.)]|[-*\u2022])\s+(.{8,})$", message
    )
    if options:
        parts.append("Options: " + " | ".join(o.strip()[:180] for o in options[:4]))
    return "\n".join(part for part in parts if part)


def _context_state(
    conversation: dict[str, Any],
    window: int,
    prompt_tokens: int = 0,
) -> dict[str, Any]:
    used = int(prompt_tokens or conversation.get("contextTokens") or 0)
    percent = round(used / window * 100, 1) if window else 0.0
    return {
        "window": int(window),
        "used": used,
        "percent": percent,
        "summaryTokens": _approx_tokens(conversation.get("summary")) if conversation.get("summary") else 0,
        "compactions": int(conversation.get("compactionCount") or 0),
    }


def build_assistant_general_prompt(
    *, memory: str, evidence: str, message: str
) -> str:
    """Render the assistant general-answer prompt (pure, no LLM call)."""
    return ASSISTANT_PROMPT.format(memory=memory, evidence=evidence, message=message)


def build_compaction_prompt(
    conversation: dict[str, Any], older_messages: list[dict[str, Any]]
) -> str:
    """Render the conversation-compaction summary prompt (pure, no LLM call)."""
    transcript = "\n".join(
        f"{m.get('role')}: {str(m.get('content') or '')[:900]}"
        for m in older_messages
    )
    prompt = (
        "Summarize the durable clinical facts, decisions and user preferences "
        "in this conversation. Do not include PHI, names, record numbers or "
        "contact details. Keep it under 200 words. Do not contradict pinned "
        "facts; they are authoritative. Return only the updated summary.\n\n"
    )
    if conversation.get("summary"):
        prompt += f"Previous summary:\n{conversation['summary']}\n\n"
    prompt += f"Conversation to fold in:\n{transcript[-12000:]}"
    return prompt


async def _compact_if_needed(
    db: AsyncDatabase,
    conversation: dict[str, Any],
    backend: AnalysisBackend,
    window: int,
) -> dict[str, Any]:
    """Summarize old turns and drop them from the working context.

    The pinned case facts stay authoritative and are never removed. The
    summary plus the most recent messages replace the full transcript, which
    is what lets a long consultation keep running inside the model window.
    """
    conversation_id = str(conversation["_id"])
    workspace_id = str(conversation["workspaceId"])
    messages = await conversations_repo.list_messages(
        db, workspace_id=workspace_id, conversation_id=conversation_id
    )
    through = int(conversation.get("summaryThrough") or 0)
    keep = COMPACT_KEEP_MESSAGES
    cutoff = len(messages) - keep
    if cutoff <= through + 1:
        return {"compacted": False}
    transcript_tokens = _approx_tokens(conversation.get("summary")) + sum(
        _approx_tokens(message.get("content")) for message in messages[through:]
    )
    if transcript_tokens <= window * COMPACT_AT_RATIO:
        return {"compacted": False}
    older = messages[through:cutoff]
    prompt = build_compaction_prompt(conversation, older)
    try:
        summary = await backend.generate_low_reasoning(prompt, 350)
    except Exception as exc:
        log.warning("conversation_compaction_failed", error=str(exc))
        return {"compacted": False}
    summary_text = summary.strip()
    fields: dict[str, Any] = {
        "summary": summary_text,
        "summaryThrough": cutoff,
        "compactionCount": int(conversation.get("compactionCount") or 0) + 1,
        "compactedAt": datetime.now(UTC),
    }
    await conversations_repo.update_conversation(
        db,
        workspace_id=workspace_id,
        conversation_id=conversation_id,
        fields=fields,
    )
    conversation.update(fields)
    log.info(
        "conversation_compacted",
        conversation_id=conversation_id,
        summarized=len(messages[through:cutoff]),
        kept=keep,
    )
    return {
        "compacted": True,
        "summaryChars": len(summary_text),
        "summaryThrough": cutoff,
    }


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
        data = await egress.fetch_json(
            url,
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            timeout=15,
        )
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
            text = await egress.fetch_text(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=20,
            )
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
    return {"query": egress.redact_text(query), "results": results[:limit], "provider": "duckduckgo"}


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
        if not get_settings().assistant_web_search_enabled:
            return {
                "error": (
                    "Web search is disabled on this deployment "
                    "(ASSISTANT_WEB_SEARCH_ENABLED=false)"
                ),
                "results": [],
            }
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


def _memory_text(
    conversation: dict[str, Any],
    messages: list[dict[str, Any]],
    pinned: str = "",
) -> str:
    parts = []
    if pinned:
        parts.append(pinned)
    if conversation.get("summary"):
        parts.append(
            "Rolling conversation summary (supplementary; pinned facts above take precedence): "
            + conversation["summary"]
        )
    for message in messages[-8:]:
        role = message.get("role")
        content = str(message.get("content") or "")[:1200]
        if content:
            parts.append(f"{role}: {content}")
    return "\n".join(parts) or "No earlier conversation."


async def stream_chat(
    db: AsyncDatabase,
    *,
    inference: InferenceService,
    workspace_id: str,
    user: dict[str, Any],
    body: dict[str, Any],
) -> AsyncIterator[str]:
    """Wrap the pipeline so setup failures still reach the client as SSE.

    Without this, an error before the first yield (provider/model resolution,
    conversation creation) produced an empty 200 stream with no answer.
    """
    try:
        async for event in _stream_chat(
            db,
            inference=inference,
            workspace_id=workspace_id,
            user=user,
            body=body,
        ):
            yield event
    except Exception as exc:
        log.exception("assistant_stream_failed", workspace_id=workspace_id)
        yield _event("error", {"detail": f"Assistant failed: {exc}"})


async def _stream_chat(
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
        model_profile = await model_registry.get_model(
            settings, model_id, provider=provider
        )
    except ValueError:
        model_profile = (
            model_registry.colab_profile(settings)
            if provider == "colab"
            else (await model_registry.get_models_for(settings, provider))[0]
        )
    window = int(model_profile.contextWindow)
    if provider == "colab":
        health = await inference.colab.health()
        window = int(health.get("contextWindow") or window)
        updates: dict[str, Any] = {"contextWindow": window}
        if health.get("model"):
            updates["name"] = health["model"]
        model_profile = model_profile.model_copy(update=updates)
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
    yield _event("status", {"message": "Understanding the request"})

    user_message = await conversations_repo.add_message(
        db,
        conversation_id=conversation_id,
        workspace_id=workspace_id,
        role="user",
        content=message,
    )
    extracted = memory_rag.extract_facts(
        message, source_message_id=str(user_message.get("_id"))
    )
    memory_doc = await memory_repo.get_memory(
        db, workspace_id=workspace_id, conversation_id=conversation_id
    )
    if extracted:
        memory_doc = await memory_repo.add_extracted_facts(
            db,
            workspace_id=workspace_id,
            conversation_id=conversation_id,
            user_id=user_id,
            facts=extracted,
        )
    pinned = memory_repo.context(memory_doc)
    glossary = await guidelines_service.workspace_entries(db, workspace_id)
    history = [
        item
        for item in await conversations_repo.recent_messages(
            db, workspace_id=workspace_id, conversation_id=conversation_id, limit=12
        )
        if str(item.get("_id")) != str(user_message.get("_id"))
    ]
    retrieval_text = _history_seed(message, history)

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
    raw_queries = pipeline._sanitize_queries(
        [
            retrieval_text,
            f"{retrieval_text} guideline recommendations",
            (
                f"{retrieval_text} first-line preferred regimen dose"
                if re.search(
                    r"\b(treatment|regimen|dose|management|therapy|induction|empiric)\b",
                    retrieval_text,
                    re.I,
                )
                else ""
            ),
        ],
        retrieval_text,
        speed.maxQueriesPerProblem,
    )
    queries = [guideline_rag.expand_query(query, glossary) for query in raw_queries]
    problem = {
        "title": pipeline.short_title(retrieval_text, 140),
        "query": queries[0] if queries else retrieval_text,
        "queries": queries,
        "facets": pipeline._facets_for(queries, None, prefix="chat"),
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
            problem,
            retrieval,
            backend,
            pinned or "No structured case snapshot in assistant mode.",
        )
        # Prompt size of the evidence-grounded answer call is the real context
        # usage. Capture it before compose/compaction call the backend again.
        answer_prompt_tokens = int(
            (getattr(backend, "last_generation_meta", {}) or {}).get("prompt_tokens")
            or 0
        )
        citations = pipeline.assign_run_citations([answer_message])
        if speed.composeAnswer:
            answer_fields = await pipeline.compose_answer(
                [answer_message], None, backend, case_mode=False, patient_context=pinned
            )
        else:
            answer_fields = pipeline._deterministic_answer(
                [answer_message],
                None,
                case_mode=False,
                patient_context=pinned,
            )
    except Exception as exc:
        yield _event("error", {"detail": f"Answer generation failed: {exc}"})
        return
    answer = answer_fields.get("answer") or {}
    verified = bool(answer_message.get("items"))
    general_meta: dict[str, Any] = {}
    content = answer.get("bottomLine") or ""
    if answer.get("patientApplication") and answer["patientApplication"] != "No structured case context was confirmed.":
        content += "\n\n" + answer["patientApplication"]
    if answer.get("rationale"):
        content += "\n\nWhy:\n" + "\n".join(
            f"- {item.get('text')}" for item in answer["rationale"][:4]
        )
    if not verified:
        # General medical answer, explicitly separated from guideline evidence.
        sources = answer_message.get("sources") or []
        evidence_context = "\n".join(
            f"[{source.get('id')}] {source.get('section')} p.{source.get('page')}\n"
            f"{source.get('excerpt') or ''}"
            for source in sources[:6]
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
                build_assistant_general_prompt(
                    memory=_memory_text(
                        conversation,
                        await conversations_repo.recent_messages(
                            db,
                            workspace_id=workspace_id,
                            conversation_id=conversation_id,
                            limit=8,
                        ),
                        pinned,
                    ),
                    evidence=evidence_context
                    or "No guideline passage contained a verified recommendation.",
                    message=message,
                ),
                1000,
            )
        except Exception as exc:
            general = f"The assistant could not complete the general answer: {exc}"
        general_meta = getattr(backend, "last_generation_meta", {}) or {}
        if general_meta.get("prompt_tokens"):
            answer_prompt_tokens = int(general_meta["prompt_tokens"])
        content = (
            "**General medical information — not guideline-verified.**\n\n"
            + general.strip()
        )
        if sources:
            content += "\n\n**Retrieved guideline evidence (not a validated recommendation for this question):**\n"
            content += "\n".join(
                f"- [{source.get('id')}] {source.get('section') or 'General'} · p.{source.get('page') or '—'}"
                for source in sources[:6]
            )
    web_note = ""
    if answer_message.get("rerankFailed"):
        web_note += (
            "\n\n**Ranking notice:** the reranker is unavailable, so passages were "
            "ordered by reciprocal-rank fusion. Verify the cited passages before acting."
        )
    if tool_result and tool_result.get("results"):
        web_note = "\n\nExternal web results are shown in the tool timeline and are not guideline evidence."
    content += web_note
    answer["abbreviations"] = guideline_rag.for_answer(
        glossary, f"{message} {content}"
    )
    usage = pipeline.aggregate_usage({}, [answer_message], answer)
    if not verified and general_meta:
        usage["llmCalls"] += 1
        usage["promptTokens"] += int(general_meta.get("prompt_tokens") or 0)
        usage["completionTokens"] += int(
            general_meta.get("completion_tokens") or 0
        )
        usage["totalTokens"] += int(general_meta.get("total_tokens") or 0)
    cost = (
        float(usage.get("promptTokens") or 0) / 1_000_000 * model_profile.inputCostPerM
        + float(usage.get("completionTokens") or 0) / 1_000_000 * model_profile.outputCostPerM
    )
    usage["estimatedCost"] = round(cost, 6)
    usage["billing"] = "self_hosted" if provider == "colab" else "metered"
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
            "modelName": model_profile.name,
            "speedMode": speed.id,
            "reasoningEffort": reasoning,
            "seconds": elapsed,
            "verified": verified,
        },
    )
    await _compact_if_needed(db, conversation, backend, window)
    active_window = int(window)
    if answer_prompt_tokens <= 0:
        answer_prompt_tokens = int(conversation.get("contextTokens") or 0)
    context_tokens = answer_prompt_tokens
    await conversations_repo.update_conversation(
        db,
        workspace_id=workspace_id,
        conversation_id=conversation_id,
        fields={
            "tokenCount": int(conversation.get("tokenCount") or 0)
            + int(usage.get("totalTokens") or 0),
            "contextTokens": context_tokens,
            "contextWindow": active_window,
            "model": model_profile.id,
            "speedMode": speed.id,
            "reasoningEffort": reasoning,
        },
    )
    context_state = _context_state(
        {**conversation, "contextTokens": context_tokens},
        active_window,
        context_tokens,
    )
    yield _event(
        "context",
        context_state | {"model": model_profile.name},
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
