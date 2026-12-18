
import json

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.db.database import get_db
from app.db.models import MessageRole, User
from app.models.schemas import (
    ChatMessageResponse,
    ChatRequest,
    ChatResponse,
    ConversationListResponse,
    ConversationResponse,
    SourceChunk,
)
from app.services import conversation_service, document_service, rag_service

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Improvement #7 — Document Ownership Validation
    if request.document_id:
        await document_service.validate_document_access(
            db, request.document_id, user_id=current_user.id
        )
    if request.document_ids:
        for doc_id in request.document_ids:
            await document_service.validate_document_access(
                db, doc_id, user_id=current_user.id
            )

    convo = await conversation_service.get_or_create_conversation(
        db, request.conversation_id, request.document_id, request.message, user_id=current_user.id
    )
    history = await conversation_service.get_history(db, convo.id)

    await conversation_service.add_message(db, convo.id, MessageRole.USER, request.message)

    # Improvement #3 & #4: answer_question now returns confidence metadata too
    answer, hits, confidence_meta = await rag_service.answer_question(
        request.message,
        history=history,
        document_id=request.document_id,
        document_ids=request.document_ids,
    )

    sources = [
        {
            "document_id": h["metadata"]["document_id"],
            "document_name": h["metadata"]["document_name"],
            "chunk_index": h["metadata"]["chunk_index"],
            "text": h["text"],
            "score": h["score"] or 0.0,
        }
        for h in hits
    ]

    assistant_msg = await conversation_service.add_message(
        db, convo.id, MessageRole.ASSISTANT, answer, sources=sources
    )

    return ChatResponse(
        conversation_id=convo.id,
        message=ChatMessageResponse(
            id=assistant_msg.id,
            role="assistant",
            content=answer,
            sources=[SourceChunk(**s) for s in sources],
            created_at=assistant_msg.created_at,
            confidence=confidence_meta["confidence"],
            match_quality=confidence_meta["match_quality"],
            top_similarity=confidence_meta["top_similarity"],
        ),
    )


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Emits newline-delimited JSON events with robust mid-stream error handling:
      {"type": "sources", "sources": [...]}
      {"type": "token", "content": "..."}
      {"type": "confidence", "confidence": 0.87, "match_quality": "High", "top_similarity": 0.91}
      {"type": "done", "conversation_id": "...", "message_id": "..."}
      OR on error:
      {"type": "error", "message": "..."}
    """
    # Document Ownership Validation
    if request.document_id:
        await document_service.validate_document_access(db, request.document_id, user_id=current_user.id)
    if request.document_ids:
        for doc_id in request.document_ids:
            await document_service.validate_document_access(db, doc_id, user_id=current_user.id)

    convo = await conversation_service.get_or_create_conversation(
        db, request.conversation_id, request.document_id, request.message, user_id=current_user.id
    )
    history = await conversation_service.get_history(db, convo.id)
    await conversation_service.add_message(db, convo.id, MessageRole.USER, request.message)

    # Retrieve once for sources & confidence
    hits = await rag_service.retrieve(
        request.message, document_id=request.document_id, document_ids=request.document_ids
    )
    sources = [
        SourceChunk(
            document_id=h["metadata"]["document_id"],
            document_name=h["metadata"]["document_name"],
            chunk_index=h["metadata"].get("chunk_index", h["metadata"].get("chunk_id", 0)),
            text=h["text"],
            score=h["score"] or 0.0,
            case_name=h["metadata"].get("case_name"),
            court=h["metadata"].get("court"),
            year=h["metadata"].get("year"),
            paragraph=h["metadata"].get("paragraph"),
            page=h["metadata"].get("page"),
        )
        for h in hits
    ]
    confidence_meta = rag_service.compute_confidence(hits)

    async def event_generator():
        try:
            # 1. Sources immediately
            yield json.dumps({"type": "sources", "sources": [s.dict() for s in sources]}) + "\n"

            # 2. Token stream
            full_text = ""
            async for token in rag_service.stream_answer(
                request.message,
                history=history,
                document_id=request.document_id,
                document_ids=request.document_ids,
            ):
                full_text += token
                yield json.dumps({"type": "token", "content": token}) + "\n"

            # 3. Confidence metadata
            yield json.dumps({"type": "confidence", **confidence_meta}) + "\n"

            # 4. Persist & Done
            msg = await conversation_service.add_message(
                db, convo.id, MessageRole.ASSISTANT, full_text, sources=[s.dict() for s in sources]
            )
            yield json.dumps({"type": "done", "conversation_id": convo.id, "message_id": msg.id}) + "\n"

        except Exception as e:
            # Catch any downstream error (Ollama down, timeout, database error) mid-stream
            # and yield it as a clean NDJSON line instead of crashing Uvicorn with a 500.
            error_msg = f"Streaming generation error: {str(e)}"
            yield json.dumps({"type": "error", "message": error_msg}) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")

@router.get("/conversations", response_model=ConversationListResponse)
async def list_conversations(
    db: AsyncSession = Depends(get_db), current_user: User = Depends(get_current_user)
):
    convos = await conversation_service.list_conversations(db, user_id=current_user.id)
    return ConversationListResponse(
        conversations=[_to_conversation_response(c) for c in convos]
    )


@router.get("/conversations/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(
    conversation_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    convo = await conversation_service.get_conversation(db, conversation_id, user_id=current_user.id)
    return _to_conversation_response(convo)


def _to_conversation_response(convo) -> ConversationResponse:
    message_responses = []
    for m in convo.messages:
        sources_list = []
        if m.sources_json:
            try:
                raw_sources = json.loads(m.sources_json)
                if isinstance(raw_sources, list):
                    for s in raw_sources:
                        if isinstance(s, dict):
                            sources_list.append(
                                SourceChunk(
                                    document_id=str(s.get("document_id") or ""),
                                    document_name=str(s.get("document_name") or "Document"),
                                    chunk_index=int(s.get("chunk_index") or 0),
                                    text=str(s.get("text") or ""),
                                    score=float(s.get("score") or 0.0),
                                )
                            )
            except Exception:
                sources_list = []

        conf_meta = {}
        if sources_list and (m.role == MessageRole.ASSISTANT or getattr(m.role, "value", str(m.role)) == "assistant"):
            conf_meta = rag_service.compute_confidence([{"score": s.score} for s in sources_list])

        message_responses.append(
            ChatMessageResponse(
                id=m.id,
                role=m.role.value if hasattr(m.role, "value") else str(m.role),
                content=m.content or "",
                sources=sources_list,
                created_at=m.created_at,
                confidence=conf_meta.get("confidence"),
                match_quality=conf_meta.get("match_quality"),
                top_similarity=conf_meta.get("top_similarity"),
            )
        )

    return ConversationResponse(
        id=convo.id,
        title=convo.title or "New conversation",
        document_id=convo.document_id,
        created_at=convo.created_at,
        updated_at=convo.updated_at,
        messages=message_responses,
    )

