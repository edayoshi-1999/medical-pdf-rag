"""PostgreSQLへ会話を保存し、画面に再表示する履歴を読み出す。"""

from uuid import UUID

import psycopg

from medical_rag.models import ChatTurn, RetrievedChunk


def save_turn(
    connection: psycopg.Connection,
    conversation_id: UUID,
    turn_id: UUID,
    turn: ChatTurn,
) -> None:
    """質問・回答・本文出典を一括保存する。

    同じ会話IDとターンIDで再試行した場合、最初に確定した質問・回答・出典を正本とする。
    """

    with connection.transaction(), connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO conversations (id, title) VALUES (%s, %s)
            ON CONFLICT (id) DO NOTHING
            """,
            (conversation_id, " ".join(turn.question.split())[:80]),
        )
        # 先に質問を確保する。同時に同じターンを保存しても、成功するのは一方だけ。
        inserted = cursor.execute(
            """
            INSERT INTO messages (conversation_id, turn_id, role, content)
            VALUES (%s, %s, 'user', %s)
            ON CONFLICT (conversation_id, turn_id, role) DO NOTHING
            RETURNING id
            """,
            (conversation_id, turn_id, turn.question),
        ).fetchone()
        if inserted is None:
            return

        answer_row = cursor.execute(
            """
            INSERT INTO messages (conversation_id, turn_id, role, content)
            VALUES (%s, %s, 'assistant', %s)
            RETURNING id
            """,
            (conversation_id, turn_id, turn.answer),
        ).fetchone()
        answer_id = answer_row[0]

        if turn.sources:
            cursor.executemany(
                """
                INSERT INTO message_sources (
                    message_id, position, source_kind, filename, page_number,
                    document_id, chunk_index, excerpt, token_count, distance
                )
                VALUES (%s, %s, 'text', %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (
                        answer_id, position, source.filename, source.page_number,
                        source.document_id, source.chunk_index, source.content,
                        source.token_count, source.distance,
                    )
                    for position, source in enumerate(turn.sources, start=1)
                ],
            )
        cursor.execute(
            "UPDATE conversations SET updated_at = clock_timestamp() WHERE id = %s",
            (conversation_id,),
        )


def list_conversations(connection: psycopg.Connection) -> dict[UUID, str]:
    """一覧用の会話IDと表題を、更新の新しい順に返す。"""

    with connection.cursor() as cursor:
        return dict(cursor.execute(
            "SELECT id, title FROM conversations ORDER BY updated_at DESC, id"
        ).fetchall())


def load_conversation(
    connection: psycopg.Connection, conversation_id: UUID
) -> dict[UUID, ChatTurn]:
    """指定会話のターンを質問順に返す。各回答の本文出典は保存時の順序で返す。"""

    with connection.cursor() as cursor:
        rows = cursor.execute(
            """
            SELECT q.turn_id, q.content, a.content, s.document_id, s.filename,
                   s.page_number, s.chunk_index, s.excerpt, s.token_count, s.distance
            FROM messages AS q
            JOIN messages AS a ON a.conversation_id = q.conversation_id
                AND a.turn_id = q.turn_id AND a.role = 'assistant'
            LEFT JOIN message_sources AS s ON s.message_id = a.id AND s.source_kind = 'text'
            WHERE q.conversation_id = %s AND q.role = 'user'
            ORDER BY q.id, s.position
            """,
            (conversation_id,),
        ).fetchall()

    turns: dict[UUID, ChatTurn] = {}
    for turn_id, question, answer, *source_fields in rows:
        if turn_id not in turns:
            turns[turn_id] = ChatTurn(question, answer, [])
        # LEFT JOINのため、出典ゼロの回答も一行として復元される。
        if source_fields[0] is not None:
            turns[turn_id].sources.append(RetrievedChunk(*source_fields))
    return turns
