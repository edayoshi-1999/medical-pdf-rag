"""PostgreSQLへ会話を保存し、画面に再表示する履歴を読み出す。"""

from uuid import UUID

import psycopg

from medical_rag.models import ChatTurn, FigureSource, RetrievedChunk


def save_turn(
    connection: psycopg.Connection,
    conversation_id: UUID,
    turn_id: UUID,
    turn: ChatTurn,
) -> None:
    """質問・回答・本文出典・Figure候補を一括保存する。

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
        if turn.figures:
            cursor.executemany(
                """
                INSERT INTO message_sources (
                    message_id, position, source_kind, filename, page_number,
                    figure_id, figure_label, figure_caption, distance
                )
                VALUES (%s, %s, 'figure', %s, %s,
                        (SELECT id FROM figures WHERE id = %s FOR KEY SHARE), %s, %s, %s)
                """,
                [
                    (answer_id, position, figure.filename, figure.page_number,
                     figure.figure_id, figure.label, figure.caption, figure.distance)
                    for position, figure in enumerate(turn.figures, start=len(turn.sources) + 1)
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
    connection: psycopg.Connection, conversation_id: UUID, *, include_figures: bool = False,
) -> dict[UUID, ChatTurn]:
    """質問と出典を保存時の順に読み、図が削除されても出典情報を返す。"""

    with connection.transaction(), connection.cursor() as cursor:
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
        if include_figures and turns:
            _restore_figures(connection, conversation_id, turns)
    return turns


def _restore_figures(
    connection: psycopg.Connection, conversation_id: UUID, turns: dict[UUID, ChatTurn],
) -> None:
    """履歴に保存した候補の出典を先に確定し、参照できる画像を一括で取得する。"""

    try:
        with connection.transaction(), connection.cursor() as cursor:
            figure_rows = cursor.execute(
                """
                SELECT a.turn_id, s.figure_id, s.filename, s.page_number, s.figure_label,
                       s.figure_caption, s.distance
                FROM messages AS a
                JOIN message_sources AS s ON s.message_id = a.id AND s.source_kind = 'figure'
                WHERE a.conversation_id = %s AND a.role = 'assistant' AND a.turn_id = ANY(%s)
                ORDER BY a.id, s.position
                """,
                (conversation_id, list(turns)),
            ).fetchall()
    except psycopg.errors.UndefinedColumn:
        # 002のみを適用した環境では、従来の本文出典だけで会話を復元する。
        return
    # 同じ図が複数ターンに登場しても画像バイト列は1回だけ取得する。
    ids = {row[1] for row in figure_rows if row[1] is not None}
    images = _load_images(connection, list(ids)) if ids else {}
    for turn_id, figure_id, *fields in figure_rows:
        turns[turn_id].figures.append(FigureSource(figure_id, *fields, images.get(figure_id)))


def _load_images(connection: psycopg.Connection, ids: list[int]) -> dict[int, bytes]:
    """画像取得の失敗だけを巻き戻し、本文と保存済みキャプションの表示を続ける。"""

    try:
        # 外側の履歴読込トランザクションにセーブポイントを作る。
        with connection.transaction():
            rows = connection.execute(
                "SELECT id, image_bytes FROM figures WHERE id = ANY(%s)", (ids,),
            ).fetchall()
            return dict(rows)
    except psycopg.Error:
        # 画像の欠落時は出典表示に切り替える。接続自体の障害は履歴UIで扱う。
        if connection.closed:
            raise
        return {}
