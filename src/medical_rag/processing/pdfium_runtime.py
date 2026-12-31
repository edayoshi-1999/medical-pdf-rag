"""同じプロセスの本文抽出とFigure処理でPDFium呼び出しを直列化する。"""

from threading import Lock

PDFIUM_LOCK = Lock()
