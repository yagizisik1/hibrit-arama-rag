"""API katmanı hataları (torch/faiss'e bağımlı değil)."""


class OllamaUnavailable(ConnectionError):
    """Ollama çağrısı başarısız. kind: unreachable | model_missing | timeout | http.
    Mesaj kullanıcıya gösterilebilir (teknik ayrıntı yok)."""

    def __init__(self, message: str, kind: str = "unreachable"):
        super().__init__(message)
        self.kind = kind
