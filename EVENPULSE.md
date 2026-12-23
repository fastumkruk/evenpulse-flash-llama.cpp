# evenpulse-flash — форк llama.cpp

Форк [llama.cpp](https://github.com/ggml-org/llama.cpp) с поддержкой архитектуры **EvenPulse-Flash** (MoE-модель, обученная с нуля; см. репозиторий проекта EvenPulse-Flash).

## Что добавлено (~80 строк + один файл)

- **`src/models/evenpulse-flash.cpp`** — граф архитектуры: LLaMA-подобный трансформер, RoPE NEOX, MoE-блок (32 эксперта, top-4, shared expert, learned router bias), тензоры `smear_lambda` / `backout_lambda`.
- **`llama-arch.{h,cpp}`** — регистрация архитектуры `evenpulse-flash` и её тензоров.
- **`llama-vocab.{h,cpp}`** — претокенизатор `evenpulse` (тип `LLAMA_VOCAB_PRE_TYPE_EVENPULSE`); байтовые токены грузятся как `NORMAL`.
- **`models/models.h`, `moshi.cpp`** — подключение модели в фабрику.

Всё остальное — ванильный llama.cpp. GGUF экспортируется скриптом `export_gguf.py` из репозитория проекта.
