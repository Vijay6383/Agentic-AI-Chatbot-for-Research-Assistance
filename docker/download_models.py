"""Download the embedding and reranking models into MODELS_DIR.

Run while the API image is built, so a container never waits for a download (and needs no
access to Hugging Face). GitHub Actions runs it too, to fill the cache of the models.
"""

from fastembed.rerank.cross_encoder import TextCrossEncoder

from research_assistant.config import get_settings
from research_assistant.search.embedder import Embedder


def main() -> None:
    settings = get_settings()
    models_dir = settings.models_dir.expanduser()
    Embedder(settings.embed_model, models_dir)  # downloads when the model is not there yet
    TextCrossEncoder(settings.rerank_model, cache_dir=str(models_dir))
    print(f"The models {settings.embed_model} and {settings.rerank_model} are in {models_dir}")


if __name__ == "__main__":
    main()
