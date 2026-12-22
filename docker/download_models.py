"""Download the embedding and reranking models into MODELS_DIR.

Run while the images are built, so a container never waits for a download (and needs no
access to Hugging Face). GitHub Actions runs it too, to fill the cache of the models.
With ``--docling`` it also downloads the layout and table models of Docling (into the folder
``docling`` of MODELS_DIR): the worker needs them, and the packages of the ``worker`` extra.
"""

import sys

from fastembed.rerank.cross_encoder import TextCrossEncoder

from research_assistant.config import get_settings
from research_assistant.search.embedder import Embedder


def main(arguments: list[str]) -> None:
    unknown = [argument for argument in arguments if argument != "--docling"]
    if unknown:
        raise SystemExit("The only option is --docling.")
    settings = get_settings()
    models_dir = settings.models_dir.expanduser()
    Embedder(settings.embed_model, models_dir)  # downloads when the model is not there yet
    TextCrossEncoder(settings.rerank_model, cache_dir=str(models_dir))
    print(f"The models {settings.embed_model} and {settings.rerank_model} are in {models_dir}")
    if "--docling" in arguments:
        # Imported here: the API image has no Docling.
        from research_assistant.parsing.docling_reader import download_docling_models

        print(f"The models of Docling are in {download_docling_models(models_dir)}")


if __name__ == "__main__":
    main(sys.argv[1:])
