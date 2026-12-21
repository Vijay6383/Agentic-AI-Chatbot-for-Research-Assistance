import threading

from research_assistant.config import get_settings
from research_assistant.search.qdrant import make_qdrant_client


def test_many_threads_sharing_one_client_get_no_error(qdrant):
    client = make_qdrant_client(get_settings().qdrant_url)
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def work() -> None:
        barrier.wait()
        try:
            for _ in range(25):
                client.get_collections()
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    client.close()
    assert errors == []
