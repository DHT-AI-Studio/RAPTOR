import asyncio

from app import main


def test_warm_up_retries_until_the_model_loads():
    calls = []

    async def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("CUDA error: out of memory")

    assert asyncio.run(main.warm_model("embedder", flaky, delays=(0, 0, 0))) is True
    assert len(calls) == 3


def test_warm_up_gives_up_after_the_last_delay():
    calls = []

    async def broken():
        calls.append(1)
        raise RuntimeError("CUDA error: out of memory")

    assert asyncio.run(main.warm_model("reranker", broken, delays=(0, 0))) is False
    assert len(calls) == 3
