# SPDX-License-Identifier: Apache-2.0
"""Retired request id sets must forget the oldest ids first, never the newest."""

from __future__ import annotations

import asyncio
from collections.abc import Container

from sglang_omni.comm.engine import CommEngine
from sglang_omni.comm.router import CommRouter
from sglang_omni.pipeline.stage.stream_queue import StreamQueue
from sglang_omni.proto import SubmitMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.streaming_simple_scheduler import StreamingSimpleScheduler
from tests.unit_test.fixtures.pipeline_fakes import (
    FakeScheduler,
    RecordingStageControlPlane,
    make_stage_payload,
)
from tests.unit_test.pipeline.helpers import make_stage

# One past the 10000 limit, so eviction runs exactly once.
RETIRED_COUNT = 10001
NEWEST_COUNT = 100


def assert_newest_kept_oldest_dropped(retired: Container[str]) -> None:
    newest = [f"req-{i}" for i in range(RETIRED_COUNT - NEWEST_COUNT, RETIRED_COUNT)]
    oldest = [f"req-{i}" for i in range(NEWEST_COUNT)]
    assert [rid for rid in newest if rid not in retired] == []
    assert [rid for rid in oldest if rid in retired] == []


def test_stage_refuses_resubmission_of_newest_aborted_ids() -> None:
    async def run() -> None:
        scheduler = FakeScheduler()
        stage = make_stage(
            name="thinker",
            scheduler=scheduler,
            control_plane=RecordingStageControlPlane(),
        )
        stage.running = True
        for i in range(RETIRED_COUNT):
            stage.on_abort(f"req-{i}")

        newest = [
            f"req-{i}" for i in range(RETIRED_COUNT - NEWEST_COUNT, RETIRED_COUNT)
        ]
        for request_id in newest:
            await stage.on_submit(
                SubmitMessage(
                    request_id=request_id,
                    data=make_stage_payload(request_id=request_id),
                )
            )

        assert [rid for rid in newest if rid in stage.active_requests] == []
        assert_newest_kept_oldest_dropped(stage.aborted)

    asyncio.run(run())


def test_stream_queue_closed_ids_evict_oldest_first() -> None:
    stream_queue = StreamQueue()
    for i in range(RETIRED_COUNT):
        request_id = f"req-{i}"
        stream_queue.open(request_id)
        stream_queue.close(request_id)

    assert_newest_kept_oldest_dropped(stream_queue.closed)


def test_comm_engine_aborted_kv_requests_evict_oldest_first() -> None:
    engine = CommEngine(
        CommRouter(
            stage_name="receiver",
            gpu_id=None,
            same_process_targets=set(),
            gpu_stage_names=set(),
        )
    )
    for i in range(RETIRED_COUNT):
        engine.cleanup(f"req-{i}")

    assert_newest_kept_oldest_dropped(engine.aborted_kv_requests)


def test_simple_scheduler_aborted_ids_evict_oldest_first() -> None:
    scheduler = SimpleScheduler(lambda payload: payload)
    for i in range(RETIRED_COUNT):
        scheduler.abort(f"req-{i}")

    assert_newest_kept_oldest_dropped(scheduler.aborted)


def test_streaming_simple_scheduler_aborted_ids_evict_oldest_first() -> None:
    scheduler = StreamingSimpleScheduler(lambda payload: payload)
    for i in range(RETIRED_COUNT):
        scheduler.record_aborted_request_id(f"req-{i}")

    assert_newest_kept_oldest_dropped(scheduler.aborted_request_ids)


def test_streaming_simple_scheduler_completed_ids_evict_oldest_first() -> None:
    scheduler = StreamingSimpleScheduler(lambda payload: payload)
    for i in range(RETIRED_COUNT):
        scheduler.record_completed_non_streaming_request_id(f"req-{i}")

    assert_newest_kept_oldest_dropped(scheduler.completed_non_streaming_request_ids)
