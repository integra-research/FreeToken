from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from freetoken.core import Batch


@dataclass
class SchedulerTrace:
    log: Callable[[str], None]
    clock: Callable[[], float] = time.perf_counter
    _last_block: tuple[int, str, str | None] | None = field(default=None, init=False)

    def _emit(self, event: str, **fields) -> None:
        self.log("Scheduler trace: " + json.dumps(
            {"event": event, "monotonic_s": self.clock(), **fields},
            separators=(",", ":"),
        ))

    def admission_blocked(self, uid: int, reason: str, *, stage: str | None = None, **fields) -> None:
        block = uid, reason, stage
        if block == self._last_block:
            return
        self._last_block = block
        self._emit("admission_blocked", uid=uid, reason=reason, stage=stage, **fields)

    def clear_admission_block(self, uid: int) -> None:
        if self._last_block is not None and self._last_block[0] == uid:
            self._last_block = None

    def batch_scheduled(
        self,
        batch: Batch,
        *,
        started_at: float,
        prefill_pending: int,
        decode_ready: int,
    ) -> None:
        stats_by_uid = {req.uid: req.stats for req in batch.reqs}
        admissions = []
        for uid, prompt_tokens, cached_tokens in batch.prompt_admissions:
            stats = stats_by_uid[uid]
            queue_ms = None
            if stats.enqueued_at is not None and stats.first_chunk_at is not None:
                queue_ms = (stats.first_chunk_at - stats.enqueued_at) * 1000
            admissions.append({
                "uid": uid,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "queue_ms": queue_ms,
            })
        self._emit(
            "batch_scheduled",
            phase=batch.phase,
            prefill_pending=prefill_pending,
            decode_ready=decode_ready,
            req_uids=list(stats_by_uid),
            new_prompt_tokens=batch.log_new_tokens,
            cached_prompt_tokens=batch.log_cached_tokens,
            scheduler_ms=(self.clock() - started_at) * 1000,
            admissions=admissions,
        )


@dataclass
class SchedulerStatusReporter:
    log: Callable[[str], None]
    clock: Callable[[], float] = time.perf_counter
    decode_log_interval: int = 40
    # --moe-collect-stats: one more line per decode log line (the stats since the previous one), or None to skip
    moe_stats: Callable[[], str | None] | None = None
    _last_prefill_time: float = field(init=False)
    _last_decode_time: float = field(init=False)
    _decode_forward_count: int = field(default=0, init=False)
    _decode_generated_tokens: int = field(default=0, init=False)
    # speculative steps since the last decode log: requests stepped and tokens they committed
    _spec_req_steps: int = field(default=0, init=False)
    _spec_tokens: int = field(default=0, init=False)
    # the same since the last take_spec_counts(), which the decode log leaves alone
    _spec_counts: tuple[int, int] = field(default=(0, 0), init=False)

    def __post_init__(self) -> None:
        now = self.clock()
        self._last_prefill_time = now
        self._last_decode_time = now
        self.decode_log_interval = max(1, self.decode_log_interval)

    def report_batch(
        self,
        batch: Batch,
        *,
        running_reqs: int,
        queue_reqs: int,
        kv_used_pages: int,
        kv_total_pages: int,
        page_size: int,
        mamba_slots: tuple[int, int] | None = None,
        swa_tokens: tuple[int, int] | None = None,
        generated: int | None = None,
    ) -> None:
        """``generated``: tokens a decode step committed; None means one per request."""
        if batch.is_prefill:
            self._report_prefill(
                batch,
                running_reqs=running_reqs,
                queue_reqs=queue_reqs,
                kv_used_pages=kv_used_pages,
                kv_total_pages=kv_total_pages,
                mamba_slots=mamba_slots,
                swa_tokens=swa_tokens,
            )
        else:
            self._report_decode(
                batch,
                running_reqs=running_reqs,
                queue_reqs=queue_reqs,
                kv_used_pages=kv_used_pages,
                kv_total_pages=kv_total_pages,
                page_size=page_size,
                mamba_slots=mamba_slots,
                swa_tokens=swa_tokens,
                generated=generated,
            )

    def take_spec_counts(self) -> tuple[int, int]:
        """Requests stepped and tokens they committed over the speculative decode steps since the last call."""
        counts, self._spec_counts = self._spec_counts, (0, 0)
        return counts

    def _report_prefill(
        self,
        batch: Batch,
        *,
        running_reqs: int,
        queue_reqs: int,
        kv_used_pages: int,
        kv_total_pages: int,
        mamba_slots: tuple[int, int] | None = None,
        swa_tokens: tuple[int, int] | None = None,
    ) -> None:
        now = self.clock()
        gap = now - self._last_prefill_time
        self._last_prefill_time = now
        # Read the schedule-time snapshot: by report time the forward's complete_one() has
        # advanced each req's cached_len to device_len, so reading the reqs here would log
        # decode-state values (#new-token == #reqs, #cached-token == full prompt).
        new_tokens = batch.log_new_tokens
        cached_tokens = batch.log_cached_tokens
        input_throughput = new_tokens / gap if gap > 0 else 0.0
        self.log(
            f"Prefill batch, "
            f"#new-seq: {len(batch.reqs)}, "
            f"#new-token: {new_tokens}, "
            f"#cached-token: {cached_tokens}, "
            f"token usage: {_usage_ratio(kv_used_pages, kv_total_pages):.2f}, "
            f"{_swa_msg(swa_tokens)}"
            f"{_mamba_msg(mamba_slots)}"
            f"#running-req: {running_reqs}, "
            f"#queue-req: {queue_reqs}, "
            f"input throughput (token/s): {input_throughput:.2f}"
        )

    def _report_decode(
        self,
        batch: Batch,
        *,
        running_reqs: int,
        queue_reqs: int,
        kv_used_pages: int,
        kv_total_pages: int,
        page_size: int,
        mamba_slots: tuple[int, int] | None = None,
        swa_tokens: tuple[int, int] | None = None,
        generated: int | None = None,
    ) -> None:
        self._decode_forward_count += 1
        self._decode_generated_tokens += len(batch.reqs) if generated is None else generated
        if generated is not None:
            self._spec_req_steps += len(batch.reqs)
            self._spec_tokens += generated
            steps, tokens = self._spec_counts
            self._spec_counts = (steps + len(batch.reqs), tokens + generated)
        if self._decode_forward_count % self.decode_log_interval != 0:
            return

        now = self.clock()
        gap = now - self._last_decode_time
        self._last_decode_time = now
        gen_throughput = self._decode_generated_tokens / gap if gap > 0 else 0.0
        self._decode_generated_tokens = 0
        accept = f"accept len: {self._spec_tokens / self._spec_req_steps:.2f}, " if self._spec_req_steps else ""
        self._spec_req_steps = self._spec_tokens = 0
        self.log(
            f"Decode batch, "
            f"#running-req: {running_reqs}, "
            f"#token: {kv_used_pages * page_size}, "
            f"token usage: {_usage_ratio(kv_used_pages, kv_total_pages):.2f}, "
            f"{_swa_msg(swa_tokens)}"
            f"{_mamba_msg(mamba_slots)}"
            f"gen throughput (token/s): {gen_throughput:.2f}, "
            f"{accept}"
            f"#queue-req: {queue_reqs}"
        )
        if self.moe_stats is not None and (line := self.moe_stats()):
            self.log(line)


def _usage_ratio(used: int, total: int) -> float:
    return used / total if total > 0 else 0.0


def _mamba_msg(mamba_slots: tuple[int, int] | None) -> str:
    """GDN-state (mamba) pool occupancy for hybrid models; empty for the rest."""
    if mamba_slots is None:
        return ""
    used, total = mamba_slots
    return f"#mamba-slot: {used}/{total}, mamba usage: {_usage_ratio(used, total):.2f}, "


def _swa_msg(swa_tokens: tuple[int, int] | None) -> str:
    """Window (swa) pool occupancy for SWA models; empty for the rest."""
    if swa_tokens is None:
        return ""
    used, total = swa_tokens
    return f"#swa-token: {used}/{total}, swa usage: {_usage_ratio(used, total):.2f}, "
