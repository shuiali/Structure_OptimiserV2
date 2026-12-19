"""Interruptible async job registry, unified Rust + global LP-screened MILP discovery & lossless SSE replay bus."""
from __future__ import annotations

import asyncio
import atexit
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import json
import multiprocessing
import time
from typing import Any, AsyncIterator, Deque, Dict, List, Optional, Tuple
import uuid

from backend import milp, tent_discovery
from backend.rules import SolverRules

# Per-worker read-only immutable snapshot and persistent BPR cache (populated via _init_worker).
_WORKER_SNAPSHOT: Optional[dict] = None
_WORKER_BPR_CACHE: Dict[Any, Any] = {}


def _init_worker(full_snapshot: dict) -> None:
    """Initialize spawned worker with the full immutable snapshot and clean BPR cache."""
    global _WORKER_SNAPSHOT, _WORKER_BPR_CACHE
    _WORKER_SNAPSHOT = full_snapshot
    _WORKER_BPR_CACHE = {}


def _task_to_dict(t: tent_discovery.TentMilpTask) -> Dict[str, Any]:
    return {
        "wave": int(t.wave),
        "window": list(t.window),
        "hold_days": int(t.hold_days),
        "core_sd": float(t.core_sd),
        "bpr_cap": float(t.bpr_cap),
        "per_side": int(t.per_side),
        "qty_ub": int(t.qty_ub),
        "relaxation_level": int(t.relaxation_level),
        "drop_volga": bool(t.drop_volga),
        "drop_anti": bool(t.drop_anti),
        "relaxations": list(t.relaxations),
    }


def _dict_to_task(d: Dict[str, Any]) -> tent_discovery.TentMilpTask:
    return tent_discovery.TentMilpTask(
        wave=int(d["wave"]),
        window=tuple(d["window"]),
        hold_days=int(d["hold_days"]),
        core_sd=float(d["core_sd"]),
        bpr_cap=float(d["bpr_cap"]),
        per_side=int(d.get("per_side", 8)),
        qty_ub=int(d.get("qty_ub", 2)),
        relaxation_level=int(d.get("relaxation_level", 0)),
        drop_volga=bool(d.get("drop_volga", False)),
        drop_anti=bool(d.get("drop_anti", False)),
        relaxations=tuple(d.get("relaxations", ())),
    )


def worker_screen_tent_batch(
    batch_task_dicts: List[Dict[str, Any]],
    rules_dict: Dict[str, Any],
    flag: Any,
) -> List[Dict[str, Any]]:
    """Run Phase-A LP relaxation screening for a window-grouped batch, reusing _WORKER_BPR_CACHE."""
    if _WORKER_SNAPSHOT is None:
        raise RuntimeError("Worker snapshot not initialized")
    active_rules = SolverRules(**rules_dict)
    snap = _WORKER_SNAPSHOT
    out: List[Dict[str, Any]] = []

    for td in batch_task_dicts:
        if flag.value != 0:
            out.append({
                "task": td,
                "lp_status": "interrupted",
                "feasible": False,
                "bound": float("-inf"),
                "certificate": "Interrupted during LP screen",
            })
            continue
        task = _dict_to_task(td)
        lp_status, feas, bound, cert = tent_discovery.screen_tent_window_lp(
            snapshot=snap,
            task=task,
            rules=active_rules,
            bpr_cache=_WORKER_BPR_CACHE,
            interrupt_check=lambda: flag.value != 0,
        )
        out.append({
            "task": td,
            "lp_status": lp_status,
            "feasible": bool(feas),
            "bound": float(bound),
            "certificate": cert,
        })
    return out


def worker_solve_tent_milp(
    task_dict: Dict[str, Any],
    rules_dict: Dict[str, Any],
    max_bpr: Optional[float],
    flag: Any,
    struct_queue: Any = None,
    node_budget: Optional[int] = None,
    enumerate_count: int = 2,
) -> Dict[str, Any]:
    """Top-level spawn-safe worker for one wide-tent vol-resilient ratio-capable MILP task."""
    if _WORKER_SNAPSHOT is None:
        raise RuntimeError("Worker snapshot not initialized")
    if flag.value != 0:
        return {
            "window": list(task_dict["window"]),
            "hold_days": int(task_dict["hold_days"]),
            "wave": int(task_dict["wave"]),
            "status": "interrupted",
            "exhausted": False,
            "interrupted": True,
            "count": 0,
            "nodes": 0,
            "lazy_bpr_cuts": 0,
            "verifier_rejected": 0,
            "structures": [],
        }

    active_rules = SolverRules(**rules_dict)
    task = _dict_to_task(task_dict)

    def _on_struct(s: Dict[str, Any]) -> None:
        if struct_queue is not None and flag.value == 0:
            struct_queue.put(s)

    return tent_discovery.solve_tent_milp_task(
        snapshot=_WORKER_SNAPSHOT,
        task=task,
        rules=active_rules,
        bpr_cache=_WORKER_BPR_CACHE,
        node_budget=node_budget,
        has_budget_cap=max_bpr is not None,
        on_structure=_on_struct if struct_queue is not None else None,
        interrupt_check=lambda: flag.value != 0,
        enumerate_count=enumerate_count,
    )


@dataclass
class _WindowTask:
    wave: int
    window: Tuple[str, ...]
    hold_days: int
    relaxation_level: int
    lp_bound: float = 0.0
    lp_prescreened: bool = False
    relaxations: List[Dict[str, Any]] = field(default_factory=list)
    tent_task: Optional[Dict[str, Any]] = None


@dataclass
class DiscoveryJob:
    job_id: str
    snapshot: dict
    rules: SolverRules
    max_bpr: Optional[float]
    flag: Any
    struct_queue: Any = None
    state: str = "running"  # running | paused | stopped | done
    created_at: float = field(default_factory=time.monotonic)
    run_generation: int = 1

    # Event bus state
    next_event_id: int = 1
    replay_buffer: Deque[Tuple[int, str, str]] = field(default_factory=lambda: deque(maxlen=5000))
    subscribers: List[asyncio.Queue] = field(default_factory=list)
    done_emitted: bool = False

    # Execution state
    task: Optional[asyncio.Task] = None
    executor: Optional[ProcessPoolExecutor] = None
    resume_event: asyncio.Event = field(default_factory=asyncio.Event)
    pending: Deque[_WindowTask] = field(default_factory=deque)
    node_limit_tasks: List[_WindowTask] = field(default_factory=list)
    enumerate_count: int = 2

    # Results & telemetry
    by_id: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    final_structures: List[Dict[str, Any]] = field(default_factory=list)
    result_hash: Optional[str] = None
    certificates: List[Dict[str, Any]] = field(default_factory=list)
    relaxations_applied: List[Dict[str, Any]] = field(default_factory=list)
    solves: int = 0
    nodes: int = 0
    windows_done: int = 0
    windows_total: int = 0
    windows_infeasible_lp: int = 0
    node_limit_windows: int = 0
    failed_windows: int = 0
    interrupted_windows: int = 0
    current_wave: int = 1
    last_progress_emit: float = 0.0
    last_structure_emit: float = 0.0


def _format_sse(event_id: int, event_name: str, data_json: str) -> str:
    return f"id: {event_id}\nevent: {event_name}\ndata: {data_json}\n\n"


def _diversify_structures(items: List[Dict[str, Any]], cap: int = 40) -> List[Dict[str, Any]]:
    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in items:
        by_family[str(s.get("source_tag", "seed"))].append(s)
    for fam_list in by_family.values():
        fam_list.sort(key=lambda x: (-float(x["metrics"]["j"]), str(x["id"])))
    out: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    fam_keys = sorted(by_family.keys(), key=lambda fk: -float(by_family[fk][0]["metrics"]["j"]))
    round_idx = 0
    while len(out) < cap:
        added_any = False
        for fk in fam_keys:
            if round_idx < len(by_family[fk]):
                cand = by_family[fk][round_idx]
                cid = str(cand["id"])
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    out.append(cand)
                    added_any = True
                    if len(out) >= cap:
                        break
        if not added_any:
            break
        round_idx += 1
    out.sort(key=lambda x: (-float(x["metrics"]["j"]), str(x["id"])))
    return out


class DiscoveryJobManager:
    """Manages unified Rust Stage-0 + global LP-screened progressive-deepening MILP jobs & lossless SSE."""

    def __init__(self) -> None:
        self._mp_ctx = multiprocessing.get_context("spawn")
        self._manager = self._mp_ctx.Manager()
        self._jobs: Dict[str, DiscoveryJob] = {}
        atexit.register(self.shutdown)

    def _ensure_executor(self, job: DiscoveryJob, workers: int) -> ProcessPoolExecutor:
        if job.executor is None:
            job.executor = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=self._mp_ctx,
                initializer=_init_worker,
                initargs=(job.snapshot,),
            )
        return job.executor

    def shutdown(self) -> None:
        for job in self._jobs.values():
            try:
                job.flag.value = 2
            except Exception:
                pass
            if job.executor is not None:
                try:
                    job.executor.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
                job.executor = None
        try:
            self._manager.shutdown()
        except Exception:
            pass

    def get_job(self, job_id: str) -> Optional[DiscoveryJob]:
        return self._jobs.get(job_id)

    def _emit(self, job: DiscoveryJob, event_name: str, payload: Dict[str, Any]) -> None:
        if event_name == "done":
            if job.done_emitted:
                return
            job.done_emitted = True
        eid = job.next_event_id
        job.next_event_id += 1
        data_json = json.dumps(payload, separators=(",", ":"))
        job.replay_buffer.append((eid, event_name, data_json))
        for q in list(job.subscribers):
            q.put_nowait((eid, event_name, data_json))

    async def _emit_structure_throttled(self, job: DiscoveryJob, s: Dict[str, Any]) -> None:
        if job.flag.value != 0 or job.state != "running":
            return
        now = time.monotonic()
        elapsed_since = now - job.last_structure_emit
        if elapsed_since < 0.05 and job.last_structure_emit > 0.0:
            rem = min(0.05 - elapsed_since, 0.05)
            deadline = now + rem
            while time.monotonic() < deadline:
                if job.flag.value != 0 or job.state != "running":
                    return
                await asyncio.sleep(min(0.015, max(0.0, deadline - time.monotonic())))
        if job.flag.value != 0 or job.state != "running":
            return
        job.last_structure_emit = time.monotonic()
        self._emit(job, "structure", s)

    def _emit_progress(
        self,
        job: DiscoveryJob,
        current: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        if not force and (now - job.last_progress_emit) < 0.25:
            return
        job.last_progress_emit = now
        elapsed = max(0.0, now - job.created_at)
        eta: Optional[float] = None
        if job.windows_done > 0 and job.windows_total > job.windows_done:
            rate = elapsed / job.windows_done
            eta = round(rate * (job.windows_total - job.windows_done), 2)
        self._emit(
            job,
            "progress",
            {
                "wave": job.current_wave,
                "windows_done": job.windows_done,
                "windows_total": job.windows_total,
                "current": current or {"window": [], "hold_days": 0},
                "solves": job.solves,
                "nodes": job.nodes,
                "structures_found": len(job.by_id),
                "node_limit_windows": job.node_limit_windows,
                "elapsed_s": round(elapsed, 3),
                "eta_s": eta,
                "state": "paused" if job.state == "paused" else "running",
            },
        )

    def _build_done_payload(self, job: DiscoveryJob, override_reason: Optional[str] = None) -> Dict[str, Any]:
        is_exhaustive = (
            override_reason is None
            and job.node_limit_windows == 0
            and job.failed_windows == 0
            and job.interrupted_windows == 0
            and len(job.pending) == 0
            and len(job.node_limit_tasks) == 0
            and job.state != "stopped"
        )
        if override_reason is not None:
            reason = override_reason
        elif job.final_structures:
            reason = "completed"
        elif job.failed_windows > 0:
            reason = "error"
        elif job.node_limit_windows > 0:
            reason = "node_limit"
        else:
            reason = "no_viable_structures"

        return {
            "reason": reason,
            "exhaustive": bool(is_exhaustive),
            "node_limit_windows": job.node_limit_windows,
            "failed_windows": job.failed_windows,
            "structures": len(job.final_structures),
            "result_hash": job.result_hash or milp.compute_result_hash([]),
            "relaxations": job.relaxations_applied,
            "certificates": job.certificates if not job.final_structures else [],
        }

    def create_job(
        self,
        snapshot: dict,
        rules: SolverRules,
        max_bpr: Optional[float] = None,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        flag = self._manager.Value("i", 0)
        struct_queue = self._manager.Queue()
        job = DiscoveryJob(
            job_id=job_id,
            snapshot=snapshot,
            rules=rules,
            max_bpr=max_bpr,
            flag=flag,
            struct_queue=struct_queue,
            state="running",
        )
        job.resume_event.set()
        self._jobs[job_id] = job
        job.task = asyncio.create_task(self._run_job(job))
        return job_id

    async def pause(self, job_id: str) -> Dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.state in ("stopped", "done"):
            return {"state": job.state}
        job.flag.value = 1
        job.state = "paused"
        job.resume_event.clear()
        self._emit_progress(job, force=True)
        return {"state": "paused"}

    async def resume(self, job_id: str) -> Dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.state in ("stopped", "done"):
            return {"state": job.state}
        job.flag.value = 0
        job.state = "running"
        job.resume_event.set()
        self._emit_progress(job, force=True)
        return {"state": "running"}

    async def stop(self, job_id: str) -> Dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        job.flag.value = 2
        job.state = "stopped"
        job.pending.clear()
        job.resume_event.set()
        self._finalize_structures_fast(job)
        self._emit(job, "done", self._build_done_payload(job, override_reason="user_stop"))
        if job.executor is not None:
            job.executor.shutdown(wait=False, cancel_futures=True)
            job.executor = None
        return {"state": "stopped"}

    async def dig_deeper(self, job_id: str) -> Dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        requeued = list(job.node_limit_tasks)
        job.node_limit_tasks.clear()
        new_node_limit = int(job.rules.node_limit) * 5
        job.rules = job.rules.model_copy(update={"node_limit": new_node_limit})
        job.enumerate_count = 5
        job.run_generation += 1
        # Strip stale done events from replay buffer so newly attached EventSource does not close immediately.
        job.replay_buffer = deque(
            (entry for entry in job.replay_buffer if entry[1] != "done"),
            maxlen=5000,
        )
        job.flag.value = 0
        job.state = "running"
        job.done_emitted = False
        job.node_limit_windows = 0
        job.interrupted_windows = 0
        job.resume_event.set()

        for t in requeued:
            if t.tent_task is not None:
                widened = dict(t.tent_task)
                widened["per_side"] = 14
                t = _WindowTask(
                    wave=t.wave,
                    window=t.window,
                    hold_days=t.hold_days,
                    relaxation_level=t.relaxation_level,
                    lp_bound=t.lp_bound,
                    lp_prescreened=t.lp_prescreened,
                    relaxations=list(t.relaxations),
                    tent_task=widened,
                )
            job.pending.append(t)

        if requeued:
            job.windows_total = max(job.windows_total, job.windows_done + len(requeued))
            self._emit_progress(job, force=True)
            if job.task is None or job.task.done():
                job.task = asyncio.create_task(self._run_remaining_queue(job))
        else:
            job.state = "done"
            self._emit(job, "done", self._build_done_payload(job))

        return {
            "state": "running" if requeued else "done",
            "requeued_windows": len(requeued),
            "new_node_limit": new_node_limit,
            "generation": job.run_generation,
        }

    def get_results(
        self,
        job_id: str,
        cursor: Optional[str] = None,
        limit: int = 50,
    ) -> Dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        items_all = job.final_structures
        if not items_all and job.by_id:
            items_all = sorted(
                job.by_id.values(),
                key=lambda s: (-float(s["metrics"]["j"]), str(s["id"])),
            )
        offset = max(0, int(cursor)) if cursor else 0
        lim = max(1, min(500, int(limit)))
        page = items_all[offset : offset + lim]
        next_cur = str(offset + lim) if (offset + lim) < len(items_all) else None
        return {
            "items": page,
            "next_cursor": next_cur,
            "total": len(items_all),
            "result_hash": job.result_hash,
        }

    async def stream_events(
        self,
        job_id: str,
        last_event_id: Optional[int] = None,
    ) -> AsyncIterator[str]:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)

        q: asyncio.Queue = asyncio.Queue()
        job.subscribers.append(q)
        last_sent = int(last_event_id) if last_event_id is not None else 0

        try:
            snapshot_buf = list(job.replay_buffer)
            if last_sent > 0 and snapshot_buf and snapshot_buf[0][0] > last_sent + 1:
                resync_json = json.dumps(
                    {
                        "requested_after": last_sent,
                        "earliest_available": snapshot_buf[0][0],
                    },
                    separators=(",", ":"),
                )
                yield f"event: resync_required\ndata: {resync_json}\n\n"

            for eid, evt_name, data_json in snapshot_buf:
                if eid > last_sent:
                    last_sent = eid
                    yield _format_sse(eid, evt_name, data_json)
                    if evt_name == "done":
                        return

            while True:
                try:
                    eid, evt_name, data_json = await asyncio.wait_for(q.get(), timeout=10.0)
                    if eid <= last_sent:
                        continue
                    last_sent = eid
                    yield _format_sse(eid, evt_name, data_json)
                    if evt_name == "done":
                        return
                except asyncio.TimeoutError:
                    if job.done_emitted:
                        return
                    yield ": heartbeat\n\n"
        finally:
            if q in job.subscribers:
                job.subscribers.remove(q)

    def _finalize_structures_fast(self, job: DiscoveryJob) -> None:
        if not job.by_id:
            job.final_structures = []
            job.result_hash = milp.compute_result_hash([])
            return
        final_list = sorted(
            job.by_id.values(),
            key=lambda s: (-float(s["metrics"]["j"]), str(s["id"])),
        )
        job.final_structures = final_list
        job.result_hash = milp.compute_result_hash(final_list)

    def _finalize_structures(self, job: DiscoveryJob) -> None:
        if not job.by_id:
            job.final_structures = []
            job.result_hash = milp.compute_result_hash([])
            return
        final_list = [
            tent_discovery.evaluate_structure_across_holds_tent(s, job.snapshot, job.rules)
            for s in job.by_id.values()
        ]
        final_list.sort(key=lambda s: (-float(s["metrics"]["j"]), str(s["id"])))
        job.final_structures = final_list
        job.result_hash = milp.compute_result_hash(final_list)

    async def _screen_tent_tasks_phase_a(
        self,
        job: DiscoveryJob,
        candidates: List[tent_discovery.TentMilpTask],
        active_rules: SolverRules,
    ) -> Tuple[List[_WindowTask], int, int]:
        """Run global Phase-A LP screening in parallel across workers, returning feasible tasks sorted by bound."""
        if not candidates:
            return [], 0, 0

        loop = asyncio.get_running_loop()
        executor = self._ensure_executor(job, active_rules.workers)
        rules_dict = active_rules.model_dump()

        # Group by window so each worker builds/reuses BPR matrices once per window
        by_window: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
        for t in candidates:
            by_window[t.window].append(_task_to_dict(t))

        pending_batches: Deque[List[Dict[str, Any]]] = deque(by_window.values())
        in_flight: Dict[asyncio.Future, List[Dict[str, Any]]] = {}
        feasible: List[_WindowTask] = []
        infeasible_count = 0
        error_count = 0

        while pending_batches or in_flight:
            if job.flag.value == 2:
                break
            while pending_batches and len(in_flight) < active_rules.workers and job.flag.value == 0:
                batch = pending_batches.popleft()
                fut = loop.run_in_executor(
                    executor,
                    worker_screen_tent_batch,
                    batch,
                    rules_dict,
                    job.flag,
                )
                in_flight[fut] = batch

            if not in_flight:
                break

            done_futs, _ = await asyncio.wait(
                in_flight.keys(),
                timeout=0.05,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for fut in done_futs:
                batch = in_flight.pop(fut)
                if job.flag.value == 2:
                    continue
                try:
                    results = fut.result()
                except Exception as exc:
                    error_count += len(batch)
                    job.failed_windows += len(batch)
                    self._emit(
                        job,
                        "error",
                        {"code": "lp_worker_error", "message": str(exc), "recoverable": True},
                    )
                    continue

                for r in results:
                    st = r["lp_status"]
                    td = r["task"]
                    if st == "interrupted":
                        job.interrupted_windows += 1
                    elif st == "solver_error":
                        error_count += 1
                        job.failed_windows += 1
                        self._emit(
                            job,
                            "error",
                            {
                                "code": "lp_solver_error",
                                "message": str(r.get("certificate") or "LP solver error"),
                                "recoverable": True,
                            },
                        )
                    elif r["feasible"]:
                        feasible.append(
                            _WindowTask(
                                wave=int(td["wave"]),
                                window=tuple(td["window"]),
                                hold_days=int(td["hold_days"]),
                                relaxation_level=int(td.get("relaxation_level", 0)),
                                lp_bound=float(r["bound"]),
                                lp_prescreened=True,
                                relaxations=list(td.get("relaxations", [])),
                                tent_task=td,
                            )
                        )
                    else:
                        infeasible_count += 1
                        job.windows_infeasible_lp += 1
                        job.certificates.append({
                            "window": list(td["window"]),
                            "hold_days": int(td["hold_days"]),
                            "wave": int(td["wave"]),
                            "status": "infeasible_lp",
                            "certificate": r.get("certificate"),
                        })

        feasible.sort(key=lambda t: (-float(t.lp_bound), t.wave, t.window, t.hold_days))
        return feasible, infeasible_count, error_count

    async def _drain_struct_queue(self, job: DiscoveryJob) -> None:
        if job.struct_queue is None:
            return
        while True:
            try:
                s = job.struct_queue.get_nowait()
            except Exception:
                break
            if job.flag.value != 0 or job.state != "running":
                continue
            sid = s["id"]
            prev = job.by_id.get(sid)
            if prev is None or float(s["metrics"]["j"]) > float(prev["metrics"]["j"]):
                job.by_id[sid] = s
                await self._emit_structure_throttled(job, s)

    async def _drain_queue(
        self,
        job: DiscoveryJob,
        active_rules: SolverRules,
        *,
        node_budget: int,
        enumerate_count: int = 2,
        emit_wave_start: bool = False,
    ) -> None:
        loop = asyncio.get_running_loop()
        executor = self._ensure_executor(job, active_rules.workers)
        rules_dict = active_rules.model_dump()
        in_flight: Dict[asyncio.Future, _WindowTask] = {}
        emitted_waves: set[int] = set()

        try:
            while job.pending or in_flight:
                if job.flag.value == 2:
                    break

                if job.state == "paused":
                    if in_flight:
                        done_futs, _ = await asyncio.wait(
                            in_flight.keys(),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for fut in done_futs:
                            task_obj = in_flight.pop(fut)
                            try:
                                res = fut.result()
                            except Exception:
                                res = {"interrupted": True, "structures": []}
                            if res.get("interrupted", False) or job.flag.value != 0:
                                job.pending.appendleft(task_obj)
                    else:
                        await job.resume_event.wait()
                    continue

                while job.pending and len(in_flight) < active_rules.workers and job.flag.value == 0:
                    task_obj = job.pending.popleft()
                    if emit_wave_start and task_obj.wave not in emitted_waves:
                        emitted_waves.add(task_obj.wave)
                        job.current_wave = task_obj.wave
                        w_count = sum(1 for t in job.pending if t.wave == task_obj.wave) + 1
                        self._emit(
                            job,
                            "wave_start",
                            {
                                "wave": task_obj.wave,
                                "label": f"Wave {task_obj.wave}",
                                "windows": w_count,
                            },
                        )
                        self._emit_progress(
                            job,
                            current={"window": list(task_obj.window), "hold_days": task_obj.hold_days},
                            force=True,
                        )

                    if task_obj.tent_task is not None:
                        fut = loop.run_in_executor(
                            executor,
                            worker_solve_tent_milp,
                            task_obj.tent_task,
                            rules_dict,
                            job.max_bpr,
                            job.flag,
                            job.struct_queue,
                            node_budget,
                            enumerate_count,
                        )
                        in_flight[fut] = task_obj

                if not in_flight:
                    continue

                await self._drain_struct_queue(job)

                done_futs, _ = await asyncio.wait(
                    in_flight.keys(),
                    timeout=0.05,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done_futs and (time.monotonic() - job.last_progress_emit) >= 1.0:
                    first_task = next(iter(in_flight.values()))
                    self._emit_progress(
                        job,
                        current={"window": list(first_task.window), "hold_days": first_task.hold_days},
                    )

                for fut in done_futs:
                    task_obj = in_flight.pop(fut)
                    if job.flag.value == 2:
                        continue
                    try:
                        res = fut.result()
                    except Exception as exc:
                        job.failed_windows += 1
                        job.windows_done += 1
                        self._emit(
                            job,
                            "error",
                            {"code": "worker_error", "message": str(exc), "recoverable": True},
                        )
                        self._emit(
                            job,
                            "window_done",
                            {
                                "window": list(task_obj.window),
                                "hold_days": task_obj.hold_days,
                                "status": "error",
                                "structures": 0,
                                "certificate": str(exc),
                            },
                        )
                        continue

                    if job.flag.value == 1 or res.get("interrupted", False):
                        job.pending.appendleft(task_obj)
                        continue

                    job.solves += 1
                    job.nodes += int(res.get("nodes", 0))
                    status_raw = str(res.get("status", "optimal"))

                    for s in res.get("structures", []):
                        sid = s["id"]
                        prev = job.by_id.get(sid)
                        if prev is None or float(s["metrics"]["j"]) > float(prev["metrics"]["j"]):
                            job.by_id[sid] = s
                            await self._emit_structure_throttled(job, s)

                    if status_raw == "node_limit":
                        job.windows_done += 1
                        job.node_limit_windows += 1
                        job.node_limit_tasks.append(task_obj)
                        win_status = "node_limit"
                    elif status_raw == "solver_error":
                        job.windows_done += 1
                        job.failed_windows += 1
                        win_status = "error"
                        self._emit(
                            job,
                            "error",
                            {
                                "code": "solver_error",
                                "message": f"MILP solver error on {list(task_obj.window)} h={task_obj.hold_days}",
                                "recoverable": True,
                            },
                        )
                    elif status_raw == "infeasible":
                        job.windows_done += 1
                        job.windows_infeasible_lp += 1
                        win_status = "infeasible"
                    elif status_raw == "interrupted":
                        job.interrupted_windows += 1
                        win_status = "interrupted"
                    else:
                        job.windows_done += 1
                        win_status = "exhausted"

                    self._emit(
                        job,
                        "window_done",
                        {
                            "window": list(task_obj.window),
                            "hold_days": task_obj.hold_days,
                            "status": win_status,
                            "structures": int(res.get("count", 0)),
                            "certificate": None if res.get("count", 0) > 0 else f"MILP {status_raw}",
                        },
                    )
                    self._emit_progress(
                        job,
                        current={"window": list(task_obj.window), "hold_days": task_obj.hold_days},
                    )
        finally:
            if job.flag.value == 2 and job.executor is not None:
                job.executor.shutdown(wait=False, cancel_futures=True)
                job.executor = None

    async def _run_remaining_queue(self, job: DiscoveryJob) -> None:
        try:
            await self._drain_queue(
                job,
                job.rules,
                node_budget=int(job.rules.node_limit),
                enumerate_count=job.enumerate_count,
                emit_wave_start=True,
            )
            if job.flag.value == 2:
                return
            await asyncio.to_thread(self._finalize_structures, job)
            job.state = "done"
            self._emit(job, "done", self._build_done_payload(job))
        except Exception as exc:
            job.failed_windows += 1
            job.state = "done"
            self._emit(job, "error", {"code": "job_error", "message": str(exc), "recoverable": False})
            self._emit(job, "done", self._build_done_payload(job, override_reason="error"))

    async def _run_job(self, job: DiscoveryJob) -> None:
        try:
            snap = job.snapshot
            self._emit(
                job,
                "snapshot",
                {
                    "snapshot_id": snap["snapshot_id"],
                    "as_of": snap["as_of"],
                    "spot": snap["spot"],
                    "n_expirations": len(snap["expirations"]),
                    "n_contracts": sum(len(e["contracts"]) for e in snap["expirations"]),
                    "vol_stats": snap.get("vol_stats", {}),
                },
            )

            base_rules = job.rules
            candidates = tent_discovery.build_global_milp_candidates(snap, base_rules, job.max_bpr)
            if job.flag.value == 2:
                return

            # Run Rust full-chain Stage-0 discovery & global Phase-A LP screening concurrently
            seeds, screen_res = await asyncio.gather(
                asyncio.to_thread(
                    tent_discovery.generate_wide_tent_seeds_rust,
                    snap,
                    base_rules,
                    job.max_bpr,
                    lambda: job.flag.value != 0,
                ),
                self._screen_tent_tasks_phase_a(job, candidates, base_rules),
            )
            if job.flag.value == 2:
                return

            feasible_tasks, lp_infeasible_count, _lp_error_count = screen_res

            # Select Pass-1 active queue: top 32 highest-LP-bound slices, preserving 2-exp & 3-exp coverage
            pass1_tasks: List[_WindowTask] = []
            deferred_tasks: List[_WindowTask] = []
            if len(feasible_tasks) <= 32:
                pass1_tasks = list(feasible_tasks)
            else:
                if base_rules.include_triples:
                    w1_f = [t for t in feasible_tasks if t.wave == 1]
                    w2_f = [t for t in feasible_tasks if t.wave == 2]
                    take_w2 = w2_f[: min(10, len(w2_f))]
                    take_w2_ids = {id(t) for t in take_w2}
                    take_w1 = w1_f[: max(0, 32 - len(take_w2))]
                    picked_ids = {id(t) for t in take_w1} | take_w2_ids
                    # Fill remaining slots if w1 had fewer than allocated
                    for t in feasible_tasks:
                        if len(picked_ids) >= 32:
                            break
                        if id(t) not in picked_ids:
                            picked_ids.add(id(t))
                    pass1_tasks = [t for t in feasible_tasks if id(t) in picked_ids]
                    deferred_tasks = [t for t in feasible_tasks if id(t) not in picked_ids]
                else:
                    pass1_tasks = feasible_tasks[:32]
                    deferred_tasks = feasible_tasks[32:]

            if deferred_tasks:
                job.node_limit_tasks.extend(deferred_tasks)

            w1_count = len({t.window for t in candidates if t.wave == 1})
            w2_count = len({t.window for t in candidates if t.wave == 2})
            self._emit(
                job,
                "plan",
                {
                    "wave1_windows": w1_count,
                    "wave2_windows": w2_count,
                    "holds": len({t.hold_days for t in candidates}) or 1,
                    "lp_feasible": len(feasible_tasks),
                    "lp_infeasible": lp_infeasible_count,
                },
            )

            self._emit(
                job,
                "wave_start",
                {"wave": 1, "label": "Rust + LP-Ranked MILP", "windows": len(pass1_tasks)},
            )
            job.windows_total = len(pass1_tasks)
            self._emit_progress(job, force=True)

            # Stream diversified Stage-0 Rust wide-tent, vol-resilient structures first
            top_seeds = _diversify_structures(seeds, cap=40)
            for s in top_seeds:
                while job.state == "paused" and job.flag.value != 2:
                    await job.resume_event.wait()
                if job.flag.value == 2:
                    return
                sid = s["id"]
                prev = job.by_id.get(sid)
                if prev is None or float(s["metrics"]["j"]) > float(prev["metrics"]["j"]):
                    job.by_id[sid] = s
                    await self._emit_structure_throttled(job, s)

            # Drain Pass-1 globally LP-ranked ratio-capable MILP queue
            job.pending.extend(pass1_tasks)
            node_budget = int(min(base_rules.node_limit, 1500))
            await self._drain_queue(
                job,
                base_rules,
                node_budget=node_budget,
                enumerate_count=job.enumerate_count,
                emit_wave_start=False,
            )
            if job.flag.value == 2:
                return

            # Adaptive relaxation ONLY if strict pass yielded zero structures
            if not job.by_id and base_rules.allow_relaxation and candidates:
                rel_meta = [
                    {"constraint": "core_sd", "from": base_rules.plateau_sd, "to": 0.85},
                    {"constraint": "volga_floor", "from": ">= 0", "to": "relaxed"},
                    {"constraint": "drop_anti_core", "from": base_rules.drop_anti_core, "to": True},
                ]
                job.relaxations_applied = list(rel_meta)
                self._emit(
                    job,
                    "relaxation",
                    {
                        "level": "R1",
                        "relaxed": rel_meta,
                        "reason": "strict_yielded_zero",
                    },
                )
                rel_source = feasible_tasks[:12] if feasible_tasks else [
                    _WindowTask(
                        wave=t.wave,
                        window=t.window,
                        hold_days=t.hold_days,
                        relaxation_level=1,
                        tent_task=_task_to_dict(t),
                    )
                    for t in candidates[:12]
                ]
                relaxed_tasks: List[_WindowTask] = []
                for wt in rel_source:
                    td = dict(wt.tent_task or {})
                    td["core_sd"] = min(float(td.get("core_sd", 0.85)), 0.85)
                    td["relaxation_level"] = 1
                    td["drop_volga"] = True
                    td["drop_anti"] = True
                    td["relaxations"] = list(rel_meta)
                    relaxed_tasks.append(
                        _WindowTask(
                            wave=wt.wave,
                            window=wt.window,
                            hold_days=wt.hold_days,
                            relaxation_level=1,
                            lp_bound=wt.lp_bound,
                            lp_prescreened=False,
                            relaxations=list(rel_meta),
                            tent_task=td,
                        )
                    )
                job.windows_total += len(relaxed_tasks)
                job.pending.extend(relaxed_tasks)
                await self._drain_queue(
                    job,
                    base_rules,
                    node_budget=node_budget,
                    enumerate_count=job.enumerate_count,
                    emit_wave_start=False,
                )
                if job.flag.value == 2:
                    return

            await asyncio.to_thread(self._finalize_structures, job)
            job.state = "done"
            self._emit(job, "done", self._build_done_payload(job))
        except Exception as exc:
            job.failed_windows += 1
            job.state = "done"
            self._emit(job, "error", {"code": "job_error", "message": str(exc), "recoverable": False})
            self._emit(job, "done", self._build_done_payload(job, override_reason="error"))
        finally:
            try:
                stopped = job.flag.value == 2
            except Exception:
                stopped = True
            if stopped and job.executor is not None:
                job.executor.shutdown(wait=False, cancel_futures=True)
                job.executor = None
            elif job.executor is not None and not job.node_limit_tasks:
                job.executor.shutdown(wait=False, cancel_futures=True)
                job.executor = None
