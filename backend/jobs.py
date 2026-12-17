"""Interruptible async job registry and lossless SSE replay bus."""
from __future__ import annotations

import asyncio
import atexit
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import json
import multiprocessing
import time
from typing import Any, AsyncIterator, Deque, Dict, List, Optional, Tuple
import uuid

from backend import clock, milp, scenarios
from backend.rules import SolverRules


def worker_solve_window(
    snapshot: dict,
    window_exps: Tuple[str, ...],
    h_days: int,
    wave: int,
    rules_dict: Dict[str, Any],
    max_bpr: Optional[float],
    relaxation_level: int,
    flag: Any,
    memmap_paths: Optional[Dict[str, str]] = None,
    struct_queue: Any = None,
) -> Dict[str, Any]:
    """Top-level spawn-safe worker entrypoint for solving one (window, hold_days) task."""
    if flag.value != 0:
        return {
            "window": list(window_exps),
            "hold_days": int(h_days),
            "wave": int(wave),
            "status": "interrupted",
            "exhausted": False,
            "interrupted": True,
            "count": 0,
            "lazy_bpr_cuts": 0,
            "verifier_rejected": 0,
            "structures": [],
        }

    if memmap_paths:
        scenarios.load_scenario_memmap(memmap_paths)

    active_rules = SolverRules(**rules_dict)
    bundle = milp.build_window_model(
        snapshot=snapshot,
        window_exps=window_exps,
        h_days=h_days,
        rules=active_rules,
        max_bpr=max_bpr,
    )
    feas, _bound, cert = milp.screen_window_lp(
        bundle,
        active_rules,
        interrupt_check=lambda: flag.value != 0,
    )
    if flag.value != 0:
        return {
            "window": list(window_exps),
            "hold_days": int(h_days),
            "wave": int(wave),
            "status": "interrupted",
            "exhausted": False,
            "interrupted": True,
            "count": 0,
            "lazy_bpr_cuts": 0,
            "verifier_rejected": 0,
            "structures": [],
        }
    if not feas:
        return {
            "window": list(window_exps),
            "hold_days": int(h_days),
            "wave": int(wave),
            "status": "infeasible_lp",
            "exhausted": True,
            "interrupted": False,
            "count": 0,
            "lazy_bpr_cuts": 0,
            "verifier_rejected": 0,
            "certificate": cert,
            "structures": [],
        }

    def _on_struct(s: Dict[str, Any]) -> None:
        if struct_queue is not None and flag.value == 0:
            struct_queue.put(s)

    return milp.enumerate_window(
        bundle=bundle,
        rules=active_rules,
        wave=wave,
        relaxation_level=relaxation_level,
        on_structure=_on_struct if struct_queue is not None else None,
        interrupt_check=lambda: flag.value != 0,
    )


@dataclass
class _WindowTask:
    wave: int
    window: Tuple[str, ...]
    hold_days: int
    relaxation_level: int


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
    node_limit_windows: int = 0
    current_wave: int = 1
    last_progress_emit: float = 0.0
    last_structure_emit: float = 0.0


def _format_sse(event_id: int, event_name: str, data_json: str) -> str:
    return f"id: {event_id}\nevent: {event_name}\ndata: {data_json}\n\n"


class DiscoveryJobManager:
    """Manages async MILP discovery jobs with <150ms cross-process interrupts & lossless SSE."""

    def __init__(self) -> None:
        self._mp_ctx = multiprocessing.get_context("spawn")
        self._manager = self._mp_ctx.Manager()
        self._jobs: Dict[str, DiscoveryJob] = {}
        atexit.register(self.shutdown)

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

    def _emit_progress(self, job: DiscoveryJob, current: Optional[Dict[str, Any]] = None, force: bool = False) -> None:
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
        self._finalize_structures(job)
        self._emit(
            job,
            "done",
            {
                "reason": "user_stop",
                "exhaustive": False,
                "node_limit_windows": job.node_limit_windows,
                "structures": len(job.final_structures),
                "result_hash": job.result_hash or milp.compute_result_hash([]),
                "relaxations": job.relaxations_applied,
                "certificates": job.certificates if not job.final_structures else [],
            },
        )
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
        job.flag.value = 0
        job.state = "running"
        job.done_emitted = False
        job.node_limit_windows = 0
        job.resume_event.set()
        for t in requeued:
            job.pending.append(t)
        if requeued and (job.task is None or job.task.done()):
            job.task = asyncio.create_task(self._run_remaining_queue(job))
        elif not requeued:
            self._emit(
                job,
                "done",
                {
                    "reason": "completed",
                    "exhaustive": True,
                    "node_limit_windows": 0,
                    "structures": len(job.final_structures),
                    "result_hash": job.result_hash or milp.compute_result_hash([]),
                    "relaxations": job.relaxations_applied,
                    "certificates": [],
                },
            )
            job.state = "done"
        return {
            "state": "running",
            "requeued_windows": len(requeued),
            "new_node_limit": new_node_limit,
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
            # Replay buffered events strictly > last_event_id
            snapshot_buf = list(job.replay_buffer)
            for eid, evt_name, data_json in snapshot_buf:
                if eid > last_sent:
                    last_sent = eid
                    yield _format_sse(eid, evt_name, data_json)
                    if evt_name == "done":
                        return

            # Stream live events with 10.0 s heartbeat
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
                    hb_id = job.next_event_id
                    job.next_event_id += 1
                    hb_json = json.dumps({"t": round(time.monotonic(), 3)})
                    job.replay_buffer.append((hb_id, "heartbeat", hb_json))
                    last_sent = max(last_sent, hb_id)
                    yield _format_sse(hb_id, "heartbeat", hb_json)
        finally:
            if q in job.subscribers:
                job.subscribers.remove(q)

    def _finalize_structures(self, job: DiscoveryJob) -> None:
        if not job.by_id:
            job.final_structures = []
            job.result_hash = milp.compute_result_hash([])
            return
        final_list = [
            milp._evaluate_structure_across_holds(s, job.snapshot, job.rules)
            for s in job.by_id.values()
        ]
        final_list.sort(key=lambda s: (-float(s["metrics"]["j"]), str(s["id"])))
        job.final_structures = final_list
        job.result_hash = milp.compute_result_hash(final_list)

    def _build_tasks(
        self,
        job: DiscoveryJob,
        wave1: List[Tuple[str, ...]],
        wave2: List[Tuple[str, ...]],
        relax_level: int,
    ) -> List[_WindowTask]:
        exp_by_iso = {str(e["expiration"]): e for e in job.snapshot["expirations"]}
        tasks: List[_WindowTask] = []
        for wave_num, windows in ((1, wave1), (2, wave2)):
            for w in windows:
                tdays_e1 = float(exp_by_iso[w[0]]["dte_trading"])
                for h_val in clock.HOLD_GRID:
                    if float(h_val) <= tdays_e1 - 1.0 + 1e-9:
                        tasks.append(
                            _WindowTask(
                                wave=wave_num,
                                window=w,
                                hold_days=int(h_val),
                                relaxation_level=relax_level,
                            )
                        )
        return tasks

    async def _drain_queue(self, job: DiscoveryJob, active_rules: SolverRules) -> None:
        loop = asyncio.get_running_loop()
        if job.executor is None:
            job.executor = ProcessPoolExecutor(
                max_workers=active_rules.workers,
                mp_context=self._mp_ctx,
            )

        rules_dict = active_rules.model_dump()
        in_flight: Dict[asyncio.Future, _WindowTask] = {}
        emitted_waves: set[int] = set()

        try:
            while job.pending or in_flight:
                if job.flag.value == 2:
                    break

                if job.state == "paused":
                    # Wait for in-flight futures to abort (<150ms) and re-queue them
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

                # Submit up to workers
                while job.pending and len(in_flight) < active_rules.workers and job.flag.value == 0:
                    task_obj = job.pending.popleft()
                    if task_obj.wave not in emitted_waves:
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
                    win_set = set(task_obj.window)
                    snap_slice = {
                        **job.snapshot,
                        "expirations": [
                            e for e in job.snapshot.get("expirations", [])
                            if e.get("expiration") in win_set
                        ],
                    }
                    fut = loop.run_in_executor(
                        job.executor,
                        worker_solve_window,
                        snap_slice,
                        task_obj.window,
                        task_obj.hold_days,
                        task_obj.wave,
                        rules_dict,
                        job.max_bpr,
                        task_obj.relaxation_level,
                        job.flag,
                        None,
                        job.struct_queue,
                    )
                    in_flight[fut] = task_obj

                if not in_flight:
                    continue

                # Drain real-time structures from worker queue
                while job.struct_queue is not None and job.flag.value == 0 and job.state == "running":
                    try:
                        s = job.struct_queue.get_nowait()
                    except Exception:
                        break
                    sid = s["id"]
                    prev = job.by_id.get(sid)
                    if prev is None or float(s["metrics"]["j"]) > float(prev["metrics"]["j"]):
                        job.by_id[sid] = s
                        self._emit(job, "structure", s)
                        self._emit_progress(
                            job,
                            current={"window": list(s["window"]), "hold_days": int(s["best_hold_days"])},
                        )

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
                        self._emit(
                            job,
                            "error",
                            {"code": "worker_error", "message": str(exc), "recoverable": True},
                        )
                        continue

                    if job.flag.value == 1 or res.get("interrupted", False):
                        job.pending.appendleft(task_obj)
                        continue

                    job.solves += 1
                    job.windows_done += 1
                    status_raw = str(res.get("status", "optimal"))
                    if status_raw == "node_limit":
                        job.node_limit_windows += 1
                        job.node_limit_tasks.append(task_obj)
                        win_status = "node_limit"
                    elif status_raw == "infeasible_lp":
                        win_status = "infeasible_lp"
                        job.certificates.append(
                            {
                                "window": list(task_obj.window),
                                "hold_days": task_obj.hold_days,
                                "wave": task_obj.wave,
                                "status": "infeasible_lp",
                                "certificate": res.get("certificate"),
                            }
                        )
                    elif status_raw == "interrupted":
                        win_status = "interrupted"
                    else:
                        win_status = "exhausted"

                    for s in res.get("structures", []):
                        sid = s["id"]
                        prev = job.by_id.get(sid)
                        if prev is None or float(s["metrics"]["j"]) > float(prev["metrics"]["j"]):
                            job.by_id[sid] = s
                            if job.flag.value == 0 and job.state == "running":
                                self._emit(job, "structure", s)
                                now = time.monotonic()
                                if (now - job.last_structure_emit) < 0.05:
                                    await asyncio.sleep(0.0)
                                job.last_structure_emit = now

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
            await self._drain_queue(job, job.rules)
            if job.flag.value == 2:
                return
            self._finalize_structures(job)
            job.state = "done"
            reason = "completed" if job.final_structures else "no_viable_structures"
            self._emit(
                job,
                "done",
                {
                    "reason": reason,
                    "exhaustive": job.node_limit_windows == 0,
                    "node_limit_windows": job.node_limit_windows,
                    "structures": len(job.final_structures),
                    "result_hash": job.result_hash or milp.compute_result_hash([]),
                    "relaxations": job.relaxations_applied,
                    "certificates": job.certificates if not job.final_structures else [],
                },
            )
        except Exception as exc:
            job.state = "done"
            self._emit(job, "error", {"code": "job_error", "message": str(exc), "recoverable": False})
            self._emit(
                job,
                "done",
                {
                    "reason": "error",
                    "exhaustive": False,
                    "node_limit_windows": job.node_limit_windows,
                    "structures": len(job.final_structures),
                    "result_hash": job.result_hash or milp.compute_result_hash([]),
                    "relaxations": job.relaxations_applied,
                    "certificates": job.certificates,
                },
            )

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

            wave1, wave2 = milp.generate_wave_windows(snap, job.rules)
            tasks = self._build_tasks(job, wave1, wave2, 0)
            if job.flag.value == 2:
                return

            job.windows_total = len(tasks)
            self._emit(
                job,
                "plan",
                {
                    "wave1_windows": len(wave1),
                    "wave2_windows": len(wave2),
                    "holds": len(clock.HOLD_GRID),
                    "lp_feasible": len(tasks),
                    "lp_infeasible": 0,
                },
            )

            job.pending.extend(tasks)
            await self._drain_queue(job, job.rules)
            if job.flag.value == 2:
                return

            # Progressive R1-R5 relaxation if strict yielded zero
            if not job.by_id and job.rules.allow_relaxation:
                cur_data = job.rules.model_dump()
                for level, _desc, updates in milp._relaxation_steps(job.rules):
                    if job.flag.value == 2:
                        return
                    relaxed_items = [
                        {"constraint": k, "from": cur_data.get(k), "to": v}
                        for k, v in updates.items()
                    ]
                    cur_data.update(updates)
                    active_rules = SolverRules(**cur_data)
                    job.rules = active_rules
                    job.relaxations_applied.extend(relaxed_items)
                    self._emit(
                        job,
                        "relaxation",
                        {
                            "level": f"R{level}",
                            "relaxed": relaxed_items,
                            "reason": "strict_yielded_zero",
                        },
                    )
                    tasks_r = self._build_tasks(job, wave1, wave2, level)
                    job.windows_total += len(tasks_r)
                    job.pending.extend(tasks_r)
                    await self._drain_queue(job, active_rules)
                    if job.by_id or job.flag.value == 2:
                        break

            if job.flag.value == 2:
                return

            self._finalize_structures(job)
            job.state = "done"
            reason = "completed" if job.final_structures else "no_viable_structures"
            self._emit(
                job,
                "done",
                {
                    "reason": reason,
                    "exhaustive": job.node_limit_windows == 0,
                    "node_limit_windows": job.node_limit_windows,
                    "structures": len(job.final_structures),
                    "result_hash": job.result_hash or milp.compute_result_hash([]),
                    "relaxations": job.relaxations_applied,
                    "certificates": job.certificates if not job.final_structures else [],
                },
            )
        except Exception as exc:
            job.state = "done"
            self._emit(job, "error", {"code": "job_error", "message": str(exc), "recoverable": False})
            self._emit(
                job,
                "done",
                {
                    "reason": "error",
                    "exhaustive": False,
                    "node_limit_windows": job.node_limit_windows,
                    "structures": len(job.final_structures),
                    "result_hash": job.result_hash or milp.compute_result_hash([]),
                    "relaxations": job.relaxations_applied,
                    "certificates": job.certificates,
                },
            )
        finally:
            if job.executor is not None:
                job.executor.shutdown(wait=False, cancel_futures=True)
                job.executor = None
