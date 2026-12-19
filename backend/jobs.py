"""Interruptible async job registry, two-phase LP-screened discovery & lossless SSE replay bus."""
from __future__ import annotations

import asyncio
import atexit
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import json
import multiprocessing
import tempfile
import time
from typing import Any, AsyncIterator, Deque, Dict, List, Optional, Tuple
import uuid

from backend import clock, milp, scenarios, tent_discovery
from backend.rules import SolverRules

# Per-worker read-only immutable snapshot and persistent BPR cache (populated via _init_worker).
_WORKER_SNAPSHOT: Optional[dict] = None
_WORKER_BPR_CACHE: Dict[Any, Any] = {}


def _init_worker(full_snapshot: dict) -> None:
    """Initialize spawned worker with the full immutable snapshot and clean BPR cache."""
    global _WORKER_SNAPSHOT, _WORKER_BPR_CACHE
    _WORKER_SNAPSHOT = full_snapshot
    _WORKER_BPR_CACHE = {}


def _memmap_key(e1_iso: str, h_days: int, rules: SolverRules) -> Tuple:
    return (
        str(e1_iso),
        int(h_days),
        round(float(rules.plateau_sd), 4),
        round(float(rules.plateau_target_sd), 4),
        round(float(rules.phi_entry), 6),
        round(float(rules.phi_exit), 6),
        round(float(rules.fee_per_side), 6),
    )


def _get_worker_scenario_entry(
    snapshot: dict,
    e1_iso: str,
    h_days: int,
    rules: SolverRules,
    memmap_meta: Optional[Dict[str, Any]] = None,
) -> scenarios.ScenarioMatrixCacheEntry:
    if memmap_meta is not None:
        return scenarios.load_scenario_entry_from_memmap(snapshot, rules, memmap_meta)
    return scenarios.get_or_build_scenarios(snapshot, e1_iso, h_days, rules)


def worker_screen_window_batch(
    batch_tasks: List[Tuple[int, Tuple[str, ...], int]],
    rules_dict: Dict[str, Any],
    max_bpr: Optional[float],
    memmap_paths_by_key: Dict[Tuple, Dict[str, Any]],
    flag: Any,
) -> List[Dict[str, Any]]:
    """Run Phase-A LP relaxation screening for a batch of (wave, window, hold_days) tasks."""
    if _WORKER_SNAPSHOT is None:
        raise RuntimeError("Worker snapshot not initialized")
    active_rules = SolverRules(**rules_dict)
    snap = _WORKER_SNAPSHOT
    out: List[Dict[str, Any]] = []

    for wave, window_exps, h_days in batch_tasks:
        if flag.value != 0:
            out.append({
                "wave": int(wave),
                "window": list(window_exps),
                "hold_days": int(h_days),
                "lp_status": "interrupted",
                "feasible": False,
                "bound": float("-inf"),
                "certificate": "Interrupted during LP screen",
            })
            continue

        e1_iso = tuple(sorted(window_exps))[0]
        mm_meta = memmap_paths_by_key.get(_memmap_key(e1_iso, h_days, active_rules))
        try:
            scen_entry = _get_worker_scenario_entry(snap, e1_iso, h_days, active_rules, mm_meta)
            lp_status, feas, bound, cert = milp.screen_window_lp_fast(
                snapshot=snap,
                window_exps=window_exps,
                h_days=h_days,
                rules=active_rules,
                max_bpr=max_bpr,
                scen_entry=scen_entry,
                bpr_cache=_WORKER_BPR_CACHE,
                interrupt_check=lambda: flag.value != 0,
            )
            out.append({
                "wave": int(wave),
                "window": list(window_exps),
                "hold_days": int(h_days),
                "lp_status": lp_status,
                "feasible": bool(feas),
                "bound": float(bound),
                "certificate": cert,
            })
        except Exception as exc:
            out.append({
                "wave": int(wave),
                "window": list(window_exps),
                "hold_days": int(h_days),
                "lp_status": "solver_error",
                "feasible": False,
                "bound": float("-inf"),
                "certificate": f"LP worker error: {exc}",
            })
    return out


def worker_solve_window(
    snapshot: Optional[dict],
    window_exps: Tuple[str, ...],
    h_days: int,
    wave: int,
    rules_dict: Dict[str, Any],
    max_bpr: Optional[float],
    relaxation_level: int,
    flag: Any,
    memmap_paths: Optional[Dict[str, Any]] = None,
    struct_queue: Any = None,
    lp_prescreened: bool = False,
    relaxations: Optional[List[Dict[str, Any]]] = None,
    node_budget: Optional[int] = None,
    incumbent_batch_limit: Optional[int] = None,
    max_improving_sols: Optional[int] = None,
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
            "nodes": 0,
            "lazy_bpr_cuts": 0,
            "verifier_rejected": 0,
            "structures": [],
        }

    snap = snapshot if snapshot is not None else _WORKER_SNAPSHOT
    if snap is None:
        raise RuntimeError("Worker snapshot not available")

    active_rules = SolverRules(**rules_dict)
    w_tuple = tuple(sorted(window_exps))
    e1_iso = w_tuple[0]
    scen_entry = _get_worker_scenario_entry(snap, e1_iso, h_days, active_rules, memmap_paths)

    bundle = milp.build_window_model(
        snapshot=snap,
        window_exps=w_tuple,
        h_days=h_days,
        rules=active_rules,
        max_bpr=max_bpr,
        scen_entry=scen_entry,
        bpr_cache=_WORKER_BPR_CACHE if _WORKER_SNAPSHOT is not None else None,
    )

    if not lp_prescreened:
        lp_status, feas, _bound, cert = milp.screen_window_lp_status(
            bundle,
            active_rules,
            interrupt_check=lambda: flag.value != 0,
        )
        if flag.value != 0 or lp_status == "interrupted":
            return {
                "window": list(w_tuple),
                "hold_days": int(h_days),
                "wave": int(wave),
                "status": "interrupted",
                "exhausted": False,
                "interrupted": True,
                "count": 0,
                "nodes": 0,
                "lazy_bpr_cuts": 0,
                "verifier_rejected": 0,
                "structures": [],
            }
        if lp_status == "solver_error":
            return {
                "window": list(w_tuple),
                "hold_days": int(h_days),
                "wave": int(wave),
                "status": "solver_error",
                "exhausted": False,
                "interrupted": False,
                "count": 0,
                "nodes": 0,
                "lazy_bpr_cuts": 0,
                "verifier_rejected": 0,
                "certificate": cert,
                "structures": [],
            }
        if not feas:
            return {
                "window": list(w_tuple),
                "hold_days": int(h_days),
                "wave": int(wave),
                "status": "infeasible_lp",
                "exhausted": True,
                "interrupted": False,
                "count": 0,
                "nodes": 0,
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
        relaxations=relaxations,
        node_budget=node_budget,
        has_budget_cap=max_bpr is not None,
        incumbent_batch_limit=incumbent_batch_limit,
        max_improving_sols=max_improving_sols,
    )


def worker_solve_tent_milp(
    task_dict: Dict[str, Any],
    rules_dict: Dict[str, Any],
    max_bpr: Optional[float],
    flag: Any,
    struct_queue: Any = None,
    node_budget: Optional[int] = None,
    enumerate_count: int = 2,
) -> Dict[str, Any]:
    """Top-level spawn-safe worker for one wide-tent vol-agnostic multi-expiry MILP task."""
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
    task = tent_discovery.TentMilpTask(
        wave=int(task_dict["wave"]),
        window=tuple(task_dict["window"]),
        hold_days=int(task_dict["hold_days"]),
        core_sd=float(task_dict["core_sd"]),
        bpr_cap=float(task_dict["bpr_cap"]),
        relaxation_level=int(task_dict.get("relaxation_level", 0)),
        drop_volga=bool(task_dict.get("drop_volga", False)),
        drop_anti=bool(task_dict.get("drop_anti", False)),
        relaxations=tuple(task_dict.get("relaxations", ())),
    )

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

    # Shared scenario memmap state
    memmap_dir: Optional[tempfile.TemporaryDirectory] = None
    memmap_index: Dict[Tuple, Dict[str, Any]] = field(default_factory=dict)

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
    windows_infeasible_lp: int = 0
    node_limit_windows: int = 0
    failed_windows: int = 0
    interrupted_windows: int = 0
    current_wave: int = 1
    last_progress_emit: float = 0.0
    last_structure_emit: float = 0.0


def _format_sse(event_id: int, event_name: str, data_json: str) -> str:
    return f"id: {event_id}\nevent: {event_name}\ndata: {data_json}\n\n"


class DiscoveryJobManager:
    """Manages async MILP discovery jobs with two-phase LP screening, memmaps & lossless SSE."""

    def __init__(self) -> None:
        self._mp_ctx = multiprocessing.get_context("spawn")
        self._manager = self._mp_ctx.Manager()
        self._jobs: Dict[str, DiscoveryJob] = {}
        atexit.register(self.shutdown)

    def _cleanup_job_memmaps(self, job: DiscoveryJob) -> None:
        if job.memmap_dir is not None:
            try:
                job.memmap_dir.cleanup()
            except Exception:
                pass
            job.memmap_dir = None
        job.memmap_index.clear()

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
            self._cleanup_job_memmaps(job)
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
            # Sleep in short slices so pause/stop aborts well under 150ms.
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
        self._cleanup_job_memmaps(job)
        return {"state": "stopped"}

    async def dig_deeper(self, job_id: str) -> Dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        requeued = list(job.node_limit_tasks)
        job.node_limit_tasks.clear()
        new_node_limit = int(job.rules.node_limit) * 5
        job.rules = job.rules.model_copy(update={"node_limit": new_node_limit})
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
            # Replay buffered events strictly > last_event_id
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

            # Stream live events with comment keepalive heartbeat (does not pollute replay buffer or IDs)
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
            if "source_tag" in s
            else milp._evaluate_structure_across_holds(s, job.snapshot, job.rules)
            for s in job.by_id.values()
        ]
        final_list.sort(key=lambda s: (-float(s["metrics"]["j"]), str(s["id"])))
        job.final_structures = final_list
        job.result_hash = milp.compute_result_hash(final_list)

    def _build_wave_tasks(
        self,
        job: DiscoveryJob,
        wave_num: int,
        windows: List[Tuple[str, ...]],
        relax_level: int,
        relaxations: List[Dict[str, Any]],
    ) -> List[_WindowTask]:
        exp_by_iso = {str(e["expiration"]): e for e in job.snapshot["expirations"]}
        tasks: List[_WindowTask] = []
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
                            relaxations=list(relaxations),
                        )
                    )
        return tasks

    def _prepare_scenario_memmaps_sync(
        self,
        job: DiscoveryJob,
        tasks: List[_WindowTask],
        active_rules: SolverRules,
    ) -> None:
        if not tasks:
            return
        if job.memmap_dir is None:
            job.memmap_dir = tempfile.TemporaryDirectory(prefix=f"spx_mm_{job.job_id}_")
        mm_dir = job.memmap_dir.name
        seen: set[Tuple] = set()
        for t in tasks:
            if job.flag.value == 2:
                return
            e1_iso = t.window[0]
            mk = _memmap_key(e1_iso, t.hold_days, active_rules)
            if mk in seen or mk in job.memmap_index:
                continue
            seen.add(mk)
            entry = scenarios.get_or_build_scenarios(job.snapshot, e1_iso, t.hold_days, active_rules)
            job.memmap_index[mk] = scenarios.export_scenario_memmap(entry, mm_dir)

    async def _screen_tasks_phase_a(
        self,
        job: DiscoveryJob,
        tasks: List[_WindowTask],
        active_rules: SolverRules,
        *,
        emit_progress: bool = True,
    ) -> Tuple[List[_WindowTask], int, int, int]:
        """Run global Phase-A LP screening in parallel with shared scenario memmaps."""
        if not tasks:
            return [], 0, 0, 0

        await asyncio.to_thread(self._prepare_scenario_memmaps_sync, job, tasks, active_rules)
        if job.flag.value == 2:
            return [], 0, 0, 0

        loop = asyncio.get_running_loop()
        executor = self._ensure_executor(job, active_rules.workers)
        rules_dict = active_rules.model_dump()

        # Group tasks by window so each worker builds/reuses BPR matrices once per window.
        by_window: Dict[Tuple[int, Tuple[str, ...]], List[Tuple[int, Tuple[str, ...], int]]] = defaultdict(list)
        task_lookup: Dict[Tuple[int, Tuple[str, ...], int], _WindowTask] = {}
        for t in tasks:
            key = (t.wave, t.window, t.hold_days)
            by_window[(t.wave, t.window)].append(key)
            task_lookup[key] = t

        batches = list(by_window.values())
        mm_for_batch: Dict[Tuple, Dict[str, Any]] = {}
        for t in tasks:
            mk = _memmap_key(t.window[0], t.hold_days, active_rules)
            if mk in job.memmap_index:
                mm_for_batch[mk] = job.memmap_index[mk]

        pending_batches: Deque[List[Tuple[int, Tuple[str, ...], int]]] = deque(batches)
        in_flight: Dict[asyncio.Future, List[Tuple[int, Tuple[str, ...], int]]] = {}
        feasible: List[_WindowTask] = []
        infeasible_count = 0
        error_count = 0

        while pending_batches or in_flight:
            if job.flag.value == 2:
                break
            if job.state == "paused":
                if in_flight:
                    done_futs, _ = await asyncio.wait(
                        in_flight.keys(),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for fut in done_futs:
                        batch = in_flight.pop(fut)
                        pending_batches.appendleft(batch)
                else:
                    await job.resume_event.wait()
                continue

            while pending_batches and len(in_flight) < active_rules.workers and job.flag.value == 0:
                batch = pending_batches.popleft()
                batch_mm = {}
                for _bw, bwin, bh in batch:
                    bmk = _memmap_key(bwin[0], bh, active_rules)
                    if bmk in mm_for_batch:
                        batch_mm[bmk] = mm_for_batch[bmk]
                fut = loop.run_in_executor(
                    executor,
                    worker_screen_window_batch,
                    batch,
                    rules_dict,
                    job.max_bpr,
                    batch_mm,
                    job.flag,
                )
                in_flight[fut] = batch

            if not in_flight:
                continue

            done_futs, _ = await asyncio.wait(
                in_flight.keys(),
                timeout=0.05,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if emit_progress and not done_futs and (time.monotonic() - job.last_progress_emit) >= 1.0:
                first_batch = next(iter(in_flight.values()))
                self._emit_progress(
                    job,
                    current={"window": list(first_batch[0][1]), "hold_days": first_batch[0][2]},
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

                requeue_items: List[Tuple[int, Tuple[str, ...], int]] = []
                for item in results:
                    lp_st = str(item["lp_status"])
                    w_tup = tuple(item["window"])
                    t_key = (int(item["wave"]), w_tup, int(item["hold_days"]))
                    if lp_st == "interrupted" or job.flag.value == 1:
                        requeue_items.append(t_key)
                        continue
                    if item["feasible"]:
                        t_obj = task_lookup[t_key]
                        t_obj.lp_bound = float(item["bound"])
                        t_obj.lp_prescreened = True
                        feasible.append(t_obj)
                    elif lp_st == "solver_error":
                        error_count += 1
                        job.failed_windows += 1
                        job.certificates.append({
                            "window": list(w_tup),
                            "hold_days": int(item["hold_days"]),
                            "wave": int(item["wave"]),
                            "status": "solver_error",
                            "certificate": item["certificate"],
                        })
                    else:
                        infeasible_count += 1
                        job.windows_infeasible_lp += 1
                        job.certificates.append({
                            "window": list(w_tup),
                            "hold_days": int(item["hold_days"]),
                            "wave": int(item["wave"]),
                            "status": "infeasible_lp",
                            "certificate": item["certificate"],
                        })
                if requeue_items:
                    pending_batches.appendleft(requeue_items)

        # Deterministic descending LP-bound prioritization
        feasible.sort(key=lambda t: (t.wave, -round(t.lp_bound, 6), t.window, t.hold_days))
        return feasible, len(feasible), infeasible_count, error_count

    async def _drain_struct_queue(self, job: DiscoveryJob) -> None:
        while job.struct_queue is not None and job.flag.value == 0 and job.state == "running":
            try:
                s = job.struct_queue.get_nowait()
            except Exception:
                break
            sid = s["id"]
            prev = job.by_id.get(sid)
            if prev is None or float(s["metrics"]["j"]) > float(prev["metrics"]["j"]):
                job.by_id[sid] = s
                await self._emit_structure_throttled(job, s)
                self._emit_progress(
                    job,
                    current={"window": list(s["window"]), "hold_days": int(s["best_hold_days"])},
                )

    async def _drain_queue(
        self,
        job: DiscoveryJob,
        active_rules: SolverRules,
        *,
        node_budget: Optional[int] = None,
        incumbent_batch_limit: Optional[int] = None,
        max_improving_sols: Optional[int] = None,
        capture_incomplete_to: Optional[List[_WindowTask]] = None,
        emit_wave_start: bool = True,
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
                            2,
                        )
                    else:
                        mk = _memmap_key(task_obj.window[0], task_obj.hold_days, active_rules)
                        mm_meta = job.memmap_index.get(mk)
                        fut = loop.run_in_executor(
                            executor,
                            worker_solve_window,
                            None,
                            task_obj.window,
                            task_obj.hold_days,
                            task_obj.wave,
                            rules_dict,
                            job.max_bpr,
                            task_obj.relaxation_level,
                            job.flag,
                            mm_meta,
                            job.struct_queue,
                            task_obj.lp_prescreened,
                            task_obj.relaxations,
                            node_budget,
                            incumbent_batch_limit,
                            max_improving_sols,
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
                        if capture_incomplete_to is not None:
                            capture_incomplete_to.append(task_obj)
                            continue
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
                    elif status_raw == "infeasible_lp":
                        job.windows_done += 1
                        job.windows_infeasible_lp += 1
                        win_status = "infeasible_lp"
                        job.certificates.append({
                            "window": list(task_obj.window),
                            "hold_days": task_obj.hold_days,
                            "wave": task_obj.wave,
                            "status": "infeasible_lp",
                            "certificate": res.get("certificate"),
                        })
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

    async def _run_phase_b_staged(
        self,
        job: DiscoveryJob,
        feasible_tasks: List[_WindowTask],
        active_rules: SolverRules,
    ) -> None:
        if not feasible_tasks or job.flag.value == 2:
            return
        fast_budget = int(active_rules.fast_first_pass_nodes)
        full_budget = int(active_rules.node_limit)

        if full_budget > fast_budget:
            stage2_tasks: List[_WindowTask] = []
            job.pending.extend(feasible_tasks)
            await self._drain_queue(
                job,
                active_rules,
                node_budget=fast_budget,
                incumbent_batch_limit=1,
                max_improving_sols=1,
                capture_incomplete_to=stage2_tasks,
                emit_wave_start=True,
            )
            if job.flag.value == 2 or not stage2_tasks:
                return
            job.pending.extend(stage2_tasks)
            await self._drain_queue(
                job,
                active_rules,
                node_budget=full_budget,
                incumbent_batch_limit=None,
                max_improving_sols=None,
                capture_incomplete_to=None,
                emit_wave_start=False,
            )
        else:
            job.pending.extend(feasible_tasks)
            await self._drain_queue(
                job,
                active_rules,
                node_budget=full_budget,
                incumbent_batch_limit=None,
                max_improving_sols=None,
                capture_incomplete_to=None,
                emit_wave_start=True,
            )

    async def _run_remaining_queue(self, job: DiscoveryJob) -> None:
        try:
            await self._drain_queue(
                job,
                job.rules,
                node_budget=int(job.rules.node_limit),
                incumbent_batch_limit=None,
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
            tent_tasks = tent_discovery.build_milp_frontier_tasks(snap, base_rules, job.max_bpr)
            if not base_rules.include_triples:
                tent_tasks = [t for t in tent_tasks if len(t.window) == 2]
            if job.flag.value == 2:
                return

            w1_count = len({t.window for t in tent_tasks if t.wave == 1})
            w2_count = len({t.window for t in tent_tasks if t.wave == 2})
            self._emit(
                job,
                "plan",
                {
                    "wave1_windows": w1_count,
                    "wave2_windows": w2_count,
                    "holds": len({t.hold_days for t in tent_tasks}) or 1,
                    "lp_feasible": len(tent_tasks),
                    "lp_infeasible": 0,
                },
            )

            self._emit(
                job,
                "wave_start",
                {"wave": 1, "label": "Wide-Tent Discovery", "windows": len(tent_tasks)},
            )
            job.windows_total = len(tent_tasks)
            self._emit_progress(job, force=True)

            # Track 0: Ultra-fast (<0.5s) multi-expiry wide-tent, vol-agnostic seeds
            while job.state == "paused" and job.flag.value != 2:
                await job.resume_event.wait()
            if job.flag.value == 2:
                return

            seeds = await asyncio.to_thread(
                tent_discovery.generate_wide_tent_seeds,
                snap,
                base_rules,
                job.max_bpr,
                lambda: job.flag.value != 0,
            )
            if job.flag.value == 2:
                return
            # Select up to 30 best diverse seeds across all families so Track 0 streams in <1.5s
            by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for s in seeds:
                by_family[str(s.get("source_tag", "seed"))].append(s)
            for fam_list in by_family.values():
                fam_list.sort(key=lambda x: (-float(x["metrics"]["j"]), str(x["id"])))
            top_seeds: List[Dict[str, Any]] = []
            seen_seed_ids: set[str] = set()
            fam_keys = sorted(by_family.keys(), key=lambda fk: -float(by_family[fk][0]["metrics"]["j"]))
            round_idx = 0
            while len(top_seeds) < 30:
                added_any = False
                for fk in fam_keys:
                    if round_idx < len(by_family[fk]):
                        cand = by_family[fk][round_idx]
                        cid = str(cand["id"])
                        if cid not in seen_seed_ids:
                            seen_seed_ids.add(cid)
                            top_seeds.append(cand)
                            added_any = True
                            if len(top_seeds) >= 30:
                                break
                if not added_any:
                    break
                round_idx += 1
            top_seeds.sort(key=lambda x: (-float(x["metrics"]["j"]), str(x["id"])))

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

            # Track 1: Parallel multi-expiry Tent-EV-Vol MILP frontier
            def _wrap(t: tent_discovery.TentMilpTask) -> _WindowTask:
                tdict = {
                    "wave": t.wave,
                    "window": list(t.window),
                    "hold_days": t.hold_days,
                    "core_sd": t.core_sd,
                    "bpr_cap": t.bpr_cap,
                    "relaxation_level": t.relaxation_level,
                    "drop_volga": t.drop_volga,
                    "drop_anti": t.drop_anti,
                    "relaxations": list(t.relaxations),
                }
                return _WindowTask(
                    wave=t.wave,
                    window=t.window,
                    hold_days=t.hold_days,
                    relaxation_level=t.relaxation_level,
                    relaxations=list(t.relaxations),
                    tent_task=tdict,
                )

            job.pending.extend(_wrap(t) for t in tent_tasks)
            node_budget = int(min(base_rules.node_limit, 1200))
            await self._drain_queue(
                job,
                base_rules,
                node_budget=node_budget,
                emit_wave_start=False,
            )
            if job.flag.value == 2:
                return

            # Adaptive relaxation ONLY if strict pass yielded zero structures
            if not job.by_id and base_rules.allow_relaxation and tent_tasks:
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
                relaxed_tasks = [
                    tent_discovery.TentMilpTask(
                        wave=t.wave,
                        window=t.window,
                        hold_days=t.hold_days,
                        core_sd=min(t.core_sd, 0.85),
                        bpr_cap=t.bpr_cap,
                        relaxation_level=1,
                        drop_volga=True,
                        drop_anti=True,
                        relaxations=tuple(rel_meta),
                    )
                    for t in tent_tasks[:12]
                ]
                job.windows_total += len(relaxed_tasks)
                job.pending.extend(_wrap(t) for t in relaxed_tasks)
                await self._drain_queue(
                    job,
                    base_rules,
                    node_budget=node_budget,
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
                self._cleanup_job_memmaps(job)
            elif job.executor is not None and not job.node_limit_tasks:
                job.executor.shutdown(wait=False, cancel_futures=True)
                job.executor = None
