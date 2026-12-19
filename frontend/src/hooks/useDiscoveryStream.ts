import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  DiscoveryPlan,
  DiscoveryProgress,
  RelaxationEvent,
  SolverRules,
  StructurePayload,
} from '../types/terminal';

export type DiscoveryState = 'idle' | 'running' | 'paused' | 'done' | 'error';

export function normalizeStructurePayload(raw: unknown): StructurePayload | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  if (typeof obj.id !== 'string' || !Array.isArray(obj.window) || !Array.isArray(obj.legs)) {
    return null;
  }
  const metricsRaw = obj.metrics as Record<string, unknown> | undefined;
  if (!metricsRaw || typeof metricsRaw !== 'object') return null;
  const greeksRaw = metricsRaw.greeks as Record<string, unknown> | undefined;
  const plateauRaw = metricsRaw.plateau_sd as Record<string, unknown> | undefined;
  if (!greeksRaw || typeof greeksRaw !== 'object' || !plateauRaw || typeof plateauRaw !== 'object') {
    return null;
  }
  const retOnBpr = metricsRaw.ret_on_bpr_pct;
  const jScore = metricsRaw.j;
  if (typeof retOnBpr !== 'number' || !Number.isFinite(retOnBpr)) return null;
  if (typeof jScore !== 'number' || !Number.isFinite(jScore)) return null;
  if (!Array.isArray(obj.feasible_holds)) return null;
  const feasibleHolds = obj.feasible_holds
    .map((h) => (typeof h === 'number' ? h : null))
    .filter((h): h is number => h !== null && Number.isFinite(h));
  const proofVal =
    obj.proof === 'optimal' || obj.proof === 'gap' || obj.proof === 'node_limit'
      ? obj.proof
      : null;
  if (proofVal === null) return null;

  return {
    ...(obj as unknown as StructurePayload),
    feasible_holds: feasibleHolds,
    proof: proofVal,
    relaxations: Array.isArray(obj.relaxations) ? obj.relaxations : [],
  };
}

export function upsertStructureMap(
  prev: StructurePayload[],
  updates: Iterable<StructurePayload>
): StructurePayload[] {
  const indexById = new Map<string, number>();
  const next = prev.slice();
  for (let i = 0; i < next.length; i++) {
    indexById.set(next[i].id, i);
  }
  for (const item of updates) {
    const existingIdx = indexById.get(item.id);
    if (existingIdx !== undefined) {
      next[existingIdx] = item;
    } else {
      indexById.set(item.id, next.length);
      next.push(item);
    }
  }
  return next;
}

export function useDiscoveryStream() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [state, setState] = useState<DiscoveryState>('idle');
  const [structures, setStructures] = useState<StructurePayload[]>([]);
  const [progress, setProgress] = useState<DiscoveryProgress | null>(null);
  const [plan, setPlan] = useState<DiscoveryPlan | null>(null);
  const [wave, setWave] = useState<1 | 2>(1);
  const [relaxations, setRelaxations] = useState<RelaxationEvent[]>([]);
  const [doneReason, setDoneReason] = useState<string | null>(null);
  const [exhaustive, setExhaustive] = useState<boolean>(false);
  const [nodeLimitWindows, setNodeLimitWindows] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);

  const esRef = useRef<EventSource | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const pendingUpdatesRef = useRef<Map<string, StructurePayload>>(new Map());
  const bestByIdRef = useRef<Map<string, StructurePayload>>(new Map());
  const lastEventIdRef = useRef<number>(0);
  const rafRef = useRef<number | null>(null);

  const flushBuffer = useCallback(() => {
    rafRef.current = null;
    if (pendingUpdatesRef.current.size === 0) return;
    const batch = Array.from(pendingUpdatesRef.current.values());
    pendingUpdatesRef.current.clear();
    setStructures((prev) => upsertStructureMap(prev, batch));
  }, []);

  const scheduleFlush = useCallback(() => {
    if (rafRef.current !== null) return;
    rafRef.current = window.requestAnimationFrame(flushBuffer);
  }, [flushBuffer]);

  const closeStream = useCallback(() => {
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
    }
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  useEffect(() => () => closeStream(), [closeStream]);

  const attachEventSource = useCallback(
    (id: string, afterEventId?: number) => {
      if (esRef.current) {
        esRef.current.close();
      }
      const query =
        afterEventId !== undefined && afterEventId > 0
          ? `?after_event_id=${encodeURIComponent(String(afterEventId))}`
          : '';
      const es = new EventSource(`/api/discover/${id}/stream${query}`);
      esRef.current = es;

      const trackId = (evt: Event) => {
        const rawId = (evt as MessageEvent).lastEventId;
        if (rawId) {
          const parsed = Number(rawId);
          if (Number.isFinite(parsed) && parsed > lastEventIdRef.current) {
            lastEventIdRef.current = parsed;
          }
        }
      };

      const mergeCandidate = (item: StructurePayload) => {
        const prev = bestByIdRef.current.get(item.id);
        const shouldReplace =
          !prev ||
          item.metrics.j > prev.metrics.j ||
          item.best_hold_days !== prev.best_hold_days ||
          item.feasible_holds.length > prev.feasible_holds.length;
        if (!shouldReplace) return;
        bestByIdRef.current.set(item.id, item);
        pendingUpdatesRef.current.set(item.id, item);
        scheduleFlush();
      };

      es.addEventListener('plan', (evt) => {
        trackId(evt);
        try {
          setPlan(JSON.parse((evt as MessageEvent).data));
        } catch {
          // ignore malformed payload
        }
      });

      es.addEventListener('wave_start', (evt) => {
        trackId(evt);
        try {
          const data = JSON.parse((evt as MessageEvent).data);
          if (data.wave === 1 || data.wave === 2) setWave(data.wave);
        } catch {
          // ignore
        }
      });

      es.addEventListener('progress', (evt) => {
        trackId(evt);
        try {
          const data: DiscoveryProgress = JSON.parse((evt as MessageEvent).data);
          setProgress(data);
          setNodeLimitWindows(data.node_limit_windows ?? 0);
          setState(data.state === 'paused' ? 'paused' : 'running');
        } catch {
          // ignore
        }
      });

      es.addEventListener('structure', (evt) => {
        trackId(evt);
        try {
          const parsed = JSON.parse((evt as MessageEvent).data);
          const item = normalizeStructurePayload(parsed);
          if (!item) return;
          mergeCandidate(item);
        } catch {
          // ignore
        }
      });

      es.addEventListener('resync_required', async () => {
        try {
          const resp = await fetch(`/api/discover/${id}/results?limit=500`);
          if (!resp.ok) return;
          const body = await resp.json();
          const items = Array.isArray(body.items) ? body.items : [];
          for (const rawItem of items) {
            const item = normalizeStructurePayload(rawItem);
            if (item) mergeCandidate(item);
          }
        } catch {
          // ignore resync error
        }
      });

      es.addEventListener('relaxation', (evt) => {
        trackId(evt);
        try {
          const rel: RelaxationEvent = JSON.parse((evt as MessageEvent).data);
          setRelaxations((prev) => [...prev, rel]);
        } catch {
          // ignore
        }
      });

      es.addEventListener('done', (evt) => {
        trackId(evt);
        try {
          const data = JSON.parse((evt as MessageEvent).data);
          flushBuffer();
          setDoneReason(data.reason ?? 'completed');
          setExhaustive(Boolean(data.exhaustive));
          setNodeLimitWindows(Number(data.node_limit_windows ?? 0));
          setState('done');
        } catch {
          setState('done');
        }
        es.close();
        esRef.current = null;
      });

      es.addEventListener('error', (evt) => {
        trackId(evt);
        const msgEvent = evt as MessageEvent;
        if (msgEvent.data) {
          try {
            const errData = JSON.parse(msgEvent.data);
            setError(errData.message ?? 'Discovery stream failed');
            if (!errData.recoverable) {
              setState('error');
              es.close();
              esRef.current = null;
            }
          } catch {
            // EventSource native reconnect handles transient network drops via Last-Event-ID
          }
        }
      });
    },
    [flushBuffer, scheduleFlush]
  );

  const start = useCallback(
    async (snapshotId: string, rules: SolverRules, maxBpr: number | null) => {
      closeStream();
      pendingUpdatesRef.current.clear();
      bestByIdRef.current.clear();
      lastEventIdRef.current = 0;
      setStructures([]);
      setProgress(null);
      setPlan(null);
      setWave(1);
      setRelaxations([]);
      setDoneReason(null);
      setExhaustive(false);
      setNodeLimitWindows(0);
      setError(null);
      setState('running');

      const ac = new AbortController();
      abortRef.current = ac;

      try {
        const resp = await fetch('/api/discover', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            snapshot_id: snapshotId,
            max_bpr: maxBpr,
            rules,
          }),
          signal: ac.signal,
        });
        if (!resp.ok) {
          const detail = await resp.json().catch(() => ({}));
          throw new Error(detail.detail || `Discovery failed (${resp.status})`);
        }
        const { job_id } = (await resp.json()) as { job_id: string };
        setJobId(job_id);
        attachEventSource(job_id);
      } catch (err) {
        if ((err as Error).name === 'AbortError') return;
        setError((err as Error).message || 'Unable to start discovery');
        setState('error');
      }
    },
    [attachEventSource, closeStream]
  );

  const pause = useCallback(async () => {
    if (!jobId) return;
    await fetch(`/api/discover/${jobId}/pause`, { method: 'POST' });
    setState('paused');
  }, [jobId]);

  const resume = useCallback(async () => {
    if (!jobId) return;
    await fetch(`/api/discover/${jobId}/resume`, { method: 'POST' });
    setState('running');
  }, [jobId]);

  const stop = useCallback(async () => {
    if (!jobId) return;
    await fetch(`/api/discover/${jobId}/stop`, { method: 'POST' });
    flushBuffer();
    setState('done');
    setDoneReason('user_stop');
  }, [flushBuffer, jobId]);

  const digDeeper = useCallback(async () => {
    if (!jobId) return;
    setError(null);
    setDoneReason(null);
    setState('running');
    const resp = await fetch(`/api/discover/${jobId}/dig-deeper`, { method: 'POST' });
    if (resp.ok) {
      attachEventSource(jobId, lastEventIdRef.current);
    }
  }, [attachEventSource, jobId]);

  return {
    jobId,
    state,
    start,
    pause,
    resume,
    stop,
    digDeeper,
    structures,
    progress,
    plan,
    wave,
    relaxations,
    doneReason,
    exhaustive,
    nodeLimitWindows,
    error,
  };
}
