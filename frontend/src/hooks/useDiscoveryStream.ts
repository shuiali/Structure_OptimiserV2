import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  DiscoveryPlan,
  DiscoveryProgress,
  RelaxationEvent,
  SolverRules,
  StructurePayload,
} from '../types/terminal';

export type DiscoveryState = 'idle' | 'running' | 'paused' | 'done' | 'error';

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
  const bufferRef = useRef<StructurePayload[]>([]);
  const seenIdsRef = useRef<Set<string>>(new Set());
  const rafRef = useRef<number | null>(null);

  const flushBuffer = useCallback(() => {
    rafRef.current = null;
    if (bufferRef.current.length === 0) return;
    const batch = bufferRef.current;
    bufferRef.current = [];
    setStructures((prev) => [...prev, ...batch]);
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
    (id: string) => {
      if (esRef.current) {
        esRef.current.close();
      }
      const es = new EventSource(`/api/discover/${id}/stream`);
      esRef.current = es;

      es.addEventListener('plan', (evt) => {
        try {
          setPlan(JSON.parse((evt as MessageEvent).data));
        } catch {
          // ignore malformed payload
        }
      });

      es.addEventListener('wave_start', (evt) => {
        try {
          const data = JSON.parse((evt as MessageEvent).data);
          if (data.wave === 1 || data.wave === 2) setWave(data.wave);
        } catch {
          // ignore
        }
      });

      es.addEventListener('progress', (evt) => {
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
        try {
          const item: StructurePayload = JSON.parse((evt as MessageEvent).data);
          if (seenIdsRef.current.has(item.id)) return;
          seenIdsRef.current.add(item.id);
          bufferRef.current.push(item);
          scheduleFlush();
        } catch {
          // ignore
        }
      });

      es.addEventListener('relaxation', (evt) => {
        try {
          const rel: RelaxationEvent = JSON.parse((evt as MessageEvent).data);
          setRelaxations((prev) => [...prev, rel]);
        } catch {
          // ignore
        }
      });

      es.addEventListener('done', (evt) => {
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
      bufferRef.current = [];
      seenIdsRef.current.clear();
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
      attachEventSource(jobId);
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
