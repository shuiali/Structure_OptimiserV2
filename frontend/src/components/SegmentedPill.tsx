import React, { useLayoutEffect, useRef, useState } from 'react';

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
}

interface SegmentedPillProps<T extends string> {
  options: SegmentedOption<T>[];
  value: T;
  onChange: (value: T) => void;
  className?: string;
  size?: 'sm' | 'md';
}

export function SegmentedPill<T extends string>({
  options,
  value,
  onChange,
  className = '',
  size = 'sm',
}: SegmentedPillProps<T>) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const btnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [thumb, setThumb] = useState<{ left: number; width: number }>({ left: 3, width: 0 });

  useLayoutEffect(() => {
    const activeBtn = btnRefs.current[value];
    const container = containerRef.current;
    if (!activeBtn || !container) return;
    const cRect = container.getBoundingClientRect();
    const bRect = activeBtn.getBoundingClientRect();
    if (bRect.width > 0) {
      setThumb({ left: bRect.left - cRect.left, width: bRect.width });
    } else {
      setThumb({ left: activeBtn.offsetLeft, width: activeBtn.offsetWidth });
    }
  }, [value, options]);

  const heightCls = size === 'sm' ? 'h-6 text-[11.5px] px-2.5' : 'h-7 text-[12px] px-3';

  return (
    <div ref={containerRef} className={`glass-segmented select-none ${className}`} role="tablist">
      {thumb.width > 0 && (
        <div
          className="glass-segmented-thumb"
          style={{
            width: `${thumb.width}px`,
            transform: `translate3d(${thumb.left - 3}px, 0, 0)`,
          }}
        />
      )}
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            ref={(el) => {
              btnRefs.current[opt.value] = el;
            }}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(opt.value)}
            className={`relative z-10 inline-flex items-center justify-center rounded-full font-medium transition-colors cursor-pointer whitespace-nowrap ${heightCls} ${
              active ? 'text-[#F2F4F8]' : 'text-[#A1A9B8] hover:text-[#F2F4F8]'
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
