import { describe, expect, it } from 'vitest';
import { scrubPii } from '../telemetryService.ts';

describe('Telemetry PII scrubbing', () => {
  it('masks emails and phone/long digit strings', () => {
    expect(scrubPii('聯絡 test@example.com 或 9123 4567')).toBe('聯絡 <EMAIL> 或 <NUM>');
    expect(scrubPii('電話+852-9123-4567')).toBe('電話<NUM>');
    expect(scrubPii('一杯凍檸茶，少甜')).toBe('一杯凍檸茶，少甜');
    expect(scrubPii('兩個人')).toBe('兩個人');
  });
});
