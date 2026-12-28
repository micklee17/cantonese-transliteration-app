/**
 * Browser Web Speech API TTS service preferring Cantonese (`zh-HK` / `yue-HK`).
 */
export class WebCantoneseTtsService {
  private activeText: string | null = null;
  private rate = 0.9;
  private readonly listeners = new Set<() => void>();
  private selectedVoice: SpeechSynthesisVoice | null = null;

  constructor() {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      this.pickVoice();
      window.speechSynthesis.addEventListener?.('voiceschanged', () => {
        this.pickVoice();
      });
    }
  }

  /** Eagerly warms up browser speech synthesis voices (preferring zh-HK / yue-HK). */
  warmup(): void {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    try {
      this.pickVoice();
    } catch {
      // ignore voice enumeration errors
    }
  }

  private pickVoice(): void {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    const voices = window.speechSynthesis.getVoices();
    const match =
      voices.find((v) => v.lang.toLowerCase() === 'zh-hk') ??
      voices.find((v) => v.lang.toLowerCase() === 'yue-hk') ??
      voices.find((v) => v.lang.toLowerCase().includes('yue')) ??
      voices.find((v) => v.lang.toLowerCase().includes('hk')) ??
      null;
    this.selectedVoice = match;
  }

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  private emit(): void {
    for (const fn of this.listeners) fn();
  }

  getActiveText(): string | null {
    return this.activeText;
  }

  getRate(): number {
    return this.rate;
  }

  setRate(rate: number): void {
    this.rate = Math.min(1.5, Math.max(0.6, rate));
    this.emit();
  }

  speak(text: string): void {
    const cleaned = text.trim();
    if (!cleaned) return;
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;

    if (this.activeText === cleaned) {
      this.stop();
      return;
    }

    this.stop();
    if (!this.selectedVoice) this.pickVoice();

    const utter = new SpeechSynthesisUtterance(cleaned);
    utter.lang = this.selectedVoice?.lang || 'zh-HK';
    if (this.selectedVoice) utter.voice = this.selectedVoice;
    utter.rate = this.rate;
    utter.onend = () => {
      this.activeText = null;
      this.emit();
    };
    utter.onerror = () => {
      this.activeText = null;
      this.emit();
    };

    this.activeText = cleaned;
    this.emit();
    window.speechSynthesis.speak(utter);
  }

  stop(): void {
    this.activeText = null;
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    this.emit();
  }
}
